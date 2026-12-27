"""Run one standalone Prune2Drive benchmark job on one RTX 4090."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback

from drivemm_baseline.model import download_model
from drivemm_cache.sources import MODEL_REVISION
from maplm_drivemm.data import REVISION, SPLIT_FRAMES, resolve_file
from maplm_drivemm.prune2drive import DEFAULT_VIEW_IMPORTANCE, NUM_TRIALS, OPT_SAMPLES, RANDOM_SEED
from maplm_drivemm.prune2drive.analysis import analyze_trials
from maplm_drivemm.prune2drive.evaluator import (
    DriveMMPrune2DriveRunner, FrameFeatureStore, build_frame_and_entropy_cache,
)
from maplm_drivemm.prune2drive.sampling import create_opt_manifest, load_manifest, load_raw_qa_pool
from maplm_drivemm.prune2drive.tpe import run_inprocess_tpe
from . import PRUNE2DRIVE_JOBS
from .hub import retry_hub
from .kaggle_data import KAGGLE_DATASET, KAGGLE_VERSION, stage_dataset
from .run import log_disk


def check_tpe_setup():
    """Exercise the same NNI initialization and feedback path before any model or data I/O."""
    from ..prune2drive.tpe import build_search_space
    from ..prune2drive.tuner import WarmStartTuner

    tuner = WarmStartTuner(seed=RANDOM_SEED)
    tuner.update_search_space(build_search_space())
    for trial_id in range(2):
        params = tuner.generate_parameters(trial_id)
        tuner.receive_trial_result(trial_id, params, 0.5)
    print('NNI TPE setup check passed', flush=True)


def save(path, value):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    pending.replace(path)


def run(work: Path, report: Path, variant: str):
    use_tpe, levels = PRUNE2DRIVE_JOBS[variant]
    work = work.resolve(strict=True)
    report = report.resolve(strict=True)
    if work == report or work in report.parents:
        raise ValueError('The persistent report must be outside job scratch')
    summary = dict(status='running', dataset_revision=REVISION, model_revision=MODEL_REVISION,
                   dataset_source='kaggle', kaggle_dataset=KAGGLE_DATASET, kaggle_version=KAGGLE_VERSION,
                   variant=variant, seed=RANDOM_SEED, num_trials=NUM_TRIALS if use_tpe else 0,
                   batch_size=1, results={})
    started = time.monotonic()

    def stage(name):
        print(f'Prune2Drive: {name}', flush=True)
        summary['stage'] = name
        save(report / 'summary.json', summary)
        log_disk(work, name)

    def benchmark(name, percent, weights, trial=None):
        stage(name)
        destination = report / name
        destination.mkdir()
        result = runner.evaluate(
            test, trial_id=name, stage='test', view_importance=weights,
            pruning_ratio=percent / 100,
            save_predictions_path=destination / 'predictions.jsonl',
            extra={'split': 'test', 'annotation_sha256': meta['annotation_sha256'], 'source_trial': trial},
        )
        if result['num_samples'] != len(test):
            raise RuntimeError(f'Incomplete evaluation for {name}')
        save(destination / 'metrics.json', result)
        summary['results'][name] = result
        save(report / 'summary.json', summary)
        print(json.dumps(result, ensure_ascii=False), flush=True)

    def stage_images(samples, split):
        paths = sorted({image for sample in samples for image in sample.images})
        if any(not name.startswith(f'data/{split}/images/') for name in paths):
            raise ValueError(f'Unexpected image outside the {split} split')
        if split == 'test' and len(paths) != SPLIT_FRAMES['test'] * 4:
            raise ValueError('Expected four distinct test images per frame')
        stage_dataset(data, paths, local_only=bool(supplied_data))

    def optimize():
        stage('prepare_train')
        search = report / 'tpe'
        search.mkdir()
        stage_dataset(data, ['data/train/train.json'], local_only=bool(supplied_data))
        manifest = search / 'opt_500_manifest.json'
        create_opt_manifest(manifest, dataset_dir=data)
        train, payload = load_manifest(manifest)
        if len(train) != OPT_SAMPLES:
            raise ValueError(f'Expected {OPT_SAMPLES} optimization examples')
        stage_images(train, 'train')
        # Only the 500-QA search needs repeat reads. Keep the test frames on the live encoder.
        stage('cache_train')
        cache = work / 'train_features'
        retry_hub(
            lambda: build_frame_and_entropy_cache(train, cache, model_dir=model, dataset_dir=data, save_entropy=False),
            'training feature cache',
        )
        runner.feature_store = FrameFeatureStore.load(cache)
        stage('optimize')
        run_inprocess_tpe(runner, train, search, num_trials=NUM_TRIALS, seed=RANDOM_SEED,
                          manifest_sha256=payload['manifest_sha256'], save_trial_predictions=True)
        runner.feature_store = None
        analysis = analyze_trials(search / 'trials.jsonl', search)
        if analysis['num_tpe_trials'] != NUM_TRIALS:
            raise RuntimeError('Incomplete TPE search')
        best = analysis['best_objective_trial']
        summary['best_trial'] = best
        return best

    try:
        stage('prepare_test')
        supplied_data = os.getenv('MAPLM_DATASET_DIR')
        data = Path(supplied_data).resolve(strict=True) if supplied_data else work / 'dataset'
        stage_dataset(data, ['data/test/test.json'], local_only=bool(supplied_data))
        test, meta = load_raw_qa_pool(resolve_file('data/test/test.json', data), 'test')
        if len(test) != SPLIT_FRAMES['test'] * 4:
            raise ValueError(f'Incomplete test pool: {len(test)} QA')
        stage_images(test, 'test')
        supplied_model = os.getenv('MAPLM_MODEL_DIR')
        stage('prepare_model')
        if supplied_model:
            model = Path(supplied_model).resolve(strict=True)
        else:
            model = retry_hub(lambda: download_model(work / 'model'), 'DriveMM checkpoint')
        stage('load_drivemm')
        runner = retry_hub(
            lambda: DriveMMPrune2DriveRunner.from_checkpoint(model, dataset_dir=data, batch_size=1),
            'DriveMM checkpoint verification',
        )
        if use_tpe:
            best = optimize()
            weights, trial = best['view_importance'], best['trial_id']
        else:
            weights, trial = list(DEFAULT_VIEW_IMPORTANCE), None
        method = 'tpe' if use_tpe else 'no_tpe'
        for percent in levels:
            benchmark(f'{method}_{percent}', percent, weights, trial)
        summary['status'] = 'ok'
    except BaseException:
        summary.update(status='error', error=traceback.format_exc())
        raise
    finally:
        summary['elapsed_seconds'] = time.monotonic() - started
        save(report / 'summary.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--variant', choices=PRUNE2DRIVE_JOBS, required=True)
    args = parser.parse_args()
    run(args.work, args.report, args.variant)


if __name__ == '__main__':
    main()
