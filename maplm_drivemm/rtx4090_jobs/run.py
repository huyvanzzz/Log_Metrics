"""Select a DriveMM FP16 batch size using four original images per MAPLM test frame."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

from huggingface_hub import snapshot_download

from drivemm_baseline.model import download_model
from drivemm_baseline.files import write_json
from maplm_drivemm.cache_benchmark import run_trial, save_summary
from maplm_drivemm.data import DATASET, REVISION, load_frames, resolve_file
from maplm_drivemm.mvpruner import STAGE_KEEP


def stage_dataset(directory, patterns):
    snapshot_download(DATASET, repo_type='dataset', revision=REVISION, local_dir=directory,
                      allow_patterns=patterns, max_workers=4)


def log_disk(directory, stage):
    try:
        free = shutil.disk_usage(directory).free
    except OSError as exc:
        print(f'MAPLM_DISK {stage}: {exc}', flush=True)
    else:
        print(f'MAPLM_DISK {stage}: {free / 1e9:.2f} GB available ({free} bytes)', flush=True)


def select_batch(args, model, output, report, method=None):
    def smoke(batch_size):
        row = run_trial(args, model, None, output / f'smoke_b{batch_size}', batch_size,
                        frames=args.smoke_frames, method=method)
        report['runs'].append(row)
        report['status'] = f'smoke_b{batch_size}_{row["status"]}'
        save_summary(output / method if method else output, report)
        return row['status']

    if smoke(2) != 'ok':
        return 1 if smoke(1) == 'ok' else None
    batch_four = smoke(4)
    if batch_four == 'ok':
        return 4
    if batch_four == 'oom':
        return 2
    return None


def run_benchmarks(args, model, output, common, methods):
    """One GPU, isolated subprocesses for each trial, one shared set of source images and weights."""
    reports = {}
    staged = False
    for method in methods:
        label = method or 'baseline'
        print(f'Starting {label}', flush=True)
        directory = output / method if method else output
        if method:
            directory.mkdir()
        report = dict(common, runs=[])
        reports[label] = report
        if method:
            report.update(method=method, stage_keep_ratio=STAGE_KEEP[method])
        try:
            batch = select_batch(args, model, output, report, method)
            if batch is None:
                continue
            report['selected_batch_size'] = batch
            save_summary(directory, report)
            if not staged:
                print('Staging all MAPLM test source images in the same local dataset directory', flush=True)
                stage_dataset(args.dataset_dir, ['data/test/images/*'])
                log_disk(args.work, 'after_full_test_images')
                staged = True
            full = run_trial(args, model, None, output / 'full', batch, method=method)
            report['runs'].append(full)
            report['status'] = f'full_{full["status"]}'
        except Exception as exc:
            report.update(status='error', error=str(exc))
            raise
        finally:
            save_summary(directory, report)
            if method:
                write_json(output / 'summary.json', dict(order=methods, reports=reports))
    return 0 if all(report['status'] == 'full_ok' for report in reports.values()) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--mvpruner', action='store_true', help='Run MVPruner 90 then 95 within one allocation')
    parser.add_argument('--report', type=Path, help='Persistent results directory outside scratch')
    args = parser.parse_args()
    args.smoke_frames = 8
    args.max_new_tokens = 48
    model_dir = os.environ.get('MAPLM_MODEL_DIR')
    output = args.report or args.work / 'results'
    output.mkdir(parents=True, exist_ok=args.report is not None)
    gpu = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name,memory.total,memory.free', '--format=csv,noheader,nounits'],
        text=True,
    ).strip()
    report = dict(status='running', gpu=gpu, precision='fp16', vision_input='images',
                  views='all', max_new_tokens=args.max_new_tokens)
    print(f'GPU (name, total MiB, free MiB): {gpu}', flush=True)
    try:
        args.dataset_dir = args.work / 'dataset'
        stage_dataset(args.dataset_dir, ['data/test/test.json'])
        annotation = resolve_file('data/test/test.json', args.dataset_dir)
        frames = load_frames(annotation, 'test', 'all', limit=args.smoke_frames)
        report.update(dataset_revision=REVISION, smoke_frame_ids=[frame.id for frame in frames])
        print('Staging the same 32 source images for both smoke trials', flush=True)
        stage_dataset(args.dataset_dir, [image for frame in frames for image in frame.images])
        log_disk(args.work, 'after_smoke_images')
        model = Path(model_dir).resolve() if model_dir else download_model(args.work / 'model')
        log_disk(args.work, 'after_checkpoint')
    except Exception as exc:
        report.update(status='error', error=str(exc), runs=[])
        save_summary(output, report)
        raise
    methods = ('mvpruner_90', 'mvpruner_95') if args.mvpruner else (None,)
    return run_benchmarks(args, model, output, report, methods)


if __name__ == '__main__':
    raise SystemExit(main())
