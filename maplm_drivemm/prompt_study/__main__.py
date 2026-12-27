"""One P1 inference run or offline evaluation of existing raw predictions."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from drivemm_baseline import store
from drivemm_baseline.files import write_json
from drivemm_cache.cache import fingerprint
from drivemm_cache.sources import MODEL_ID, MODEL_REVISION, OFFICIAL_COMMIT, sha256

from ..__main__ import infer
from ..data import ANNOTATION_SHA256, DATASET, REVISION, load_frames, resolve_file
from . import BATCH_SIZE, IMAGE_ORDER, MAX_NEW_TOKENS, PREFIX, VARIANTS, build_prompt, order_views
from .scoring import read_predictions, score


def study_frames(directory):
    annotation = resolve_file('data/test/test.json', directory)
    return [order_views(frame) for frame in load_frames(annotation, 'test', 'all')]


def infer_variant(output, frames, variant, dataset_dir, model_dir):
    """Reuse the pinned baseline encoder, tokenizer, generation, monitor and resume receipts."""
    from filelock import FileLock

    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / '.run.lock', timeout=0):
        files = {path: resolve_file(path, dataset_dir) for frame in frames for path in frame.images}
        prompts = [build_prompt(q, variant) for frame in frames for q in frame.questions]
        sample_ids = [f'{frame.id}/{q.kind}' for frame in frames for q in frame.questions]
        shared = dict(schema='maplm-prompt-study-v1', model=MODEL_ID, model_revision=MODEL_REVISION,
                      model_code=OFFICIAL_COMMIT, dataset=DATASET, revision=REVISION, split='test',
                      annotation_sha256=ANNOTATION_SHA256['test'], image_order=IMAGE_ORDER, prefix=PREFIX,
                      frames=[frame.id for frame in frames], local_image_hashes={k: sha256(v) for k, v in files.items()},
                      max_new_tokens=MAX_NEW_TOKENS, decoding='greedy', batch_size=BATCH_SIZE,
                      precision='fp16', vision_input='images', pruning=False,
                      prompt_source=sha256(Path(__file__).with_name('__init__.py')))
        identity = dict(shared, variant=variant, prompts=prompts)
        config = store.init_run(output, identity, sample_ids=sample_ids)
        done = store.committed(output, config)
        if len(done) != len(prompts):
            args = SimpleNamespace(model_dir=model_dir, batch_size=BATCH_SIZE, max_new_tokens=MAX_NEW_TOKENS)
            infer(args, frames, prompts, files, output, config, done)
            done = store.committed(output, config)
        if set(done) != set(range(len(prompts))):
            raise ValueError('Incomplete predictions; resume the same run before scoring')
        if any(record['batch_size'] != BATCH_SIZE for record in done.values()):
            raise ValueError('Unexpected inference batch size')
        report = score(frames, done, output, prompts=prompts)
        print(json.dumps(report, indent=2))
        write_json(output / 'study.json', dict(variant=variant, shared_fingerprint=fingerprint(shared),
                                              run_fingerprint=config['fingerprint'], frames=len(frames),
                                              questions=len(sample_ids), image_order=IMAGE_ORDER, precision='fp16',
                                              max_new_tokens=MAX_NEW_TOKENS, batch_size=BATCH_SIZE,
                                              predictions_sha256=sha256(output / 'predictions.jsonl')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    worker = commands.add_parser('job', help='Run DriveMM once on all 6000 questions and score P1')
    worker.add_argument('work', type=Path)
    worker.add_argument('--variant', choices=VARIANTS, required=True)
    worker.add_argument('--report', type=Path, help='Keep reports and prediction receipts on persistent storage')
    offline_parser = commands.add_parser('score', help='Offline scoring only; no weights or GPU needed')
    offline_parser.add_argument('predictions', type=Path, help='Raw predictions.jsonl, including job 2280')
    offline_parser.add_argument('--dataset-dir', type=Path, help='Local snapshot root with data/test/test.json')
    offline_parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'score':
        if args.predictions.resolve() == (args.output / 'predictions.jsonl').resolve():
            parser.error('Choose a separate output directory to preserve raw input')
        frames = study_frames(args.dataset_dir)
        report = score(frames, read_predictions(args.predictions), args.output)
        print(json.dumps(report, indent=2))
    else:
        from ..rtx4090_jobs.run import log_disk, stage_dataset
        from drivemm_baseline.model import download_model

        dataset = args.work / 'dataset'
        full = (args.report or args.work / 'results') / 'full'
        print(f'MAPLM {args.variant}, test/all, four raw views, batch {BATCH_SIZE}, greedy FP16', flush=True)
        stage_dataset(dataset, ['data/test/test.json', 'data/test/images/*'])
        frames = study_frames(dataset)
        log_disk(args.work, 'after_dataset')
        model = download_model(args.work / 'model')
        log_disk(args.work, 'after_checkpoint')
        infer_variant(full, frames, args.variant, dataset, model)


if __name__ == '__main__':
    main()
