"""Run one MVPruner configuration on four-view MAPLM with DriveMM FP16."""
import argparse
import json
from pathlib import Path

from filelock import FileLock
import torch
from tqdm import tqdm

from drivemm_baseline import store
from drivemm_baseline.files import write_json
from drivemm_baseline.model import download_model, load_model, verify_model
from drivemm_baseline.monitor import ResourceMonitor, environment, save_stage
from drivemm_baseline.prompt import load_preprocess_llama3, prepare_tokenizer
from drivemm_cache.encoder import VisionEncoder
from drivemm_cache.images import load_frame
from drivemm_cache.sources import MODEL_ID, MODEL_REVISION, OFFICIAL_COMMIT, resolve_model_files, sha256
from maplm_drivemm.__main__ import positive_int
from maplm_drivemm.data import ANNOTATION_SHA256, DATASET, QUESTION_TYPES, REVISION, SPLIT_FRAMES, load_frames, resolve_file
from maplm_drivemm.prompt_study import IMAGE_ORDER, build_prompt, order_views
from maplm_drivemm.prompt_study.scoring import score
from maplm_drivemm.feature_cache import FEATURE_SHAPE, FeatureCache

from . import SECOND_STAGE, STAGE_KEEP
from .engine import generate
from .prompt import tokenize


def frame_features(frame, index, dataset_dir, cache, encoder):
    # The cache manifest is validated in the original dataset order. Move the
    # four feature blocks into the same P1 order as the raw images.
    ordered = order_views(frame)
    if cache is not None:
        indices = [frame.images.index(path) for path in ordered.images]
        return torch.from_numpy(cache.read(index)[indices]).to('cuda:0')
    paths = {name: resolve_file(name, dataset_dir) for name in frame.images}
    images = load_frame(ordered.images, paths)
    try:
        return encoder.encode(encoder.preprocess(images))
    finally:
        for image in images:
            image.close()


@torch.inference_mode()
def infer(args, output, frames, cache, config, done):
    monitor = ResourceMonitor([output], gpu=0).start()
    try:
        if cache is not None:
            with monitor.stage('validate_feature_cache') as validation:
                cache.validate()
            save_stage(output, 'validate_feature_cache', validation)
        directory = args.model_dir or args.output.resolve() / 'model'
        with monitor.stage('load_model') as loading:
            if args.model_dir is None:
                download_model(directory)
            verify_model(directory)
            vision = None if cache is not None else VisionEncoder.from_files(resolve_model_files(directory), device='cuda:0')
            model = load_model(directory)
            if len(model.model.layers) != 32 or model.config._attn_implementation != 'sdpa':
                raise ValueError('Expected the pinned 32-layer DriveMM Llama decoder with SDPA')
            tokenizer = prepare_tokenizer(directory)
            preprocess = load_preprocess_llama3()
        save_stage(output, 'load_model', loading, env=environment([output]))
        prompts = config['identity']['prompts']
        with tqdm(total=len(prompts), initial=len(done), unit='question') as progress, monitor.stage('inference') as stage:
            for index, frame in enumerate(frames):
                first = index * len(QUESTION_TYPES)
                pending = [i for i in range(first, first + len(QUESTION_TYPES)) if i not in done]
                if not pending:
                    continue
                features = frame_features(frame, index, args.dataset_dir, cache, vision)
                if tuple(features.shape) != FEATURE_SHAPE or features.dtype != torch.float16 or not features.isfinite().all():
                    raise ValueError(f'Invalid projected FP16 features for {frame.id}')
                for start in range(0, len(pending), args.batch_size):
                    batch = pending[start:start + args.batch_size]
                    rows = [tokenize(prompts[i], tokenizer, preprocess) for i in batch]
                    results = generate(model, rows, features, STAGE_KEEP[args.config], args.max_new_tokens)
                    records = []
                    for i, (tokens, finished, counts) in zip(batch, results, strict=True):
                        records.append(dict(eval_id=i, sample_id=config['sample_ids'][i],
                                            prediction=tokenizer.decode(tokens, skip_special_tokens=True),
                                            new_tokens=len(tokens), finished=finished,
                                            stage1_counts=counts[0], stage2_counts=counts[1]))
                    store.commit(output, config, index, records, len(batch))
                    progress.update(len(records))
                del features
        save_stage(output, 'inference', stage)
    finally:
        monitor.stop()


def run(args, frames):
    output = args.output.resolve() / args.config
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / '.run.lock', timeout=0):
        cache = FeatureCache(args.feature_cache, args.split, frames) if args.feature_cache else None
        prompts = [build_prompt(q, 'P1') for frame in frames for q in frame.questions]
        samples = [f'{frame.id}/{q.kind}' for frame in frames for q in frame.questions]
        identity = dict(schema='maplm-drivemm-mvpruner-p1-v2', model=MODEL_ID, model_revision=MODEL_REVISION,
                        model_code=OFFICIAL_COMMIT, dataset=DATASET, revision=REVISION, split=args.split,
                        annotation_sha256=ANNOTATION_SHA256[args.split], views='all', prompts=prompts,
                        frames=[f.id for f in frames], precision='fp16', decoding='greedy',
                        max_new_tokens=args.max_new_tokens, method=args.config, stage_keep_ratio=STAGE_KEEP[args.config],
                        before_layers=[0, SECOND_STAGE], question_span='question_and_optional_choices',
                        variant='P1', image_order=IMAGE_ORDER,
                        implementation={p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')})
        if cache is not None:
            identity['feature_cache_fingerprint'] = cache.fingerprint
        elif args.dataset_dir is not None:
            identity['local_image_hashes'] = {name: sha256(resolve_file(name, args.dataset_dir))
                                              for frame in frames for name in frame.images}
        config = store.init_run(output, identity, sample_ids=samples)
        done = store.committed(output, config)
        if len(done) != len(samples):
            infer(args, output, frames, cache, config, done)
            done = store.committed(output, config)
        metrics = score(frames, done, output, prompts=prompts)
        metrics.update(variant='P1', image_order=IMAGE_ORDER, method=args.config, stage_keep_ratio=STAGE_KEEP[args.config], views='all',
                       vision_input='feature-cache' if cache is not None else 'images',
                       dataset=DATASET, split=args.split, revision=REVISION, run_fingerprint=config['fingerprint'])
        for key in ('stage1_counts', 'stage2_counts'):
            metrics['mean_' + key] = [sum(col) / len(done) for col in zip(*(r[key] for r in done.values()), strict=True)]
        write_json(output / 'metrics.json', metrics)
        print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', choices=STAGE_KEEP, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Parent directory for per-config results')
    parser.add_argument('--split', choices=SPLIT_FRAMES, default='test')
    parser.add_argument('--dataset-dir', type=Path, help='Snapshot root containing data/<split>')
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--feature-cache', type=Path, action='append', help='Optional cache of all four views')
    parser.add_argument('--batch-size', type=int, default=4, choices=(1, 2, 4))
    parser.add_argument('--max-new-tokens', type=positive_int, default=48)
    parser.add_argument('--limit', type=positive_int, help='First N frames of this split')
    args = parser.parse_args()
    if args.limit and args.limit > SPLIT_FRAMES[args.split]:
        parser.error('Frame limit is larger than the split')
    path = resolve_file(f'data/{args.split}/{args.split}.json', args.dataset_dir)
    run(args, load_frames(path, args.split, 'all', limit=args.limit))


if __name__ == '__main__':
    main()
