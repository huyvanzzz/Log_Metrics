"""Run the MAPLM v1.5 closed-choice benchmark with the existing DriveMM model."""
import argparse
import json
from pathlib import Path

from drivemm_baseline import store
from drivemm_baseline.files import write_json
from drivemm_baseline.model import download_model, generate_batch, load_model, verify_model
from drivemm_baseline.monitor import ResourceMonitor, environment, save_stage
from drivemm_baseline.prompt import IMAGE_TOKEN_INDEX, load_preprocess_llama3, prepare_tokenizer
from drivemm_cache.encoder import VisionEncoder
from drivemm_cache.sources import MODEL_ID, MODEL_REVISION, OFFICIAL_COMMIT, resolve_model_files, sha256
from drivemm_cache.images import load_frame

from .data import ANNOTATION_SHA256, DATASET, QUESTION_TYPES, REVISION, SPLIT_FRAMES, VIEW_MODES, load_frames, resolve_file
from .evaluation import build_prompt, evaluate
from .feature_cache import FeatureCache


def input_ids(text, image_count, tokenizer, preprocess):
    sources = [[{'from': 'human', 'value': text}, {'from': 'gpt', 'value': ''}]]
    ids = preprocess(sources, tokenizer, has_image=True)['input_ids'][0, :-1].tolist()
    if ids.count(IMAGE_TOKEN_INDEX) != image_count:
        raise ValueError(f'Expected {image_count} image slots after DriveMM tokenization')
    return ids


def infer(args, frames, prompts, files, output, config, done, *, cache=None):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError('Install CUDA-enabled PyTorch before running DriveMM inference') from exc
    from tqdm import tqdm

    if not torch.cuda.is_available():
        raise RuntimeError('DriveMM inference needs a CUDA-enabled PyTorch runtime')
    torch.cuda.set_device(0)
    model_dir = args.model_dir or output.parent / 'maplm_drivemm_model'
    monitor = ResourceMonitor([output], gpu=0).start()
    try:
        if cache is not None:
            with monitor.stage('validate_feature_cache') as validation:
                cache.validate()
            save_stage(output, 'validate_feature_cache', validation)
        loading = None
        try:
            with monitor.stage('load_model') as loading:
                if args.model_dir is None:
                    download_model(model_dir)
                verify_model(model_dir)
                if cache is None:
                    vision = VisionEncoder.from_files(resolve_model_files(model_dir), device='cuda:0')
                model = load_model(model_dir, device='cuda:0')
                tokenizer = prepare_tokenizer(model_dir)
                preprocess = load_preprocess_llama3()
        finally:
            if loading is not None:
                save_stage(output, 'load_model', loading, env=environment([output]))
        question_count = len(QUESTION_TYPES)
        with tqdm(total=len(prompts), initial=len(done), unit='question') as progress:
            inference = None
            try:
                with monitor.stage('inference') as inference:
                    for index, frame in enumerate(frames):
                        start = index * question_count
                        pending = [i for i in range(start, start + question_count) if i not in done]
                        if not pending:
                            continue
                        if cache is not None:
                            features = torch.from_numpy(cache.read(index)).to('cuda:0')
                        else:
                            paths = files or {name: resolve_file(name) for name in frame.images}
                            images = load_frame(frame.images, paths)
                            try:
                                with torch.inference_mode():
                                    features = vision.encode(vision.preprocess(images))
                            finally:
                                for image in images:
                                    image.close()
                        if tuple(features.shape) != (len(frame.images), 729, 4096) or not features.isfinite().all().item():
                            raise ValueError(f'{frame.id}: invalid DriveMM vision features {tuple(features.shape)}')
                        for offset in range(0, len(pending), args.batch_size):
                            batch = pending[offset:offset + args.batch_size]
                            ids = [input_ids(prompts[i], len(frame.images), tokenizer, preprocess) for i in batch]
                            max_context = getattr(model.config, 'tokenizer_model_max_length', None)
                            if max_context and any(len(row) + len(frame.images) * 729 > max_context for row in ids):
                                raise ValueError(f'{frame.id}: the expanded prompt exceeds the DriveMM input limit')
                            sequences, finished = generate_batch(model, ids, [features] * len(ids),
                                                                 max_new_tokens=args.max_new_tokens)
                            records = [dict(eval_id=i, sample_id=config['sample_ids'][i],
                                            prediction=tokenizer.decode(tokens, skip_special_tokens=True),
                                            new_tokens=len(tokens), finished=flag)
                                       for i, tokens, flag in zip(batch, sequences, finished, strict=True)]
                            store.commit(output, config, index, records, len(batch))
                            progress.update(len(records))
                        del features
            finally:
                if inference is not None:
                    save_stage(output, 'inference', inference)
    finally:
        monitor.stop()


def run(args, frames):
    from filelock import FileLock

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / '.run.lock', timeout=0):
        cache = FeatureCache(args.feature_cache, args.split, frames) if args.feature_cache else None
        files = {}
        if cache is None and args.dataset_dir is not None:
            files = {name: resolve_file(name, args.dataset_dir) for frame in frames for name in frame.images}
        prompts = [build_prompt(frame, question) for frame in frames for question in frame.questions]
        sample_ids = [f'{frame.id}/{question.kind}' for frame in frames for question in frame.questions]
        identity = dict(
            schema='maplm-drivemm-v1', model=MODEL_ID, model_revision=MODEL_REVISION, model_code=OFFICIAL_COMMIT,
            dataset=DATASET, revision=REVISION, split=args.split, annotation_sha256=ANNOTATION_SHA256[args.split],
            views=args.views, frames=[frame.id for frame in frames],
            local_image_hashes={name: sha256(path) for name, path in files.items()},
            prompts=prompts, max_new_tokens=args.max_new_tokens, decoding='greedy',
        )
        if cache is not None:
            identity['feature_cache_fingerprint'] = cache.fingerprint
        config = store.init_run(output, identity, sample_ids=sample_ids)
        done = store.committed(output, config)
        if set(done) != set(range(len(prompts))):
            infer(args, frames, prompts, files, output, config, done, cache=cache)
            done = store.committed(output, config)
        predictions, metrics = evaluate(frames, done)
        metrics.update(dataset=DATASET, revision=REVISION, split=args.split, views=args.views,
                       vision_input='feature-cache' if cache is not None else 'images',
                       run_fingerprint=config['fingerprint'])
        temp = output / 'predictions.jsonl.tmp'
        with temp.open('w', encoding='utf-8', newline='\n') as handle:
            for row in predictions:
                handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        temp.replace(output / 'predictions.jsonl')
        write_json(output / 'metrics.json', metrics)
        print(json.dumps(metrics, indent=2))


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=SPLIT_FRAMES, default='test')
    parser.add_argument('--views', choices=VIEW_MODES, help='Defaults to front-bev, or all with --feature-cache')
    parser.add_argument('--dataset-dir', type=Path, help='Local MAPLM snapshot root containing data/<split>')
    parser.add_argument('--feature-cache', type=Path, action='append',
                        help='Completed four-view MAPLM cache directory; repeat for multiple parts')
    parser.add_argument('--model-dir', type=Path, help='Local pinned DriveMM checkpoint. Downloads automatically if omitted.')
    parser.add_argument('--limit', type=positive_int, help='Run only the first N frames for a smoke test')
    parser.add_argument('--batch-size', type=positive_int, default=1, help='Questions per batch, from the same frame')
    parser.add_argument('--max-new-tokens', type=positive_int, default=48)
    parser.add_argument('--output', type=Path, help='Run directory for predictions, scores and resume receipts')
    parser.add_argument('--inspect', action='store_true', help='Validate annotation and show a prompt without loading weights')
    args = parser.parse_args()
    if not args.inspect and args.output is None:
        parser.error('--output is required for inference')
    if args.limit is not None and args.limit > SPLIT_FRAMES[args.split]:
        parser.error('--limit exceeds the split frame count')
    args.views = args.views or ('all' if args.feature_cache else 'front-bev')
    if args.feature_cache and args.views != 'all':
        parser.error('--feature-cache requires --views all')

    annotation = resolve_file(f'data/{args.split}/{args.split}.json', args.dataset_dir)
    frames = load_frames(annotation, args.split, args.views, limit=args.limit)
    if args.inspect:
        print(f'{args.split}: {len(frames)} frames, {len(frames) * len(QUESTION_TYPES)} questions, {args.views}')
        print(json.dumps(dict(frame=frames[0].id, images=frames[0].images,
                              prompt=build_prompt(frames[0], frames[0].questions[0])), indent=2))
        return
    run(args, frames)


if __name__ == '__main__':
    main()
