"""Command line for every stage (Part A runs from its Kaggle notebook, Part B from scripts/colab_partB.sh; both call these commands).

  python -m drivelmm_o1.cli cache    --checkpoint-dir CK --image-root IMG --out CACHE [--limit-frames N]
  python -m drivelmm_o1.cli generate --checkpoint-dir CK (--image-root IMG | --cache-dir CACHE) --out RUN [--smoke-per-type 15] [--batch-size 1]
  python -m drivelmm_o1.cli fetch-cache --dataset OWNER/NAME [--sha256 H] [--write-path FILE]
  python -m drivelmm_o1.cli score    --run-dir RUN
  python -m drivelmm_o1.cli resources --dir RUN_OR_CACHE
  python -m drivelmm_o1.cli judge    --run-dir RUN --set 10|100|full [--batch] | --status | --dry-run | --probe   (MVPruner judge, see drivelmm_o1/judge.py)
"""
import argparse
import json
from pathlib import Path

from .data import load_samples, stratified_subset
from .files import read_json, write_json
from .monitor import ResourceMonitor, environment, format_resources, measured


def _samples(args):
    samples = load_samples()
    if args.smoke_per_type:
        samples = stratified_subset(samples, args.smoke_per_type)
    if args.limit:
        samples = samples[:args.limit]
    return samples


def _dtype(args):
    import torch
    return dict(bf16=torch.bfloat16, fp16=torch.float16, fp32=torch.float32)[args.dtype]


def _gpu(device):
    return int(device.split(':')[1]) if device.startswith('cuda') else None


def _image_size(checkpoint_dir):
    config = json.loads((Path(checkpoint_dir) / 'config.json').read_text(encoding='utf-8'))
    return config['force_image_size'] or config['vision_config']['image_size']


def cmd_download(args):
    """Download the pinned checkpoint (`vision`: shards 1+4 only, `full`: everything) and record disk/RAM peaks of the download."""
    from . import sources
    out = Path(args.checkpoint_dir)
    out.mkdir(parents=True, exist_ok=True)
    monitor = ResourceMonitor([out]).start()
    try:
        env = environment([out])
        with measured(monitor, Path(args.resources_dir), f'download_{args.what}', env):
            (sources.download_vision if args.what == 'vision' else sources.download_full)(out)
    finally:
        monitor.stop()


def cmd_fetch_cache(args):
    """Download + verify the Part A cache dataset; `--write-path` stores the folder for the later commands."""
    from . import sources
    folder, manifest = sources.fetch_cache(args.dataset, args.sha256, args.write_path)
    print(f'cache ok: {folder} | frames {len(manifest["frames"])} | sha256 {manifest["sha256"][:16]}')


def cmd_report(args):
    from .report import compare_runs, marker_report
    if args.compare_with:
        print(json.dumps(compare_runs(args.run_dir, args.compare_with), indent=2))
    merge_file = Path(args.run_dir) / 'merge.json'
    if merge_file.exists():
        print(json.dumps({'merge': read_json(merge_file)}, indent=2))
    ids = set(read_json(Path(args.run_dir) / 'samples.json'))
    print(json.dumps(marker_report(args.run_dir, [s for s in load_samples() if s['id'] in ids]), indent=2))


def cmd_cache(args):
    import torch
    from .vision_cache.build import build_cache
    out = Path(args.out)
    monitor = ResourceMonitor([out if out.exists() else out.parent, args.checkpoint_dir], gpu=0 if torch.cuda.is_available() else None).start()
    try:
        env = environment([out.parent])
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        dtype = torch.float16 if device == 'cuda' else torch.float32
        build_cache(args.checkpoint_dir, args.image_root, out, load_samples(), monitor, device=device, compute_dtype=dtype,
                    limit_frames=args.limit_frames, stop_after=args.stop_after, env=env)
    finally:
        monitor.stop()


def _load(args, out, monitor, env, samples, capture, cache_mode, device, dtype):
    """Model + tokenizer with the LoRA merged once and checked on a real question text (logits before/after); report -> out/merge.json."""
    from .merge import format_report, make_probe
    from .model import load_model, load_tokenizer
    tokenizer = load_tokenizer(args.checkpoint_dir)
    with measured(monitor, out, 'load_model', env):
        model = load_model(args.checkpoint_dir, device=device, dtype=dtype, drop_vision=cache_mode, capture=capture,
                           probe_ids=make_probe(tokenizer, samples))
    write_json(Path(out) / 'merge.json', model.merge_report)
    print(format_report(model.merge_report))
    return model, tokenizer


def cmd_generate(args):
    from .model import capture_for
    from .runner import CacheSource, Engine, ImageSource, run
    from .vision_cache.cache import FeatureStore
    samples = _samples(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'samples.json', [s['id'] for s in samples])
    device, dtype = args.device, _dtype(args)
    monitor = ResourceMonitor([out, args.checkpoint_dir], gpu=_gpu(device)).start()
    try:
        env = environment([out, args.checkpoint_dir])
        capture = capture_for(args.checkpoint_dir)
        cache_mode = bool(args.cache_dir)
        model, tokenizer = _load(args, out, monitor, env, samples, capture, cache_mode, device, dtype)
        engine = Engine(model, tokenizer, capture=capture, device=device, max_new_tokens=args.max_new_tokens)
        source = (CacheSource(FeatureStore.open(args.cache_dir), device, dtype, model.num_image_token) if cache_mode
                  else ImageSource(args.image_root, samples, device, dtype, size=_image_size(args.checkpoint_dir)))
        run(engine, source, samples, out, args.batch_size, monitor, env=env)
    finally:
        monitor.stop()


def cmd_calibrate(args):
    """Worst case = the longest prompts generating `--new-tokens` tokens each, batch 1,2,4.. until the first OOM."""
    from .calibrate import calibrate, format_table
    from .model import capture_for
    from .runner import CacheSource, Engine, ImageSource
    from .vision_cache.cache import FeatureStore
    samples = _samples(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device, dtype = args.device, _dtype(args)
    monitor = ResourceMonitor([out, args.checkpoint_dir], gpu=_gpu(device)).start()
    try:
        env = environment([out, args.checkpoint_dir])
        capture = capture_for(args.checkpoint_dir)
        cache_mode = bool(args.cache_dir)
        model, tokenizer = _load(args, out, monitor, env, samples, capture, cache_mode, device, dtype)
        engine = Engine(model, tokenizer, capture=capture, device=device)
        source = (CacheSource(FeatureStore.open(args.cache_dir), device, dtype, model.num_image_token) if cache_mode
                  else ImageSource(args.image_root, samples, device, dtype, size=_image_size(args.checkpoint_dir)))
        entries = sorted(engine.encode_all(samples), key=lambda e: -len(e['ids']))

        def generate(subset, new_tokens):
            engine.generate(subset, source.visual(subset), max_new_tokens=new_tokens, min_new_tokens=new_tokens)
        report = calibrate(generate, entries, args.new_tokens, monitor)
    finally:
        monitor.stop()
    write_json(out / 'calibration.json', report)
    print(format_table(report))


def cmd_preflight(args):
    """Scoring dependencies (Java METEOR) work, before any GPU time is spent."""
    from .scoring import coco_scores
    scores = coco_scores(['a red car drives along the road', 'a blue bus stops'], ['a red car drives along the road', ''])
    expected = dict(zip(('BLEU-1', 'METEOR', 'ROUGE-L', 'CIDEr'), (0.565, 0.655, 0.5, 5.0)))      # known values of this pair (Java 8 and 21 on Windows)
    wrong = {k: (round(scores[k], 3), v) for k, v in expected.items() if abs(scores[k] - v) > 0.01}
    if wrong:
        raise RuntimeError(f'scoring preflight: metrics differ from the known values on this machine (got, expected): {wrong}')
    print('scoring preflight ok:', {k: round(v, 3) for k, v in scores.items()})


def cmd_score(args):
    from .scoring import score_predictions
    run_dir = Path(args.run_dir)
    ids = read_json(run_dir / 'samples.json')
    by_id = {s['id']: s for s in load_samples()}
    answers = {}
    for line in (run_dir / 'predictions.jsonl').read_text(encoding='utf-8').splitlines():
        record = json.loads(line)
        answers[record['id']] = record['answer']
    scored = [by_id[i] for i in ids if i in answers]
    report = score_predictions(answers, scored)
    write_json(run_dir / 'scores.json', report)
    print(json.dumps({k: v for k, v in report.items() if not k.endswith('by_type')}, indent=2))


def cmd_resources(args):
    print(format_resources(read_json(Path(args.dir) / 'resources.json')))


def main(argv=None):
    import sys
    arguments = sys.argv[1:] if argv is None else list(argv)
    if arguments[:1] == ['judge']:  # stdlib-only judge, same as `python -m drivelmm_o1.judge ...`
        from . import judge
        sys.exit(judge.main(arguments[1:]))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('download')
    p.add_argument('--checkpoint-dir', required=True)
    p.add_argument('--what', choices=('vision', 'full'), required=True)
    p.add_argument('--resources-dir', required=True)
    p.set_defaults(func=cmd_download)
    p = sub.add_parser('fetch-cache')
    p.add_argument('--dataset', required=True)
    p.add_argument('--sha256')
    p.add_argument('--write-path')
    p.set_defaults(func=cmd_fetch_cache)
    p = sub.add_parser('report')
    p.add_argument('--run-dir', required=True)
    p.add_argument('--compare-with')
    p.set_defaults(func=cmd_report)
    p = sub.add_parser('cache')
    p.add_argument('--checkpoint-dir', required=True)
    p.add_argument('--image-root', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--limit-frames', type=int)
    p.add_argument('--stop-after', type=int)
    p.set_defaults(func=cmd_cache)
    p = sub.add_parser('generate')
    p.add_argument('--checkpoint-dir', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--dtype', choices=('bf16', 'fp16', 'fp32'), default='bf16')
    p.add_argument('--image-root')
    p.add_argument('--cache-dir')
    p.add_argument('--out', required=True)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--smoke-per-type', type=int)
    p.add_argument('--limit', type=int)
    p.add_argument('--max-new-tokens', type=int, default=2000)
    p.set_defaults(func=cmd_generate)
    p = sub.add_parser('calibrate')
    p.add_argument('--checkpoint-dir', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--dtype', choices=('bf16', 'fp16', 'fp32'), default='bf16')
    p.add_argument('--image-root')
    p.add_argument('--cache-dir')
    p.add_argument('--out', required=True)
    p.add_argument('--new-tokens', type=int, default=700)
    p.add_argument('--smoke-per-type', type=int)
    p.add_argument('--limit', type=int)
    p.set_defaults(func=cmd_calibrate)
    p = sub.add_parser('preflight')
    p.set_defaults(func=cmd_preflight)
    p = sub.add_parser('score')
    p.add_argument('--run-dir', required=True)
    p.set_defaults(func=cmd_score)
    p = sub.add_parser('resources')
    p.add_argument('--dir', required=True)
    p.set_defaults(func=cmd_resources)
    args = parser.parse_args(argv)
    if args.command in ('generate', 'calibrate') and bool(args.image_root) == bool(args.cache_dir):
        parser.error('give exactly one of --image-root / --cache-dir')
    args.func(args)


if __name__ == '__main__':
    main()
