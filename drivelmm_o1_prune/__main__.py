"""MVPruner / FastV quality benchmark on DriveLMM-o1.

  python -m drivelmm_o1_prune generate --config NAME --checkpoint-dir CK --cache-dir CACHE --out OUT [--limit N] [--batch-size 4] [--device cuda:0]
      -> OUT/NAME/{run.json, predictions.jsonl, stages.jsonl, resources.json, merge.json}   (resumable)
  python -m drivelmm_o1_prune acc --run-dir OUT/NAME [--base-run BASE_RUN] [--partial]
      -> OUT/NAME/acc.json  (the base run folder is only read)
GPT score: python -m drivelmm_o1.judge --run-dir OUT/NAME ... (unchanged).
"""
import argparse
import json
from pathlib import Path

from drivelmm_o1.files import write_json

from . import config


def _gpu(device):
    return int(device.split(':')[1]) if device.startswith('cuda:') else (0 if device == 'cuda' else None)


def cmd_generate(args):
    import torch
    from drivelmm_o1.data import load_samples
    from drivelmm_o1.merge import format_report, make_probe
    from drivelmm_o1.model import load_model, load_tokenizer
    from drivelmm_o1.monitor import ResourceMonitor, environment, measured
    from drivelmm_o1.runner import CacheSource, Engine
    from drivelmm_o1.vision_cache.cache import FeatureStore
    from .runner import run
    method = config.method_config(args.config)
    samples = load_samples()
    if args.limit:
        samples = samples[:args.limit]
    out = Path(args.out) / method['name']
    out.mkdir(parents=True, exist_ok=True)
    dtype = getattr(torch, config.DTYPE)
    store = FeatureStore.open(args.cache_dir, verify=args.verify_cache)
    monitor = ResourceMonitor([out, args.checkpoint_dir], gpu=_gpu(args.device)).start()
    try:
        env = environment([out, args.checkpoint_dir])
        tokenizer = load_tokenizer(args.checkpoint_dir)
        with measured(monitor, out, 'load_model', env):
            model = load_model(args.checkpoint_dir, device=args.device, dtype=dtype, drop_vision=True, capture=None,
                               probe_ids=make_probe(tokenizer, samples))
        write_json(out / 'merge.json', model.merge_report)
        print(format_report(model.merge_report))
        engine = Engine(model, tokenizer, capture=None, device=args.device, max_new_tokens=config.GENERATION['max_new_tokens'],
                        min_new_tokens=config.GENERATION['min_new_tokens'])
        if engine.layers != config.LAYERS or engine.image_tokens != config.VISUAL:
            raise ValueError(f'the configs are for {config.LAYERS} layers and {config.VISUAL} visual tokens; '
                             f'the checkpoint has {engine.layers} layers and {engine.image_tokens} visual tokens')
        source = CacheSource(store, args.device, dtype=dtype, tokens_per_view=engine.tokens_per_view)
        run(engine, source, samples, method, out, args.batch_size, monitor, env=env)
    finally:
        monitor.stop()


def cmd_acc(args):
    from drivelmm_o1.data import load_samples
    from .acc import accuracy
    samples = load_samples()
    result = accuracy(args.run_dir, samples, partial=args.partial)
    if args.base_run:
        result['base'] = accuracy(args.base_run, samples, partial=args.partial)
    write_json(Path(args.run_dir) / 'acc.json', result)
    for name, value in [('run', result)] + ([('base', result['base'])] if args.base_run else []):
        per_type = ' '.join(f"{q}:{v['accuracy']:.4f}" for q, v in value['per_qtype'].items())
        print(f"{name}: ACC {value['accuracy']:.4f} ({value['correct']}/{value['mcq_scored']} of {value['mcq_total']} MCQ, "
              f"missing {value['missing']}, no marker {value['no_marker']}) | {per_type}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('generate')
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint-dir', required=True)
    p.add_argument('--cache-dir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--batch-size', type=int, default=config.BATCH_SIZE)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--verify-cache', action='store_true', help='check the sha256 of the feature cache before running')
    p.set_defaults(func=cmd_generate)
    p = sub.add_parser('acc')
    p.add_argument('--run-dir', required=True)
    p.add_argument('--base-run')
    p.add_argument('--partial', action='store_true', help='score the MCQ rows present (smoke runs); default: refuse missing rows')
    p.set_defaults(func=cmd_acc)
    args = parser.parse_args(argv)
    if args.command == 'generate' and (args.batch_size < 1):
        parser.error('--batch-size must be positive')
    args.func(args)


if __name__ == '__main__':
    main()
