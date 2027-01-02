"""Sum32 / MAP-QCTS / Prune2Drive quality runs on DriveLMM-o1.

  attention --checkpoint-dir CK --cache-dir CACHE --out ATTN_DIR
      -> ATTN_DIR/{attn_last.npy, run.json}                       (every question, resumable)
  reference --checkpoint-dir CK --cache-dir CACHE --out SEL_DIR [--attn ATTN_DIR]
      -> SEL_DIR/{ref_attention.npy, ref_meta.json}               (qcts only; --attn: first compare 8 questions with an export
                                                                   made on another machine -> check.json)
  question-mean --checkpoint-dir CK --cache-dir CACHE --out MEAN_DIR
      -> MEAN_DIR/{attn_mean_q.npy, attn_mean_qa.npy, run.json, ref_attention_mean.npy, ref_meta_mean.json}   (qcts_mean_*, agile_*,
                                                                   resumable; `select --attn MEAN_DIR` reads all of them)
  select    --config NAME --attn ATTN_DIR --out SEL_DIR [--cache-dir CACHE]          (CACHE: qcts_mean_q_57_div19, div_76,
                                                                   div_raw_76, tfps_pre_76, agile_*; div_* and tfps_pre_76 need no --attn)
      -> SEL_DIR/<config>.npz, <config>_stats.json                (CPU)
  select    --config prune2drive_76_pre --from-run RUN --out SEL_DIR     (tokens of a finished prune2drive_76 run; already in
                                                                   drivelmm_o1_select/data)
  select    --config prunesid_dyn_{153,76} --cache-dir CACHE --out SEL_DIR           (CPU)
  select    --config hawk_{153,76} --weights FILE --checkpoint-dir CK --cache-dir CACHE --out SEL_DIR      (layer 0 of the model)
  hawk-measure --checkpoint-dir CK --images-zip ZIP --train-json DriveLMMo1_TRAIN.json --out DIR [--limit N] [--blind-layers all]
      -> DIR/{losses.jsonl, weights.json, run.json, resources.json}   (HAWK head weights from the questions of
                                                                   data/hawk_calibration.json; resumable, also after --limit; --blind-layers all:
                                                                   hide the image from the head in every layer, not only layer 0)
  hawk-weights --out DIR                                          (weights.json again from losses.jsonl; CPU)
  generate  --config NAME --checkpoint-dir CK --cache-dir CACHE --out OUT [--selection SEL_DIR] [--limit N]
            [--reuse-open RUN]                                     (copy the open questions of a finished run with the same tokens)
      -> OUT/NAME/{run.json, predictions.jsonl, stages.jsonl, resources.json, merge.json}   (resumable)
ATTN_DIR holds attn_last.npy and run.json, of `attention` or of the base run. ACC: python -m drivelmm_o1_prune acc --run-dir OUT/NAME
"""
import argparse
from pathlib import Path

from drivelmm_o1.files import write_json

from . import config


def _load(args, capture):
    import torch
    from drivelmm_o1.data import load_samples
    from drivelmm_o1.merge import format_report, make_probe
    from drivelmm_o1.model import load_model, load_tokenizer
    from drivelmm_o1.runner import Engine
    dtype = getattr(torch, config.DTYPE)
    tokenizer = load_tokenizer(args.checkpoint_dir)
    model = load_model(args.checkpoint_dir, device=args.device, dtype=dtype, drop_vision=True, capture=capture,
                       probe_ids=make_probe(tokenizer, load_samples()))
    print(format_report(model.merge_report))
    engine = Engine(model, tokenizer, capture=capture, device=args.device, max_new_tokens=config.GENERATION['max_new_tokens'],
                    min_new_tokens=config.GENERATION['min_new_tokens'])
    if engine.layers != config.LAYERS or engine.image_tokens != config.VISUAL:
        raise ValueError(f'the configs are for {config.LAYERS} layers and {config.VISUAL} visual tokens; '
                         f'the checkpoint has {engine.layers} and {engine.image_tokens}')
    return engine


def _engine(args, capture):
    import torch
    from drivelmm_o1.runner import CacheSource
    from drivelmm_o1.vision_cache.cache import FeatureStore
    engine = _load(args, capture)
    source = CacheSource(FeatureStore.open(args.cache_dir), args.device, dtype=getattr(torch, config.DTYPE), tokens_per_view=engine.tokens_per_view)
    return engine, source


def cmd_attention(args):
    from drivelmm_o1.data import load_samples
    from drivelmm_o1.model import capture_for
    from .reference import extract_questions
    samples = load_samples()
    engine, source = _engine(args, capture_for(args.checkpoint_dir))
    array = extract_questions(engine, source, samples, args.out, batch_size=args.batch_size)
    print(f'question attention: {array.shape} -> {Path(args.out) / "attn_last.npy"}')


def cmd_reference(args):
    from drivelmm_o1.data import load_samples
    from drivelmm_o1.model import capture_for
    from .reference import check_against_saved, extract
    samples = load_samples()
    engine, source = _engine(args, capture_for(args.checkpoint_dir))
    if args.attn:
        report = check_against_saved(engine, source, samples, args.attn, batch_size=args.batch_size)
        print(f'check against the saved export: min cosine {report["min_cosine"]:.6f}, max abs diff {report["max_abs_diff"]:.2e}')
        write_json(Path(args.out) / 'check.json', report)
    array = extract(engine, source, samples, args.out, batch_size=args.batch_size)
    print(f'reference attention: {array.shape}')


def cmd_question_mean(args):
    from drivelmm_o1.data import load_samples
    from .question_mean import capture_for, extract_question_means, extract_reference_mean
    samples = load_samples()
    engine, source = _engine(args, capture_for(args.checkpoint_dir))
    array = extract_reference_mean(engine, source, samples, args.out, batch_size=args.batch_size)
    print(f'reference mean: {array.shape}')
    extract_question_means(engine, source, samples, args.out, batch_size=args.batch_size)
    print(f'question means: {len(samples)} questions -> {args.out}')


def cmd_select(args):
    from drivelmm_o1.data import load_samples
    from .runner import replay, select
    method = config.method_config(args.config)
    if method['family'] != 'scores':
        print(f'{method["name"]}: nothing to select offline')
        return
    if (method['score'] == 'replay') != bool(args.from_run):
        raise SystemExit(f'{method["name"]} ' + (f'needs --from-run (a finished {method["source"]} run)' if method['score'] == 'replay' else 'takes no --from-run'))
    if method['score'] == 'replay':
        selected = replay(method, load_samples(), args.from_run, args.out)
        print(f'{method["name"]}: {selected.shape} tokens of {args.from_run} -> {Path(args.out) / (method["name"] + ".npz")}')
        return
    if method['score'] == 'hawk':
        if not (args.weights and args.checkpoint_dir and args.cache_dir):
            raise SystemExit(f'{method["name"]} needs --weights, --checkpoint-dir and --cache-dir')
        engine, source = _engine(args, None)
        selected = select(method, load_samples(), None, args.out, engine=engine, source=source, weights=args.weights)
        print(f'{method["name"]}: selected {selected.shape} -> {Path(args.out) / (method["name"] + ".npz")}')
        return
    features = None
    if 'diversity' in method or 'variant' in method or method['score'] in ('tfps', 'prunesid'):
        if not args.cache_dir:
            raise SystemExit(f'{method["name"]} needs --cache-dir')
        from drivelmm_o1.vision_cache.cache import FeatureStore
        features = FeatureStore.open(args.cache_dir)
    if method['score'] not in ('diversity', 'tfps', 'prunesid') and not args.attn:
        raise SystemExit(f'{method["name"]} needs --attn')
    selected = select(method, load_samples(), args.attn, args.out, reference_dir=args.attn if method.get('query') else args.out, features=features)
    print(f'{method["name"]}: selected {selected.shape} -> {Path(args.out) / (method["name"] + ".npz")}')


def _print_weights(report, out):
    halves = f', correlation of the two halves {report["half_correlation"]:.3f}' if 'halves' in report else ''
    print(f'{report["questions"]} questions, mean loss {report["mean_loss"]:.3f}{halves}, complete: {report["complete"]} -> {Path(out) / "weights.json"}')


def cmd_hawk_measure(args):
    import torch
    from drivelmm_o1.files import read_json
    from drivelmm_o1.monitor import ResourceMonitor, environment, format_resources
    from drivelmm_o1.vision_cache.build import encode_frame
    from drivelmm_o1.vision_cache.encoder import load_tower
    from . import hawk_weights as hw
    samples, images = hw.load_samples(args.train_json, read_json(hw.CALIBRATION)['ids']), hw.ZipImages(args.images_zip)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    gpu = int(args.device.split(':')[1]) if args.device.startswith('cuda:') else (0 if args.device == 'cuda' else None)
    monitor = ResourceMonitor([args.out, args.checkpoint_dir], gpu=gpu).start()
    try:
        env = environment([args.out, args.checkpoint_dir])
        engine = _load(args, None)
        towers = [load_tower(args.checkpoint_dir, dtype=d, device=args.device) for d in (torch.float16, torch.float32)]      # as the Part A cache
        encode = lambda pixels: encode_frame(*towers, pixels, args.device, torch.float16)[0]                                  # noqa: E731
        report = hw.measure(engine, encode, images, samples, args.out, monitor, size=engine.model.config.force_image_size, limit=args.limit,
                            env=env, blind_layers=args.blind_layers)
    finally:
        monitor.stop()
    if (Path(args.out) / 'resources.json').exists():
        print(format_resources(read_json(Path(args.out) / 'resources.json')))
    _print_weights(report, args.out)


def cmd_hawk_weights(args):
    from .hawk_weights import save_weights
    _print_weights(save_weights(args.out), args.out)


def cmd_generate(args):
    from drivelmm_o1.data import load_samples
    from drivelmm_o1.monitor import ResourceMonitor, environment
    from .runner import load_selection, run
    method = config.method_config(args.config)
    samples = load_samples()
    if args.limit:
        samples = samples[:args.limit]
    selected = None
    if method['family'] == 'scores':
        if not args.selection:
            raise SystemExit(f'{method["name"]} needs --selection (run `select` first)')
        selected = load_selection(args.selection, method, samples)
    out = Path(args.out) / method['name']
    out.mkdir(parents=True, exist_ok=True)
    gpu = int(args.device.split(':')[1]) if args.device.startswith('cuda:') else (0 if args.device == 'cuda' else None)
    monitor = ResourceMonitor([out, args.checkpoint_dir], gpu=gpu).start()
    try:
        env = environment([out, args.checkpoint_dir])
        engine, source = _engine(args, None)
        write_json(out / 'merge.json', engine.model.merge_report)
        run(engine, source, samples, method, out, args.batch_size, monitor, selected=selected, env=env, reuse=args.reuse_open)
    finally:
        monitor.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(prog='drivelmm_o1_select', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name, func in (('attention', cmd_attention), ('reference', cmd_reference), ('question-mean', cmd_question_mean), ('select', cmd_select),
                       ('hawk-measure', cmd_hawk_measure), ('hawk-weights', cmd_hawk_weights), ('generate', cmd_generate)):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        p.add_argument('--out', required=True)
        if name in ('select', 'generate'):
            p.add_argument('--config', required=True, choices=[c['name'] for c in config.ALL_CONFIGS])
        if name in ('reference', 'select'):
            p.add_argument('--attn')
        if name == 'select':
            p.add_argument('--cache-dir')
            p.add_argument('--from-run')
            p.add_argument('--weights')
            p.add_argument('--checkpoint-dir')
            p.add_argument('--device', default='cuda:0')
        if name == 'hawk-measure':
            p.add_argument('--checkpoint-dir', required=True)
            p.add_argument('--images-zip', required=True)
            p.add_argument('--train-json', required=True)
            p.add_argument('--blind-layers', choices=['first', 'all'], default='first')
            p.add_argument('--limit', type=int)
            p.add_argument('--device', default='cuda:0')
        if name not in ('select', 'hawk-measure', 'hawk-weights'):
            p.add_argument('--checkpoint-dir', required=True)
            p.add_argument('--cache-dir', required=True)
            p.add_argument('--batch-size', type=int, default=config.BATCH_SIZE)
            p.add_argument('--device', default='cuda:0')
        if name == 'generate':
            p.add_argument('--selection')
            p.add_argument('--limit', type=int)
            p.add_argument('--reuse-open')
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
