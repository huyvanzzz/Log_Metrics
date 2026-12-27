"""CLI for Prune2Drive (T-FPS + NNI TPE) on four-view MAPLM v1.5 with DriveMM."""
import argparse
import json
from shutil import copyfile
from pathlib import Path

from maplm_drivemm.data import resolve_file
from maplm_drivemm.prompt_study import MAX_NEW_TOKENS

from . import (
    DEFAULT_VIEW_IMPORTANCE,
    NUM_TRIALS,
    NUM_VIEWS,
    OPT_SAMPLES_PER_TASK,
    RANDOM_SEED,
    TRIAL_CONCURRENCY,
)
from .analysis import analyze_trials
from .evaluator import (
    DriveMMPrune2DriveRunner,
    append_trial_log,
    build_frame_and_entropy_cache,
)
from .sampling import create_opt_manifest, load_manifest, load_raw_qa_pool
from .tpe import launch_nni_experiment, run_inprocess_tpe, run_nni_trial


def _add_runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--model-dir', type=Path, default=None, help='Path to pinned DriveMM checkpoint directory')
    parser.add_argument('--dataset-dir', type=Path, default=None, help='Local MAPLM v1.5 snapshot directory')
    parser.add_argument('--feature-store', type=Path, default=None, help='Precomputed P1 FP16 feature store directory')
    parser.add_argument('--entropy-cache', type=Path, default=None, help='Precomputed SigLIP layer-0 entropy cache dir')
    parser.add_argument('--use-entropy', action='store_true', help='Enable the frame entropy experiment')
    parser.add_argument('--tfps-seed', type=int, help='Use seeded random first tokens instead of isolated tokens')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--max-new-tokens', type=int, default=MAX_NEW_TOKENS)
    parser.add_argument('--device', type=str, default='cuda:0')


def _make_runner(args, output_dir: Path) -> DriveMMPrune2DriveRunner:
    return DriveMMPrune2DriveRunner.from_checkpoint(
        args.model_dir,
        work_dir=output_dir,
        dataset_dir=args.dataset_dir,
        feature_store_dir=args.feature_store,
        entropy_cache_dir=args.entropy_cache,
        use_entropy=args.use_entropy,
        tfps_seed=args.tfps_seed,
        device=args.device,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')


def cmd_sample(args) -> None:
    manifest_path = args.output / 'opt_500_manifest.json' if args.output.is_dir() or args.output.suffix != '.json' else args.output
    payload = create_opt_manifest(
        manifest_path,
        dataset_dir=args.dataset_dir,
        split=args.split,
        per_task=args.per_task,
        seed=args.seed,
    )
    print(f'Saved fixed manifest to {manifest_path}')
    print(json.dumps(payload['summary'], indent=2))


def cmd_cache_entropy(args) -> None:
    if args.manifest is not None:
        samples, _ = load_manifest(args.manifest)
    else:
        annotation = resolve_file(f'data/{args.split}/{args.split}.json', args.dataset_dir)
        samples, _ = load_raw_qa_pool(annotation, args.split)
    info = build_frame_and_entropy_cache(
        samples,
        args.output,
        model_dir=args.model_dir,
        dataset_dir=args.dataset_dir,
        save_features=not args.entropy_only,
        save_entropy=args.command == 'cache-entropy',
        device=args.device,
    )
    print(json.dumps(info, indent=2))


def cmd_baseline(args) -> None:
    samples, _ = load_manifest(args.manifest)
    runner = _make_runner(args, args.output)
    record = runner.evaluate(
        samples,
        trial_id='baseline',
        view_importance=None,
        stage='baseline',
        save_predictions_path=args.output / 'baseline_predictions.jsonl',
    )
    _write_json(args.output / 'baseline.json', record)
    append_trial_log(args.output / 'trials.jsonl', record)
    print(json.dumps(record, indent=2))


def cmd_init(args) -> None:
    samples, _ = load_manifest(args.manifest)
    runner = _make_runner(args, args.output)
    weights = list(args.view_importance)
    if len(weights) != NUM_VIEWS:
        raise ValueError(f'Expected {NUM_VIEWS} view importance weights, got {len(weights)}')
    record = runner.evaluate(
        samples,
        trial_id='init',
        view_importance=weights,
        stage='init',
        save_predictions_path=args.output / 'init_predictions.jsonl',
    )
    _write_json(args.output / 'init.json', record)
    append_trial_log(args.output / 'trials.jsonl', record)
    print(json.dumps(record, indent=2))


def cmd_optimize(args) -> None:
    if args.runner == 'nni':
        launch_nni_experiment(
            manifest_path=args.manifest,
            output_dir=args.output,
            model_dir=args.model_dir,
            dataset_dir=args.dataset_dir,
            feature_store_dir=args.feature_store,
            entropy_cache_dir=args.entropy_cache,
            batch_size=args.batch_size,
            num_trials=args.num_trials,
            trial_concurrency=args.trial_concurrency,
            seed=args.seed,
            port=args.port,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            use_entropy=args.use_entropy,
            tfps_seed=args.tfps_seed,
        )
        analyze_trials(args.output / 'trials.jsonl', args.output)
        return

    samples, manifest = load_manifest(args.manifest)
    runner = _make_runner(args, args.output)
    run_inprocess_tpe(
        runner,
        samples,
        args.output,
        num_trials=args.num_trials,
        manifest_sha256=manifest['manifest_sha256'],
        seed=args.seed,
    )
    summary = analyze_trials(args.output / 'trials.jsonl', args.output)
    print('Best objective trial:', json.dumps(summary['best_objective_trial'], indent=2))


def cmd_nni_trial(args) -> None:
    samples, _ = load_manifest(args.manifest)
    runner = _make_runner(args, args.output)
    run_nni_trial(runner, samples, args.output)


def cmd_analyze(args) -> None:
    trials_path = args.trials if args.trials is not None else (args.output / 'trials.jsonl')
    summary = analyze_trials(trials_path, args.output)
    print(json.dumps(summary, indent=2))


def cmd_test(args) -> None:
    if args.view_importance is not None:
        weights = list(args.view_importance)
    else:
        summary_path = args.analysis_summary or (args.output / 'analysis_summary.json')
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        weights = summary['selected_view_importance']
        best = summary.get('best_objective_trial', {})
        if args.use_entropy != best.get('use_entropy', False) or args.tfps_seed != best.get('tfps_seed'):
            raise ValueError('Use the same entropy and T-FPS flags as the selected search, or pass --view-importance')
    if len(weights) != NUM_VIEWS:
        raise ValueError(f'Expected {NUM_VIEWS} view importance weights, got {len(weights)}')

    annotation = resolve_file(f'data/{args.split}/{args.split}.json', args.dataset_dir)
    samples, meta = load_raw_qa_pool(annotation, args.split)
    if args.limit is not None:
        samples = samples[: args.limit * 4]

    runner = _make_runner(args, args.output)
    record = runner.evaluate(
        samples,
        trial_id=f'{args.split}_eval',
        view_importance=weights,
        stage='test',
        pruning_ratio=args.pruning_percent / 100,
        save_predictions_path=args.output / f'{args.split}_{args.pruning_percent}_predictions.jsonl',
        extra={'split': args.split, 'annotation_sha256': meta['annotation_sha256']},
    )
    _write_json(args.output / f'{args.split}_result.json', record)
    # Keep the old entry point for consumers that read the most recent evaluation.
    copyfile(args.output / f'{args.split}_{args.pruning_percent}_predictions.jsonl',
             args.output / f'{args.split}_predictions.jsonl')
    _write_json(args.output / f'{args.split}_{args.pruning_percent}_result.json', record)
    print(json.dumps(record, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Prune2Drive (T-FPS + NNI TPE) on MAPLM v1.5 with DriveMM')
    sub = parser.add_subparsers(dest='command', required=True)

    p_sample = sub.add_parser('sample', help='Sample fixed 500-QA balanced scene-diverse manifest from train')
    p_sample.add_argument('--output', type=Path, required=True)
    p_sample.add_argument('--dataset-dir', type=Path, default=None)
    p_sample.add_argument('--split', type=str, default='train')
    p_sample.add_argument('--per-task', type=int, default=OPT_SAMPLES_PER_TASK)
    p_sample.add_argument('--seed', type=int, default=RANDOM_SEED)
    p_sample.set_defaults(func=cmd_sample)

    for command, help_text in [('cache-features', 'Precompute projected FP16 features'),
                               ('cache-entropy', 'Cache optional entropy and FP16 features')]:
        p_cache = sub.add_parser(command, help=help_text)
        p_cache.add_argument('--output', type=Path, required=True)
        p_cache.add_argument('--manifest', type=Path, default=None)
        p_cache.add_argument('--split', type=str, default='test')
        p_cache.add_argument('--model-dir', type=Path, default=None)
        p_cache.add_argument('--dataset-dir', type=Path, default=None)
        if command == 'cache-entropy':
            p_cache.add_argument('--entropy-only', action='store_true')
        else:
            p_cache.set_defaults(entropy_only=False)
        p_cache.add_argument('--device', type=str, default='cuda:0')
        p_cache.set_defaults(func=cmd_cache_entropy)

    p_base = sub.add_parser('baseline', help='Stage 1: Full-token baseline on 500-QA manifest')
    p_base.add_argument('--manifest', type=Path, required=True)
    p_base.add_argument('--output', type=Path, required=True)
    _add_runtime_args(p_base)
    p_base.set_defaults(func=cmd_baseline)

    p_init = sub.add_parser('init', help='Stage 2: Initial [0.25, 0.25, 0.25, 0.25] evaluation on 500-QA manifest')
    p_init.add_argument('--manifest', type=Path, required=True)
    p_init.add_argument('--output', type=Path, required=True)
    p_init.add_argument('--view-importance', type=float, nargs=NUM_VIEWS, default=list(DEFAULT_VIEW_IMPORTANCE))
    _add_runtime_args(p_init)
    p_init.set_defaults(func=cmd_init)

    p_opt = sub.add_parser('optimize', help='Stage 3: 100-trial NNI TPE optimization on 500-QA manifest')
    p_opt.add_argument('--manifest', type=Path, required=True)
    p_opt.add_argument('--output', type=Path, required=True)
    p_opt.add_argument('--runner', choices=('inprocess', 'nni'), default='inprocess')
    p_opt.add_argument('--num-trials', type=int, default=NUM_TRIALS)
    p_opt.add_argument('--trial-concurrency', type=int, default=TRIAL_CONCURRENCY)
    p_opt.add_argument('--seed', type=int, default=RANDOM_SEED)
    p_opt.add_argument('--port', type=int, default=18091)
    _add_runtime_args(p_opt)
    p_opt.set_defaults(func=cmd_optimize)

    p_nni = sub.add_parser('nni-trial', help='Single NNI trial entrypoint invoked by NNI Experiment')
    p_nni.add_argument('--manifest', type=Path, required=True)
    p_nni.add_argument('--output', type=Path, required=True)
    _add_runtime_args(p_nni)
    p_nni.set_defaults(func=cmd_nni_trial)

    p_ana = sub.add_parser('analyze', help='Stage 4: Select best objective config and compute Pareto frontier')
    p_ana.add_argument('--output', type=Path, required=True)
    p_ana.add_argument('--trials', type=Path, default=None)
    p_ana.set_defaults(func=cmd_analyze)

    p_test = sub.add_parser('test', help='Stage 5: Evaluate fixed best view_importance on full MAPLM test set')
    p_test.add_argument('--output', type=Path, required=True)
    p_test.add_argument('--pruning-percent', type=int, choices=(90, 95), default=90,
                        help='Mean visual pruning across decoder layers')
    p_test.add_argument('--split', type=str, default='test')
    p_test.add_argument('--limit', type=int, default=None, help='Optional frame limit for smoke test')
    p_test.add_argument('--view-importance', type=float, nargs=NUM_VIEWS, default=None)
    p_test.add_argument('--analysis-summary', type=Path, default=None)
    _add_runtime_args(p_test)
    p_test.set_defaults(func=cmd_test)

    return parser


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
