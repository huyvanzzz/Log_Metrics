"""NNI TPE optimization runners (in-process TpeTuner and standard NNI Experiment)."""
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from maplm_drivemm.prompt_study import MAX_NEW_TOKENS

from . import (
    DEFAULT_VIEW_IMPORTANCE,
    INITIAL_TRIAL,
    NUM_TRIALS,
    NUM_VIEWS,
    RANDOM_SEED,
    SEARCH_SPACE_BOUNDS,
    TRIAL_CONCURRENCY,
)
from .evaluator import append_trial_log, read_trial_logs
from .sampling import QASample


def build_search_space(low: float = SEARCH_SPACE_BOUNDS[0], high: float = SEARCH_SPACE_BOUNDS[1]) -> dict:
    """NNI search space: uniform [0.01, 1.0] for each of the 4 MAPLM views."""
    return {
        f'view_{i + 1}': {'_type': 'uniform', '_value': [float(low), float(high)]}
        for i in range(NUM_VIEWS)
    }


def params_to_view_importance(
    params: dict | None,
    default: Sequence[float] = DEFAULT_VIEW_IMPORTANCE,
) -> list[float]:
    """Extract unnormalized [view_1, view_2, view_3, view_4] from NNI parameters."""
    merged = {f'view_{i + 1}': float(default[i]) for i in range(NUM_VIEWS)}
    if params:
        for i in range(NUM_VIEWS):
            key = f'view_{i + 1}'
            if key in params:
                merged[key] = float(params[key])
    return [merged[f'view_{i + 1}'] for i in range(NUM_VIEWS)]


def run_inprocess_tpe(
    runner,
    samples: Sequence[QASample],
    output_dir: Path,
    *,
    num_trials: int = NUM_TRIALS,
    seed: int = RANDOM_SEED,
    low: float = SEARCH_SPACE_BOUNDS[0],
    high: float = SEARCH_SPACE_BOUNDS[1],
    manifest_sha256: str | None = None,
    save_trial_predictions: bool = False,
) -> list[dict]:
    """Run NNI's TpeTuner in-process so DriveMM stays loaded on GPU across all 100 trials."""
    from .tuner import WarmStartTuner

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / 'trials.jsonl'

    if not all(low <= weight <= high for weight in INITIAL_TRIAL) or num_trials < 1:
        raise ValueError('Search must include the initial weight 0.9 and at least one trial')
    tuner = WarmStartTuner(seed=seed)
    tuner.update_search_space(build_search_space(low, high))

    settings = {
        'tuner': 'nni_tpe_inprocess', 'seed': seed, 'manifest_sha256': manifest_sha256,
        'bounds': [low, high], 'penalty_weight': runner.penalty_weight,
        'use_entropy': runner.use_entropy, 'tfps_seed': runner.tfps_seed,
        'cut_layer': runner.fastv_k, 'retention_ratio': runner.retention_ratio,
        'search_version': 2, 'max_new_tokens': runner.max_new_tokens, 'alpha': runner.alpha,
    }
    records = sorted(
        (r for r in read_trial_logs(log_path) if r.get('stage') == 'tpe'),
        key=lambda r: int(r['trial_id']),
    )
    if num_trials < len(records):
        raise ValueError('The requested trial count is smaller than the existing history')
    # Reproduce the sequence before resuming. NNI associates results with its own generated IDs.
    for tid, record in enumerate(records):
        if tid != int(record['trial_id']) or any(record.get(k) != v for k, v in settings.items()):
            raise ValueError('Incompatible TPE history. Use a separate output directory for each run.')
        params = tuner.generate_parameters(tid)
        if params_to_view_importance(params) != record['view_importance']:
            raise ValueError(f'TPE replay diverged at trial {tid}. Check the seed and NNI version.')
        tuner.receive_trial_result(tid, params, float(record['objective']))

    for trial_id in range(len(records), num_trials):
        params = tuner.generate_parameters(trial_id)
        view_importance = params_to_view_importance(params)
        options = {}
        if save_trial_predictions:
            options['save_predictions_path'] = output_dir / 'predictions' / f'trial_{trial_id:03d}.jsonl'
        record = runner.evaluate(
            samples,
            **options,
            trial_id=trial_id,
            view_importance=view_importance,
            stage='tpe',
            extra=settings,
        )
        tuner.receive_trial_result(trial_id, params, float(record['objective']))
        append_trial_log(log_path, record)
        records.append(record)
        print(
            f"[TPE {trial_id + 1}/{num_trials}] w={[round(w, 4) for w in view_importance]} "
            f"acc={record['accuracy']:.4f} pen={record['penalty']:.4f} "
            f"obj={record['objective']:.4f} prune={record['actual_pruning_ratio']:.4f} "
            f"time={record['elapsed_time']:.1f}s",
            flush=True,
        )

    return records


def run_nni_trial(
    runner,
    samples: Sequence[QASample],
    output_dir: Path,
) -> dict:
    """Single NNI trial entrypoint invoked by `nni.experiment.Experiment`."""
    import nni

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / 'trials.jsonl'

    params = nni.get_next_parameter()
    view_importance = params_to_view_importance(params)
    nni_trial_id = nni.get_trial_id()
    seq_id = nni.get_sequence_id()

    record = runner.evaluate(
        samples,
        trial_id=seq_id,
        view_importance=view_importance,
        stage='tpe',
        extra={
            'tuner': 'nni_experiment_tpe', 'nni_trial_id': nni_trial_id,
            'search_version': 2, 'penalty_weight': runner.penalty_weight,
            'bounds': list(SEARCH_SPACE_BOUNDS),
        },
    )
    append_trial_log(log_path, record)
    nni.report_final_result(float(record['objective']))
    return record


def launch_nni_experiment(
    *,
    manifest_path: Path,
    output_dir: Path,
    model_dir: Path | None = None,
    dataset_dir: Path | None = None,
    feature_store_dir: Path | None = None,
    entropy_cache_dir: Path | None = None,
    batch_size: int = 4,
    num_trials: int = NUM_TRIALS,
    trial_concurrency: int = TRIAL_CONCURRENCY,
    seed: int = RANDOM_SEED,
    port: int = 18091,
    use_entropy: bool = False,
    tfps_seed: int | None = None,
    max_new_tokens: int = MAX_NEW_TOKENS,
    device: str = 'cuda:0',
) -> None:
    """Launch a local NNI TPE experiment matching Prune2Drive/scripts/run_drive_nni.py."""
    from nni.experiment import Experiment
    from nni.experiment.config.algorithm import CustomAlgorithmConfig

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if any(r.get('stage') == 'tpe' for r in read_trial_logs(output_dir / 'trials.jsonl')):
        raise ValueError('Start an NNI experiment in a fresh output directory')
    cmd = [
        sys.executable, '-u', '-m', 'maplm_drivemm.prune2drive', 'nni-trial',
        '--manifest', str(Path(manifest_path).resolve()),
        '--output', str(output_dir),
        '--batch-size', str(batch_size), '--device', device,
        '--max-new-tokens', str(max_new_tokens),
    ]
    if use_entropy:
        cmd.append('--use-entropy')
    if tfps_seed is not None:
        cmd += ['--tfps-seed', str(tfps_seed)]
    if model_dir is not None:
        cmd += ['--model-dir', str(Path(model_dir).resolve())]
    if dataset_dir is not None:
        cmd += ['--dataset-dir', str(Path(dataset_dir).resolve())]
    if feature_store_dir is not None:
        cmd += ['--feature-store', str(Path(feature_store_dir).resolve())]
    if entropy_cache_dir is not None:
        cmd += ['--entropy-cache', str(Path(entropy_cache_dir).resolve())]

    experiment = Experiment('local')
    experiment.config.experiment_name = 'maplm_prune2drive_tpe'
    experiment.config.trial_command = subprocess.list2cmdline(cmd) if os.name == 'nt' else shlex.join(cmd)
    experiment.config.trial_code_directory = str(Path(__file__).resolve().parents[2])
    experiment.config.experiment_working_directory = str(output_dir / 'nni_logs')
    experiment.config.search_space = build_search_space()
    experiment.config.tuner = CustomAlgorithmConfig(
        class_name=f'{__package__}.tuner.WarmStartTuner',
        code_directory=experiment.config.trial_code_directory,
        class_args={'optimize_mode': 'maximize', 'seed': int(seed)},
    )
    experiment.config.max_trial_number = int(num_trials)
    experiment.config.trial_concurrency = int(trial_concurrency)
    if not experiment.run(port=port, wait_completion=True):
        raise RuntimeError('NNI experiment failed')
