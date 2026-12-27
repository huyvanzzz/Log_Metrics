"""Trial selection, Pareto frontier, and CSV export."""
import csv
import json
from pathlib import Path
from typing import Sequence

from .evaluator import read_trial_logs

CSV_COLUMNS = (
    'trial_id',
    'stage',
    'w1',
    'w2',
    'w3',
    'w4',
    'sum_view_importance',
    'accuracy',
    'acc_LAN',
    'acc_SCN',
    'acc_QLT',
    'acc_INT',
    'penalty',
    'objective',
    'mean_retained_tokens',
    'actual_pruning_ratio',
    'layer_average_pruning_ratio',
    'cut_layer',
    'elapsed_time',
)


def select_best_objective(trials: Sequence[dict]) -> dict:
    """Select the trial with highest objective M(w) = Accuracy - 0.05 * sum(w_i)."""
    if not trials:
        raise ValueError('No optimization trials available for selection')
    return max(trials, key=lambda r: (float(r['objective']), float(r['accuracy'])))


def compute_pareto_frontier(trials: Sequence[dict]) -> list[dict]:
    """Non-dominated trials maximizing both `actual_pruning_ratio` and `accuracy`."""
    ordered = sorted(
        trials,
        key=lambda r: (-float(r['actual_pruning_ratio']), -float(r['accuracy'])),
    )
    frontier = []
    best_acc = float('-inf')
    for trial in ordered:
        acc = float(trial['accuracy'])
        if acc > best_acc:
            frontier.append(trial)
            best_acc = acc
    frontier.sort(key=lambda r: float(r['actual_pruning_ratio']))
    return frontier


def export_trials_csv(trials: Sequence[dict], csv_path: Path) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in trials:
            weights = r.get('view_importance') or [None, None, None, None]
            task_acc = r.get('task_accuracy') or {}
            writer.writerow({
                'trial_id': r['trial_id'],
                'stage': r.get('stage', 'tpe'),
                'w1': weights[0],
                'w2': weights[1],
                'w3': weights[2],
                'w4': weights[3],
                'sum_view_importance': r['sum_view_importance'],
                'accuracy': r['accuracy'],
                'acc_LAN': task_acc.get('LAN'),
                'acc_SCN': task_acc.get('SCN'),
                'acc_QLT': task_acc.get('QLT'),
                'acc_INT': task_acc.get('INT'),
                'penalty': r['penalty'],
                'objective': r['objective'],
                'mean_retained_tokens': r['mean_retained_tokens'],
                'actual_pruning_ratio': r['actual_pruning_ratio'],
                'layer_average_pruning_ratio': r.get('layer_average_pruning_ratio'),
                'cut_layer': r.get('cut_layer'),
                'elapsed_time': r['elapsed_time'],
            })


def analyze_trials(
    trials_jsonl: Path,
    output_dir: Path | None = None,
) -> dict:
    """Analyze all logged TPE trials, select best-objective config, and write summary JSON + CSV."""
    all_records = read_trial_logs(trials_jsonl)
    tpe_trials = [r for r in all_records if r.get('stage', 'tpe') == 'tpe']
    if not tpe_trials:
        raise ValueError(f'No TPE trials found in {trials_jsonl}')

    if len({r.get('search_version', 1) for r in tpe_trials}) > 1:
        raise ValueError('Search versions have different objectives. Analyze their logs separately.')
    best_obj = select_best_objective(tpe_trials)
    frontier = compute_pareto_frontier(tpe_trials)

    summary = {
        'num_tpe_trials': len(tpe_trials),
        'best_objective_trial': best_obj,
        'selected_view_importance': best_obj['view_importance'],
        'normalized_view_importance': [w / sum(best_obj['view_importance']) for w in best_obj['view_importance']],
        'pareto_frontier_count': len(frontier),
        'pareto_frontier': [
            {
                'trial_id': r['trial_id'],
                'view_importance': r['view_importance'],
                'accuracy': r['accuracy'],
                'objective': r['objective'],
                'actual_pruning_ratio': r['actual_pruning_ratio'],
                'mean_retained_tokens': r['mean_retained_tokens'],
            }
            for r in frontier
        ],
    }

    dest = Path(output_dir) if output_dir is not None else Path(trials_jsonl).parent
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'analysis_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    export_trials_csv(all_records, dest / 'trials.csv')
    return summary
