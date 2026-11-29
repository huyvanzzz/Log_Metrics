"""Evaluate each scorer against the same continuous, per-question reference."""

import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata

from smolvlm_attention.data import _json_write
from .data import Stage, artifact
from .methods import SCORERS, Scoring, curves, default_methods, resolve_layers, validate_methods


def spearman(left, right):
    if len(left) < 2 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return None
    return float(np.corrcoef(rankdata(left), rankdata(right))[0, 1])


def top_k(size, percent):
    return (size * percent + 99) // 100


def metrics(scores, reference, percentages, *, question_size=None):
    scores, reference = np.asarray(scores, dtype=float), np.asarray(reference, dtype=float)
    if not len(scores) or not np.isfinite(scores).all() or not np.isfinite(reference).all():
        raise ValueError('Metrics require a nonempty set of aligned finite scores.')
    rho = spearman(scores, reference)
    result = dict(spearman=rho, kendall_tau_b=None if rho is None else float(kendalltau(scores, reference).statistic))
    order = np.argsort(-scores, kind='stable')
    ideal = np.argsort(-reference, kind='stable')
    gain = reference.clip(min=0)
    for percent in percentages:
        k = min(len(scores), top_k(question_size or len(scores), percent))
        result[f'k_{percent}'] = k
        result[f'overlap_{percent}'] = len(set(order[:k]) & set(ideal[:k])) / k
        discount = np.log2(np.arange(2, k+2))
        maximum = (gain[ideal[:k]] / discount).sum()
        result[f'ndcg_{percent}'] = float((gain[order[:k]] / discount).sum() / maximum) if maximum else None
    return result


def _scores(runtime, row, expected, methods, layers):
    needs_answer = any(SCORERS[spec['scorer']][1] for spec in methods)
    example = runtime.prepare(row, with_answer=needs_answer)
    if example.tokens != expected['tokens']:
        raise ValueError(f"Question token alignment changed at eval_id={row['eval_id']}.")
    scoring = Scoring(runtime, example, layers=layers)
    scored = []
    for spec in methods:
        family, needs_answer, _ = SCORERS[spec['scorer']]
        for layer, values in curves(scoring, spec).items():
            if len(values) != len(example.tokens):
                raise ValueError(f"Scorer {spec['name']} returned a vector of the wrong length.")
            present = [i for i, value in enumerate(values) if value is not None]
            ranks = [None] * len(values)
            for index, rank in zip(present, rankdata([-values[i] for i in present])):
                ranks[index] = float(rank)
            scored.append(dict(method=spec['name'], family=family, layer=layer,
                               ground_truth_required=needs_answer, scores=values, ranks=ranks))
    return dict(tokens=example.tokens, curves=scored)


def run_evaluation(runtime, reference, output, *, methods=None, layers=None, top_percentages=(10, 20, 50),
                   bootstrap=2000, seed=42, shared_support=True, visualization_examples=10):
    methods = default_methods() if methods is None else methods
    validate_methods(methods)
    layers = resolve_layers(runtime, layers)
    percentages = list(top_percentages)
    if (not percentages or len(set(percentages)) != len(percentages)
            or any(type(n) is not int or not 1 <= n <= 100 for n in percentages)
            or type(bootstrap) is not int or bootstrap < 0
            or type(visualization_examples) is not int or visualization_examples < 0):
        raise ValueError('Use distinct integer percentages and nonnegative bootstrap and example counts.')
    reference_manifest, references = artifact(reference, 'reference')
    if reference_manifest['runtime'] != runtime.identity:
        raise ValueError('Reference and evaluation must use the same runtime inputs.')
    from smolvlm_inference.cache import digest
    rows = reference_manifest['rows']
    stage = Stage(output, dict(stage='evaluation', runtime=runtime.identity, execution=runtime.execution,
                              methods=methods, layers=layers,
                              reference_sha256=digest(Path(reference) / 'results.json'), top_percentages=percentages,
                              bootstrap=bootstrap, seed=seed, shared_support=shared_support,
                              visualization_examples=visualization_examples), rows)
    scores = stage.compute(lambda row: _scores(runtime, row, references[row['eval_id']], methods, layers))

    details = []
    shifts = []
    for row, measured in zip(rows, scores):
        reference_scores = references[row['eval_id']]['ablations']
        common = [i for i in range(len(measured['tokens']))
                  if all(curve['scores'][i] is not None for curve in measured['curves'])]
        previous = {}
        for curve in measured['curves']:
            positions = common if shared_support else [i for i, value in enumerate(curve['scores']) if value is not None]
            if not positions:
                continue
            values = [curve['scores'][i] for i in positions]
            identity = {key: curve[key] for key in ('method', 'family', 'layer', 'ground_truth_required')}
            position_rho = spearman(values, positions)
            layer = curve['layer']
            if layer is not None:
                name = curve['method']
                if name in previous:
                    prior, prior_values = previous[name]
                    indices = [i for i in positions if prior_values[i] is not None]
                    rho = spearman([prior_values[i] for i in indices], [curve['scores'][i] for i in indices])
                    shifts.append(dict(eval_id=row['eval_id'], method=name, from_layer=prior, to_layer=layer,
                                       spearman=rho))
                previous[name] = (layer, curve['scores'])
            for mechanism, ref in reference_scores.items():
                detail = dict(eval_id=row['eval_id'], question_type=row['question_type'], **identity,
                              reference=mechanism, scored_tokens=len(positions), position_spearman=position_rho)
                result = metrics(values, [ref['scores'][i] for i in positions], percentages,
                                 question_size=len(measured['tokens']))
                details.append(dict(detail, **result))
    files = Path(output)
    _json_write(files / 'metrics_by_question.json', details)
    _json_write(files / 'layer_rank_changes.json', shifts)
    _json_write(files / 'reference_agreement.json', reference_agreement(references, percentages, bootstrap, seed))
    summary = summarize(details, percentages, bootstrap, seed)
    _json_write(files / 'summary.json', summary)
    write_csv(files / 'summary.csv', summary)
    from .visualization import render
    render(files, rows, scores, references, summary, examples=visualization_examples, seed=seed)
    return summary


def reference_agreement(references, percentages, bootstrap, seed):
    details = []
    for eval_id, row in references.items():
        for (left, a), (right, b) in combinations(row['ablations'].items(), 2):
            result = metrics(a['scores'], b['scores'], percentages)
            details.append(dict(eval_id=eval_id, reference=right, method=left, family='reference', layer=None,
                                ground_truth_required=True, position_spearman=None, **result))
    return dict(by_question=details, summary=summarize(details, percentages, bootstrap, seed))


def summarize(details, percentages, bootstrap, seed):
    groups = {}
    for row in details:
        identity = tuple(row[key] for key in ('reference', 'method', 'family', 'layer', 'ground_truth_required'))
        groups.setdefault(identity, []).append(row)
    fields = ['spearman', 'kendall_tau_b', 'position_spearman']
    fields += [f'{metric}_{percent}' for percent in percentages for metric in ('overlap', 'ndcg')]
    summary = []
    for identity, rows in groups.items():
        entry = dict(zip(('reference', 'method', 'family', 'layer', 'ground_truth_required'), identity))
        entry['questions'] = len(rows)
        for field in fields:
            values = np.array([row[field] for row in rows if row[field] is not None])
            entry[field] = float(values.mean()) if len(values) else None
            entry[f'{field}_n'] = len(values)
            if field == 'spearman':
                if bootstrap and len(values):
                    rng = np.random.default_rng(seed)
                    means = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(bootstrap)]
                    entry['spearman_ci_low'], entry['spearman_ci_high'] = np.quantile(means, [.025, .975]).tolist()
                else:
                    entry.update(spearman_ci_low=None, spearman_ci_high=None)
        summary.append(entry)
    return summary


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
