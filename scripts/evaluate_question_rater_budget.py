"""Calibrate question rater counts from ablation coverage using grouped cross-validation."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def read_reference(path):
    if path.is_dir():
        return (path / 'results.json').read_bytes()
    with ZipFile(path) as archive:
        return archive.read('results.json')


def summarize(gain, total, counts, rows, target):
    coverage = gain[np.arange(len(rows)), counts - 1]
    valid = np.isfinite(coverage)
    return dict(questions=len(rows), valid_questions=int(valid.sum()),
                mean_retention=float(np.mean(counts / total)),
                mean_tokens=float(np.mean(counts)),
                ratio_p10_p50_p90=np.quantile(counts / total, [.1, .5, .9]).tolist(),
                mean_coverage=float(coverage[valid].mean()),
                target_hit_rate=float(np.mean(coverage[valid] >= target - 1e-12)))


def coverage_curve(gain, order):
    positive = np.maximum(gain, 0)
    if positive.sum() == 0:
        return np.full(len(gain), np.nan)
    return np.cumsum(positive[order]) / positive.sum()


def choose(candidates, coverage, lengths, train, target):
    train_counts = candidates[:, train]
    retained = (train_counts / lengths[train]).mean(axis=1)
    captured = coverage[train[None, :], train_counts - 1]
    average = np.nanmean(captured, axis=1)
    eligible = np.flatnonzero(average >= target - 1e-12)
    # Among policies that meet the target, keep the smallest mean share of tokens.
    return min(eligible, key=lambda i: (retained[i], -average[i], i))


def evaluate(evaluation, reference, method, layer, targets, folds, seed, primary):
    manifest = json.loads((evaluation / 'manifest.json').read_bytes())
    raw = read_reference(reference)
    if sha256(raw).hexdigest() != manifest['reference_sha256']:
        raise ValueError('The reference results do not match this evaluation manifest.')
    refs = {row['eval_id']: row for row in json.loads(raw)}
    examples = manifest['rows']
    scored = {row['eval_id']: row for row in json.loads((evaluation / 'results.json').read_bytes())}
    frames = [tuple(sorted(row['camera_paths'].items())) for row in examples]
    frame_index = {frame: i for i, frame in enumerate(sorted(set(frames)))}
    if len(frame_index) < folds:
        raise ValueError('Each fold needs at least one distinct frame.')
    frame_ids = np.array([frame_index[frame] for frame in frames])
    splits = np.array_split(np.random.default_rng(seed).permutation(len(frame_index)), folds)

    lengths, gain_curves, oracle_curves, adaptive_counts = [], {}, {}, []
    powers = (.5, 1., 2., 4.)
    cutoffs = np.arange(1, 101) / 100
    settings = [(power, float(cutoff)) for power in powers for cutoff in cutoffs]
    for row in examples:
        key = row['eval_id']
        ref, observed = refs[key], scored[key]
        if ref['tokens'] != observed['tokens']:
            raise ValueError(f'Token positions differ for question {key}.')
        curve, = [curve for curve in observed['curves'] if curve['method'] == method and curve['layer'] == layer]
        if curve['ground_truth_required'] or any(s is None or s < 0 for s in curve['scores']):
            raise ValueError('Choose a prompt-only scorer with nonnegative scores at every question position.')
        scores = np.asarray(curve['scores'])
        order = np.argsort(-scores, kind='stable')
        lengths.append(len(scores))
        counts = []
        for power in powers:
            weights = (scores[order] / scores.max()) ** power if scores.max() else np.ones(len(scores))
            cumulative = np.cumsum(weights) / weights.sum()
            needed = 1 + np.searchsorted(cumulative, cutoffs)
            needed[-1] = len(scores)
            counts.extend(needed)
        adaptive_counts.append(counts)
        for mechanism, ablation in ref['ablations'].items():
            gain = np.asarray(ablation['scores'])
            gain_curves.setdefault(mechanism, []).append(coverage_curve(gain, order))
            oracle_curves.setdefault(mechanism, []).append(coverage_curve(gain, np.argsort(-gain, kind='stable')))

    lengths = np.array(lengths)
    rows = np.arange(len(lengths))
    padded = {key: np.array([np.pad(curve, (0, lengths.max() - len(curve)), constant_values=np.nan)
                             for curve in curves]) for key, curves in gain_curves.items()}
    fixed = (np.arange(1, 101)[:, None] * lengths + 99) // 100
    adaptive = np.array(adaptive_counts).T
    result = dict(method=method, layer=layer, questions=len(rows), frames=len(frame_index),
                  folds=folds, seed=seed, primary_reference=primary, targets={})
    for target in targets:
        chosen_fixed, chosen_adaptive = np.empty_like(lengths), np.empty_like(lengths)
        heldout = []
        for index, frame_group in enumerate(splits):
            test = np.isin(frame_ids, frame_group)
            train = rows[~test]
            f = choose(fixed, padded[primary], lengths, train, target)
            a = choose(adaptive, padded[primary], lengths, train, target)
            chosen_fixed[test], chosen_adaptive[test] = fixed[f, test], adaptive[a, test]
            heldout.append(dict(fold=index + 1, questions=int(test.sum()), fixed_percent=int(f) + 1,
                                adaptive_power=settings[a][0], adaptive_cutoff=settings[a][1]))
        comparison = {}
        for mechanism, matrix in padded.items():
            oracle = oracle_curves[mechanism]
            eligible = [i for i, curve in enumerate(oracle) if np.isfinite(curve[0])]
            minimum = np.array([np.searchsorted(oracle[i], target - 1e-12) + 1 for i in eligible])
            comparison[mechanism] = dict(
                oracle=dict(valid_questions=len(eligible),
                            ratio_p10_p50_p90=np.quantile(minimum / lengths[eligible], [.1, .5, .9]).tolist(),
                            median_tokens=float(np.median(minimum))),
                fixed_cv=summarize(matrix, lengths, chosen_fixed, rows, target),
                adaptive_cv=summarize(matrix, lengths, chosen_adaptive, rows, target),
                fixed_sweep={str(p): summarize(matrix, lengths, fixed[p-1], rows, target)
                             for p in (10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100)})
        result['targets'][str(target)] = dict(folds=heldout, references=comparison)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evaluation', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--method', default='ti-final')
    parser.add_argument('--layer', type=int, default=20)
    parser.add_argument('--targets', type=float, nargs='+', default=[.7, .8, .9])
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--primary', default='key_mask')
    args = parser.parse_args()
    if not all(0 < target <= 1 for target in args.targets) or args.folds < 2:
        parser.error('Use targets in (0, 1] and at least two folds.')
    report = evaluate(args.evaluation, args.reference, args.method, args.layer, args.targets, args.folds,
                      args.seed, args.primary)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
