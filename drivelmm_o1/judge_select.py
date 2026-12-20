"""Choose the fixed sets of questions that the judge scores besides the full run: 100 representative questions and a subset of 10.

Pool: every question (MCQ and open) that has a reference final answer: 4593 of 4634; the 41 open questions whose reference steps and
final answer are both empty are left out of these sets (the full set still judges them, as MVPruner does).

Only inputs are used (question, reference answer, reference steps, frame), never a model's output, so the set is not biased towards any run.
Per question type: k-medoids (PAM) on TF-IDF vectors of question + reference, one question per frame; each chosen medoid carries the size of
its cluster as weight (the tinyBenchmarks idea of anchor points weighted by the part of the data they stand for). Allocation over the
types follows the real number of questions (largest remainder). Pure standard library, deterministic.

The subset of 10 takes, per question type, the chosen question whose cluster is largest (ties: file order), so it is a subset of the 100.

  python -m drivelmm_o1.judge_select [--k 100] [--seed 0] [--out FILE]
"""
import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

from .data import DATA_DIR, META_NAME, SHA256, load_samples
from .files import write_json

DEFAULT_PATH = DATA_DIR / 'judge_ids_100.json'
VERSION = 2
_TAG = re.compile(r'<o\d+,(CAM_[A-Z_]+),[0-9.]+,[0-9.]+>')
_WORD = re.compile(r'[a-z0-9]+')


def load_pool():
    """All questions (MCQ and open) that have a reference final answer, with their reference steps. Returns (pool, excluded_ids)."""
    samples = load_samples()
    with open(DATA_DIR / META_NAME, 'r', encoding='utf-8') as handle:
        steps = {item['idx']: item.get('steps', '') for item in json.load(handle)}
    pool, excluded = [], []
    for sample in samples:
        if not sample['final_answer'].strip():
            excluded.append(sample['id'])
            continue
        pool.append(dict(sample, steps=steps[sample['id']]))
    return pool, excluded


def _words(text):
    return _WORD.findall(_TAG.sub(lambda m: ' obj ' + m.group(1).replace('_', '').lower() + ' ', text).lower())


def tfidf(texts):
    """L2-normalised sublinear TF-IDF vectors (dicts), idf over `texts`."""
    counts = [Counter(_words(text)) for text in texts]
    document_frequency = Counter(word for c in counts for word in c)
    n = len(texts)
    vectors = []
    for c in counts:
        vector = {w: (1.0 + math.log(tf)) * (math.log((1 + n) / (1 + document_frequency[w])) + 1.0) for w, tf in c.items()}
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        vectors.append({w: v / norm for w, v in vector.items()})
    return vectors


def _distance_matrix(vectors):
    n = len(vectors)
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        a = vectors[i]
        for j in range(i + 1, n):
            b = vectors[j]
            small, large = (a, b) if len(a) <= len(b) else (b, a)
            d = 1.0 - sum(v * large.get(w, 0.0) for w, v in small.items())
            matrix[i][j] = matrix[j][i] = d if d > 0.0 else 0.0
    return matrix


def pam(distance, k, frames, blocked_frames=frozenset()):
    """k-medoids (BUILD + SWAP) with at most one medoid per frame and none in `blocked_frames`. Ties go to the lowest index."""
    n = len(distance)
    allowed = [i for i in range(n) if frames[i] not in blocked_frames]
    if k > len({frames[i] for i in allowed}):
        raise ValueError('not enough distinct frames for the requested sample size')
    medoids = []
    nearest = [math.inf] * n

    def ok(candidate, current):
        return all(frames[candidate] != frames[m] for m in current)

    for _ in range(k):
        best, best_cost = None, math.inf
        for candidate in allowed:
            if candidate in medoids or not ok(candidate, medoids):
                continue
            row = distance[candidate]
            cost = sum(min(nearest[i], row[i]) for i in range(n))
            if cost < best_cost - 1e-12:
                best, best_cost = candidate, cost
        medoids.append(best)
        nearest = [min(nearest[i], distance[best][i]) for i in range(n)]

    def total(chosen):
        return sum(min(distance[m][i] for m in chosen) for i in range(n))

    cost = total(medoids)
    for _ in range(30):
        improved = False
        for slot in range(k):
            others = medoids[:slot] + medoids[slot + 1:]
            base = [min((distance[m][i] for m in others), default=math.inf) for i in range(n)]
            best, best_cost = medoids[slot], cost
            for candidate in allowed:
                if candidate in others or candidate == medoids[slot] or not ok(candidate, others):
                    continue
                row = distance[candidate]
                new_cost = sum(min(base[i], row[i]) for i in range(n))
                if new_cost < best_cost - 1e-9:
                    best, best_cost = candidate, new_cost
            if best != medoids[slot]:
                medoids[slot], cost, improved = best, best_cost, True
        if not improved:
            break
    return medoids, cost


def allocate(counts, k):
    """Largest-remainder split of k over the types, proportional to `counts` ({qtype: n}); every type gets at least one."""
    total = sum(counts.values())
    quota = {t: k * n / total for t, n in counts.items()}
    result = {t: max(1, int(q)) for t, q in quota.items()}
    order = sorted(counts, key=lambda t: (-(quota[t] - int(quota[t])), t))
    missing = k - sum(result.values())
    for qtype in order * (missing // len(order) + 1) if missing > 0 else []:
        if missing <= 0:
            break
        result[qtype] += 1
        missing -= 1
    while sum(result.values()) > k:
        biggest = max(result, key=lambda t: (result[t], t))
        result[biggest] -= 1
    return result


def _selection_sha(items):
    canonical = json.dumps([[i['id'], i['weight']] for i in items], separators=(',', ':'))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def subset_per_type(items):
    """One chosen question per type: the one with the largest weight (cluster), ties by position in `items` (file order)."""
    best = {}
    for position, item in enumerate(items):
        current = best.get(item['qtype'])
        if current is None or item['weight'] > current[1]['weight']:
            best[item['qtype']] = (position, item)
    return [item for _, item in sorted(best.values(), key=lambda pair: pair[0])]


def select(k=100, seed=0, pool=None, excluded=None):
    if pool is None:
        pool, excluded = load_pool()
    excluded = list(excluded or [])
    by_type = {}
    for sample in pool:
        by_type.setdefault(sample['qtype'], []).append(sample)
    allocation = allocate({t: len(v) for t, v in by_type.items()}, k)
    rng = random.Random(seed)
    used_frames = set()
    items, coverage = [], {}
    for qtype in sorted(by_type, key=lambda t: (len(by_type[t]), t)):
        group = by_type[qtype]
        vectors = tfidf([f"{s['question']} {s['final_answer']} {s['steps']}" for s in group])
        distance = _distance_matrix(vectors)
        medoids, cost = pam(distance, allocation[qtype], [s['frame'] for s in group], used_frames)
        used_frames.update(group[m]['frame'] for m in medoids)
        weight = Counter(min(medoids, key=lambda m: (distance[m][i], m)) for i in range(len(group)))
        for m in medoids:
            items.append(dict(id=group[m]['id'], qtype=qtype, frame=group[m]['frame'], weight=weight[m]))
        random_costs = []
        for _ in range(200):
            draw = rng.sample(range(len(group)), allocation[qtype])
            random_costs.append(sum(min(distance[m][i] for m in draw) for i in range(len(group))) / len(group))
        coverage[str(qtype)] = dict(pool=len(group), chosen=allocation[qtype], mean_distance=round(cost / len(group), 4),
                                    random_mean_distance=round(sum(random_costs) / len(random_costs), 4),
                                    random_best_distance=round(min(random_costs), 4))
    order = {s['id']: i for i, s in enumerate(pool)}
    items.sort(key=lambda item: order[item['id']])
    cameras = Counter(c for s in pool for c in set(_TAG.findall(s['question'])))
    chosen_ids = {i['id'] for i in items}
    chosen_cameras = Counter(c for s in pool if s['id'] in chosen_ids for c in set(_TAG.findall(s['question'])))
    lengths = sorted(len(s['final_answer'].split()) for s in pool)
    edges = [lengths[len(lengths) * q // 4] for q in (1, 2, 3)]

    def bucket(s):
        n = len(s['final_answer'].split())
        return sum(n >= e for e in edges)
    pool_length = Counter(bucket(s) for s in pool)
    chosen_length = Counter(bucket(s) for s in pool if s['id'] in chosen_ids)
    return {
        'version': VERSION, 'k': k, 'seed': seed,
        'method': 'per type: PAM k-medoids on TF-IDF(question with object coordinates removed + reference answer + reference steps), '
                  'at most one question per frame, weight = cluster size; allocation proportional to the number of questions',
        'annotation_sha256': SHA256, 'pool': len(pool), 'excluded_empty_reference': excluded,
        'allocation': {str(t): n for t, n in sorted(allocation.items())},
        'selection_sha256': _selection_sha(items),
        'coverage': {'per_type_mean_distance_to_nearest_chosen': coverage,
                     'camera_share_pool': {c: round(n / len(pool), 3) for c, n in sorted(cameras.items())},
                     'camera_share_chosen': {c: round(n / len(items), 3) for c, n in sorted(chosen_cameras.items())},
                     'reference_length_quartile_edges_words': edges,
                     'length_quartile_share_pool': [round(pool_length[b] / len(pool), 3) for b in range(4)],
                     'length_quartile_share_chosen': [round(chosen_length[b] / len(items), 3) for b in range(4)]},
        'items': items,
        'subset_10': [i['id'] for i in subset_per_type(items)],
    }


def load_selection(path=DEFAULT_PATH):
    """The stored selection, checked against its own hash and the annotation hashes."""
    with open(path, 'r', encoding='utf-8') as handle:
        selection = json.load(handle)
    if selection.get('annotation_sha256') != SHA256:
        raise ValueError(f'{path}: built for different annotation files')
    if _selection_sha(selection['items']) != selection['selection_sha256']:
        raise ValueError(f'{path}: items do not match their stored hash')
    if selection.get('version') != VERSION:
        raise ValueError(f'{path}: selection version {selection.get("version")} != {VERSION}: regenerate with python -m drivelmm_o1.judge_select')
    if selection['subset_10'] != [i['id'] for i in subset_per_type(selection['items'])]:
        raise ValueError(f'{path}: subset_10 does not follow from the items')
    return selection


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--k', type=int, default=100)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default=str(DEFAULT_PATH))
    args = parser.parse_args(argv)
    selection = select(args.k, args.seed)
    write_json(Path(args.out), selection)
    print(f"selected {len(selection['items'])} of {selection['pool']} questions "
          f"({len(selection['excluded_empty_reference'])} without reference excluded) -> {args.out}")
    print('allocation', selection['allocation'], '| selection sha256', selection['selection_sha256'][:16])
    for qtype, row in selection['coverage']['per_type_mean_distance_to_nearest_chosen'].items():
        print(f"  type {qtype}: n={row['pool']} chosen={row['chosen']} distance {row['mean_distance']} (random {row['random_mean_distance']})")
    print('subset of 10:', selection['subset_10'])


if __name__ == '__main__':
    main()
