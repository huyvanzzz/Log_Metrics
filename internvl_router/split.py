"""Leak-free frame-group split: contiguous time chunks per log, stratified by class and question type."""
import numpy as np
from internvl_benchmark.store import identity
from .config import NUM_CLASSES, SPLIT, SPLIT_NAMES


def frame_table(records):
    """One row per unique frame: key, log, timestamp (first occurrence), QA row indices."""
    order, info = [], {}
    for i, r in enumerate(records):
        entry = info.get(r['frame_key'])
        if entry is None:
            entry = info[r['frame_key']] = dict(key=r['frame_key'], log=r['log'], timestamp=r['timestamp'], rows=[])
            order.append(r['frame_key'])
        elif (entry['log'], entry['timestamp']) != (r['log'], r['timestamp']):
            raise ValueError('One frame key maps to two different frames')
        entry['rows'].append(i)
    return [info[k] for k in order]


def make_chunks(frames, chunk_frames):
    """Consecutive frames of one log (time ordered) cut into chunks of `chunk_frames`."""
    if type(chunk_frames) is not int or chunk_frames < 1:
        raise ValueError('chunk_frames must be a positive integer')
    by_log = {}
    for i, f in enumerate(frames):
        by_log.setdefault(f['log'], []).append(i)
    chunks = []
    for log in sorted(by_log):
        ordered = sorted(by_log[log], key=lambda i: (frames[i]['timestamp'], frames[i]['key']))
        for start in range(0, len(ordered), chunk_frames):
            chunks.append(ordered[start:start + chunk_frames])
    return chunks


def _optimize(counts, fractions, seed, iterations):
    rng = np.random.default_rng(seed)
    groups = len(counts)
    expected = np.asarray(fractions)[:, None] * counts.sum(0)[None]
    weight = 1.0 / np.maximum(expected, 1)
    cost = lambda cur: float((np.abs(cur - expected) * weight).sum())
    assign = np.full(groups, -1)
    cur = np.zeros_like(expected)
    for g in np.argsort(-counts.sum(1), kind='stable'):
        best = None
        for s in range(len(fractions)):
            trial = cur.copy()
            trial[s] += counts[g]
            c = cost(trial)
            if best is None or c < best[0]:
                best = (c, s)
        assign[g] = best[1]
        cur[best[1]] += counts[g]
    current = cost(cur)
    for _ in range(iterations):
        g = int(rng.integers(groups))
        old, new = int(assign[g]), int(rng.integers(len(fractions)))
        if new == old:
            continue
        trial = cur.copy()
        trial[old] -= counts[g]
        trial[new] += counts[g]
        if rng.random() < .5:
            h = int(rng.integers(groups))
            if assign[h] == new:
                trial[new] -= counts[h]
                trial[old] += counts[h]
                c = cost(trial)
                if c < current:
                    assign[g], assign[h], cur, current = new, old, trial, c
                continue
        c = cost(trial)
        if c < current:
            assign[g], cur, current = new, trial, c
    return assign


def make_split(records, classes, *, fractions=SPLIT['fractions'], chunk_frames=SPLIT['chunk_frames'],
               embargo=SPLIT['embargo'], seed=SPLIT['seed'], iterations=None):
    """Deterministic split. Returns split id per record (0 train, 1 val, 2 test, -1 embargoed)."""
    if abs(sum(fractions) - 1) > 1e-9 or len(fractions) != 3 or type(embargo) is not int or embargo < 0:
        raise ValueError('Invalid split fractions/embargo')
    classes = np.asarray(classes)
    if len(classes) != len(records):
        raise ValueError('One class per record is required')
    frames = frame_table(records)
    chunks = make_chunks(frames, chunk_frames)
    qtypes = sorted({r['qtype'] for r in records})
    width = NUM_CLASSES + len(qtypes)
    per_frame = np.zeros((len(frames), width))
    for fi, f in enumerate(frames):
        for row in f['rows']:
            per_frame[fi, classes[row]] += 1
            per_frame[fi, NUM_CLASSES + qtypes.index(records[row]['qtype'])] += 1
    counts = np.stack([per_frame[c].sum(0) for c in chunks])
    iterations = iterations if iterations is not None else 150 * len(chunks)
    assign = _optimize(counts, fractions, seed, iterations)
    frame_split = np.full(len(frames), -1)
    for c, s in zip(chunks, assign):
        members = list(c)
        # Embargo trims the edges of held-out chunks so the nearest train frame is never adjacent in time.
        kept = members if s == 0 or embargo == 0 else members[embargo:len(members) - embargo]
        for fi in kept:
            frame_split[fi] = s
    row_split = np.full(len(records), -1)
    for fi, f in enumerate(frames):
        for row in f['rows']:
            row_split[row] = frame_split[fi]
    return dict(row_split=row_split, frames=frames, frame_split=frame_split, chunks=chunks, chunk_split=assign,
                qtypes=qtypes, policy=dict(fractions=list(fractions), chunk_frames=chunk_frames, embargo=embargo,
                                           seed=seed, iterations=iterations))


def split_report(records, classes, split):
    """Per-split sizes, class histogram and the maximum relative stratification error."""
    classes = np.asarray(classes)
    row_split = split['row_split']
    qtypes = split['qtypes']
    fractions = split['policy']['fractions']
    total_classes = np.bincount(classes[row_split >= 0], minlength=NUM_CLASSES).astype(float)
    result = dict(names=list(SPLIT_NAMES), rows=[], class_counts=[], qtype_counts=[], frames=[])
    worst = 0.0
    for s in range(3):
        mask = row_split == s
        counts = np.bincount(classes[mask], minlength=NUM_CLASSES)
        result['rows'].append(int(mask.sum()))
        result['class_counts'].append(counts.tolist())
        result['qtype_counts'].append({q: int(sum(records[i]['qtype'] == q for i in np.flatnonzero(mask))) for q in qtypes})
        result['frames'].append(int((split['frame_split'] == s).sum()))
        worst = max(worst, float((np.abs(counts - fractions[s] * total_classes) / np.maximum(fractions[s] * total_classes, 1)).max()))
    result['embargoed_rows'] = int((row_split < 0).sum())
    result['max_class_relative_error'] = worst
    return result


def nearest_gap_seconds(queries, references):
    """Median-ready distances (seconds) from each (log, timestamp) query to the closest reference frame of its log."""
    by_log = {}
    for log, stamp in references:
        by_log.setdefault(log, []).append(stamp)
    by_log = {k: np.sort(np.asarray(v, dtype=np.int64)) for k, v in by_log.items()}
    gaps = []
    for log, stamp in queries:
        values = by_log.get(log)
        if values is None:
            continue
        pos = np.searchsorted(values, stamp)
        near = [abs(int(values[j]) - int(stamp)) for j in (pos - 1, pos) if 0 <= j < len(values)]
        gaps.append(min(near) / 1e6)
    return np.asarray(gaps)


def gap_summary(gaps):
    if not len(gaps):
        return dict(count=0)
    p = np.percentile(gaps, [10, 50, 90])
    return dict(count=int(len(gaps)), p10=float(p[0]), median=float(p[1]), p90=float(p[2]), within_3s=float((gaps <= 3).mean()))


def split_identity(split, records):
    return identity(dict(policy=split['policy'], frames=[f['key'] for f in split['frames']],
                         frame_split=split['frame_split'].tolist(), rows=len(records)))
