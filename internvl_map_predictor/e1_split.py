"""Exact E1 nested QA-level split (matching drivelme0-text-only-v-e1-theo-l-ng-d-li-u-train.ipynb)."""

from __future__ import annotations

import base64
import hashlib
import re
import zlib

import numpy as np

E1_RATES = (30, 50, 80, 100)
E1_TRAIN_50_SHA256 = '81d9e5183404c280e74ce6030a59ad348bfd5b651d92225a6cfed54b2f0bad82'

# Exact 80/10/10 frame-disjoint split from internvl_router_crb.reference.SPLIT:
# 0 = train (27,313), 1 = val (3,412), 2 = internal test (3,413); total = 34,138.
E1_SPLIT = np.frombuffer(
    zlib.decompress(base64.b64decode(b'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')),
    dtype=np.uint8,
).copy()


def _apportion(sizes: np.ndarray, total: int, lower: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Largest remainders with previous counts as lower bounds; seed resolves ties."""
    ideal = sizes * total / sizes.sum()
    counts = np.maximum(np.floor(ideal).astype(int), lower)
    left = int(total - counts.sum())
    order = rng.permutation(len(sizes))
    available = order[counts[order] < sizes[order]]
    if not 0 <= left <= len(available):
        raise ValueError('Inconsistent nested quotas')
    priority = np.argsort(-(ideal - counts)[available], kind='stable')
    counts[available[priority[:left]]] += 1
    if counts.sum() != total or (counts > sizes).any() or (counts < lower).any():
        raise ValueError('Quota or nesting error')
    return counts


def make_e1_nested_split(
    records: list[dict],
    *,
    rate: int = 50,
    seed: int = 42,
    base_split: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Build exact E1 nested QA-level split.

    Unused train rows are masked as -1; selected train rows = 0; val = 1; internal test = 2.
    Row indices are preserved 1-to-1 so precomputed 24-layer attention / p_star.npy stay aligned.
    """
    rate = int(rate)
    if rate not in E1_RATES:
        raise ValueError(f'rate must be one of {E1_RATES}, got {rate}')
    ref = E1_SPLIT if base_split is None else np.asarray(base_split)
    if len(records) != len(ref):
        raise ValueError(f'QA count {len(records)} differs from E1_SPLIT length {len(ref)}')

    train = np.flatnonzero(ref == 0)
    tasks = np.array([records[i]['qtype'] for i in train])
    terms = np.array([re.sub(r'<[^>]+>', '<object>', records[i]['question']).strip().lower() for i in train])
    rng = np.random.default_rng(int(seed))
    labels, groups, sizes = np.unique(tasks, return_inverse=True, return_counts=True)

    strata = []
    for task in range(len(labels)):
        ix = np.flatnonzero(groups == task)
        names, tids, freq = np.unique(terms[ix], return_inverse=True, return_counts=True)
        order = rng.permutation(len(ix))
        local = order[np.argsort(tids[order], kind='stable')]
        members = np.split(train[ix[local]], np.cumsum(freq)[:-1])
        strata.append((names, freq, members))

    previous = np.zeros_like(sizes)
    minimum = [np.zeros_like(freq) for _, freq, _ in strata]
    cohorts: dict[int, np.ndarray] = {}
    chosen_summary = None
    for pct in E1_RATES:
        total = (len(train) * pct + 50) // 100
        allocated = _apportion(sizes, total, previous, rng)
        chosen: list[int] = []
        errors: list[float] = []
        covered = 0
        for j, (names, freq, members) in enumerate(strata):
            quota = _apportion(freq, allocated[j], minimum[j], rng)
            minimum[j] = quota
            covered += int((quota > 0).sum())
            for n, ids, k in zip(freq, members, quota):
                chosen.extend(ids[:k].tolist())
                errors.append(k / total - n / len(train))
        rows = np.sort(np.asarray(chosen, dtype=np.int64))
        if (
            len(rows) != total
            or len(np.unique(rows)) != total
            or np.any(ref[rows] != 0)
            or (cohorts and not np.isin(cohorts[max(cohorts)], rows).all())
        ):
            raise ValueError('Subset size, nesting, or train membership mismatch')
        cohorts[pct] = rows
        previous = allocated
        if pct == rate:
            chosen_summary = dict(
                questions=int(total),
                templates=int(covered),
                frames=len({records[i]['frame_key'] for i in rows}),
                max_task_pp=round(float(100.0 * max(abs(allocated / total - sizes / len(train)))), 6),
                joint_tv_pct=round(float(50.0 * np.abs(errors).sum()), 6),
                max_joint_pp=round(float(100.0 * max(map(abs, errors))), 6),
            )

    selected = cohorts[rate]
    actual = np.asarray(ref, dtype=np.int8).copy()
    actual[actual == 0] = -1
    actual[selected] = 0

    train_frames = {records[i]['frame_key'] for i in np.flatnonzero(actual == 0)}
    val_frames = {records[i]['frame_key'] for i in np.flatnonzero(actual == 1)}
    if not train_frames.isdisjoint(val_frames):
        raise RuntimeError('Frame leakage detected between train and val in E1 split')

    report = dict(
        mode='e1_nested',
        rate=rate,
        seed=int(seed),
        total_rows=len(records),
        train_rows=int((actual == 0).sum()),
        masked_train_rows=int((actual == -1).sum()),
        val_rows=int((actual == 1).sum()),
        internal_test_rows=int((actual == 2).sum()),
        train_frames=len(train_frames),
        val_frames=len(val_frames),
        frame_overlap=0,
        selected_train_sha256=hashlib.sha256(selected.tobytes()).hexdigest(),
        **(chosen_summary or {}),
    )
    return actual, report
