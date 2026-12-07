"""Deterministic stratified sampling for DriveLM evaluation and calibration."""
from collections import defaultdict
import numpy as np
from .config import SEED


def _question_stratum(row):
    """Group DriveLM questions by normalized template prefix (first 4 words)."""
    words = str(row.get("question", "")).strip().lower().split()
    return " ".join(words[:4]) if words else "__empty__"


def stratified_subset(rows, sample_count, *, seed=SEED):
    """Select a stratified subset preserving question-template distribution.

    If sample_count is None or >= len(rows), returns all rows in original order.
    """
    rows = list(rows)
    if sample_count is None or sample_count >= len(rows):
        return rows
    if sample_count < 1:
        raise ValueError("sample_count must be >= 1")

    strata = defaultdict(list)
    for idx, row in enumerate(rows):
        strata[_question_stratum(row)].append(idx)

    total = len(rows)
    exact_quotas = {k: (len(v) * sample_count) / total for k, v in strata.items()}
    alloc = {k: int(q) for k, q in exact_quotas.items()}
    remainder = sample_count - sum(alloc.values())
    if remainder > 0:
        by_frac = sorted(
            strata.keys(),
            key=lambda k: (-(exact_quotas[k] - alloc[k]), k),
        )
        for k in by_frac[:remainder]:
            alloc[k] += 1

    rng = np.random.Generator(np.random.PCG64(seed))
    chosen_indices = []
    for k in sorted(strata.keys()):
        pool = sorted(strata[k], key=lambda i: str(rows[i].get("sample_id", i)))
        n = min(alloc[k], len(pool))
        if n > 0:
            picked = rng.choice(len(pool), size=n, replace=False)
            chosen_indices.extend(pool[int(p)] for p in picked)

    chosen_set = set(chosen_indices)
    return [row for idx, row in enumerate(rows) if idx in chosen_set]
