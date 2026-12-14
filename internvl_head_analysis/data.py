"""Deterministic split selection and verified query-position enrichment."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .config import CAMERA_KEYS, DEFAULT_SEED, IMG_END_TOKEN_ID


def enrich_query_positions(rows: Sequence[dict], tokenizer) -> List[dict]:
    """Attach verified img_end (</img>), prior_pos ('\\n'), last_pos, and posterior_positions (img_end:)."""
    if tokenizer.convert_tokens_to_ids('</img>') != IMG_END_TOKEN_ID:
        raise ValueError('Unexpected </img> token ID')
    enriched: List[dict] = []
    for row in rows:
        ids = row['input_ids']
        img_positions = row['image_positions']
        if not img_positions:
            raise ValueError(f"Row {row.get('eval_id')}: empty image_positions")
        img_end = int(img_positions[-1]) + 1
        if img_end >= len(ids) or int(ids[img_end]) != IMG_END_TOKEN_ID:
            raise ValueError(f"Row {row.get('eval_id')}: expected </img> at {img_end}")
        prior_pos = img_end + 1
        if prior_pos >= len(ids) or tokenizer.decode([int(ids[prior_pos])]) != '\n':
            actual = tokenizer.decode([int(ids[prior_pos])]) if prior_pos < len(ids) else None
            raise ValueError(
                f"Row {row.get('eval_id')}: expected pure newline at img_end + 1 ({prior_pos}), got {actual!r}"
            )
        last_pos = len(ids) - 1
        posterior_positions = list(range(img_end, len(ids)))
        enriched.append(
            dict(
                row,
                img_end=img_end,
                prior_pos=prior_pos,
                last_pos=last_pos,
                posterior_positions=posterior_positions,
            )
        )
    return enriched


def _round_robin_by_camera(rows: Sequence[dict], count: int) -> List[int]:
    """Deterministically pick `count` eval_ids balanced across the 6 canonical cameras."""
    by_cam: Dict[str, List[int]] = {cam: [] for cam in CAMERA_KEYS}
    fallback: List[int] = []
    for row in sorted(rows, key=lambda r: int(r['eval_id'])):
        targets = row.get('targets') or []
        cam = targets[0].get('camera') if targets else None
        eid = int(row['eval_id'])
        if cam in by_cam:
            by_cam[cam].append(eid)
        else:
            fallback.append(eid)

    picked: List[int] = []
    cursors = {cam: 0 for cam in CAMERA_KEYS}
    while len(picked) < count:
        progressed = False
        for cam in CAMERA_KEYS:
            idx = cursors[cam]
            if idx < len(by_cam[cam]):
                picked.append(by_cam[cam][idx])
                cursors[cam] += 1
                progressed = True
                if len(picked) >= count:
                    break
        if not progressed:
            break
    if len(picked) < count and fallback:
        picked.extend(fallback[: count - len(picked)])
    return picked


def _validate_subset_alignment(subset_rows: Sequence[dict], sample_id_by_eval: Dict[int, str], name: str) -> List[dict]:
    valid: List[dict] = []
    for row in subset_rows:
        eid = int(row['eval_id'])
        if eid not in sample_id_by_eval:
            raise ValueError(f'{name}: eval_id {eid} missing from prepared test rows')
        if str(row.get('sample_id', '')) != sample_id_by_eval[eid]:
            raise ValueError(
                f"{name}: sample_id mismatch at eval_id={eid} ({row.get('sample_id')!r} != {sample_id_by_eval[eid]!r})"
            )
        valid.append(row)
    return valid


def select_analysis_splits(
    all_rows: Sequence[dict],
    with_coords_rows: Sequence[dict],
    without_coords_rows: Sequence[dict],
    *,
    n_with_coords: int = 300,
    n_without_coords: int = 210,
    n_random_test: int = 300,
    n_spatial_entropy: int = 20,
    seed: int = DEFAULT_SEED,
) -> Dict[str, List[int]]:
    """Select deterministic eval_id lists for with_coords, without_coords, random_test, and spatial_entropy."""
    sample_id_by_eval = {int(r['eval_id']): str(r['sample_id']) for r in all_rows}

    wc_filtered = _validate_subset_alignment(with_coords_rows, sample_id_by_eval, 'with_coords')
    wo_filtered = _validate_subset_alignment(without_coords_rows, sample_id_by_eval, 'without_coords')

    wc_target_n = min(int(n_with_coords), len(wc_filtered))
    wo_target_n = min(int(n_without_coords), len(wo_filtered))
    sp_target_n = min(int(n_spatial_entropy), wc_target_n)

    with_coords_ids = _round_robin_by_camera(wc_filtered, wc_target_n)
    wc_by_id = {int(r['eval_id']): r for r in wc_filtered}
    spatial_entropy_ids = _round_robin_by_camera([wc_by_id[eid] for eid in with_coords_ids], sp_target_n)

    wo_sorted = sorted(int(r['eval_id']) for r in wo_filtered)
    without_coords_ids = wo_sorted[:wo_target_n]

    excluded = {int(r['eval_id']) for r in wc_filtered} | {int(r['eval_id']) for r in wo_filtered}
    pool = sorted(set(sample_id_by_eval) - excluded)
    rnd_n = min(int(n_random_test), len(pool))
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    chosen_idx = rng.choice(len(pool), size=rnd_n, replace=False) if rnd_n > 0 else np.array([], dtype=int)
    random_test_ids = sorted(pool[int(i)] for i in chosen_idx)

    return {
        'with_coords': with_coords_ids,
        'without_coords': without_coords_ids,
        'random_test': random_test_ids,
        'spatial_entropy': spatial_entropy_ids,
    }
