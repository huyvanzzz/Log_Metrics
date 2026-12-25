"""Data preparation: 34k router train split, frame-disjoint stratified 90/10 split, exact question spans."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from internvl_router.labels import read_table
from internvl_router.split import frame_table, make_chunks
from .config import COORD_RE, REFERENCE_QUESTION, SPLIT_CFG, VISUAL


def load_router_train_records(router_nll_path, cache_index: dict[str, int], *, expected_sha=None, expected_count=None) -> list[dict]:
    """Load router/router_nll.json records and bind each frame_key to its feature_index in all-splits cache."""
    table = read_table(router_nll_path, expected_sha=expected_sha, expected_count=expected_count)
    records = []
    missing = set()
    for r in table['records']:
        fk = r['frame_key']
        if fk not in cache_index:
            missing.add(fk)
            continue
        records.append(dict(
            eval_id=int(r['index']),
            sample_id=f"train_{int(r['index']):06d}",
            question=r['question'],
            answer=r['answer'],
            qtype=r['qtype'],
            frame_key=fk,
            feature_key=fk,
            feature_index=int(cache_index[fk]),
            log=r['log'],
            timestamp=int(r['timestamp']),
        ))
    if missing:
        raise ValueError(f'{len(missing)} router train frames are missing from all-splits projected cache')
    return records


def _stratum_key(record: dict) -> str:
    has_coords = 'with_coords' if COORD_RE.search(record.get('question', '') or '') else 'no_cam_tag'
    return f"{record.get('qtype', 'unknown')}__{has_coords}"


def _optimize_two_way(counts: np.ndarray, val_fraction: float, seed: int, iterations: int) -> np.ndarray:
    """Deterministic greedy + local-swap assignment of chunk groups to 0 (train) / 1 (val)."""
    rng = np.random.default_rng(seed)
    groups = len(counts)
    fractions = np.array([1.0 - val_fraction, val_fraction], dtype=np.float64)
    expected = fractions[:, None] * counts.sum(axis=0)[None, :]
    weight = 1.0 / np.maximum(expected, 1.0)

    def cost(cur: np.ndarray) -> float:
        return float((np.abs(cur - expected) * weight).sum())

    assign = np.full(groups, -1, dtype=np.int8)
    cur = np.zeros_like(expected)
    for g in np.argsort(-counts[:, -1], kind='stable'):
        c0 = cur.copy()
        c0[0] += counts[g]
        c1 = cur.copy()
        c1[1] += counts[g]
        if cost(c1) < cost(c0):
            assign[g] = 1
            cur = c1
        else:
            assign[g] = 0
            cur = c0

    if groups < 2:
        return assign

    current = cost(cur)
    for _ in range(iterations):
        g = int(rng.integers(groups))
        old = int(assign[g])
        new = 1 - old
        trial = cur.copy()
        trial[old] -= counts[g]
        trial[new] += counts[g]
        if rng.random() < 0.5:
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


def make_stratified_frame_split(
    records: list[dict],
    *,
    val_fraction: float = SPLIT_CFG['val_fraction'],
    chunk_frames: int = SPLIT_CFG['chunk_frames'],
    seed: int = SPLIT_CFG['seed'],
    iterations: int | None = None,
) -> tuple[np.ndarray, dict]:
    """Leak-free frame-disjoint 90/10 split stratified across joint (qtype x has_coords) question buckets."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f'val_fraction must be in (0, 1), got {val_fraction}')
    frames = frame_table(records)
    chunks = make_chunks(frames, int(chunk_frames))
    strata = sorted({_stratum_key(r) for r in records})
    s_idx = {k: i for i, k in enumerate(strata)}
    width = len(strata) + 1  # last column = total row count

    per_frame = np.zeros((len(frames), width), dtype=np.float64)
    for fi, f in enumerate(frames):
        for r_i in f['rows']:
            per_frame[fi, s_idx[_stratum_key(records[r_i])]] += 1.0
            per_frame[fi, -1] += 1.0

    counts = np.stack([per_frame[c].sum(axis=0) for c in chunks])
    n_iters = int(iterations) if iterations is not None else max(500, 150 * len(chunks))
    assign = _optimize_two_way(counts, float(val_fraction), int(seed), n_iters)

    frame_split = np.full(len(frames), -1, dtype=np.int8)
    for c, s in zip(chunks, assign):
        for fi in c:
            frame_split[fi] = int(s)

    row_split = np.full(len(records), -1, dtype=np.int8)
    for fi, f in enumerate(frames):
        for r_i in f['rows']:
            row_split[r_i] = frame_split[fi]

    if (row_split < 0).any():
        raise RuntimeError('Unassigned rows in frame split')

    train_frames = {frames[fi]['key'] for fi in range(len(frames)) if frame_split[fi] == 0}
    val_frames = {frames[fi]['key'] for fi in range(len(frames)) if frame_split[fi] == 1}
    if not train_frames.isdisjoint(val_frames):
        raise RuntimeError('Frame leakage detected between train and val')

    train_n = int((row_split == 0).sum())
    val_n = int((row_split == 1).sum())
    per_stratum = {}
    worst_rel_err = 0.0
    for st in strata:
        tr_c = int(sum(1 for r, s in zip(records, row_split) if s == 0 and _stratum_key(r) == st))
        va_c = int(sum(1 for r, s in zip(records, row_split) if s == 1 and _stratum_key(r) == st))
        tot_c = tr_c + va_c
        exp_va = max(1.0, tot_c * val_fraction)
        rel_err = abs(va_c - tot_c * val_fraction) / exp_va
        worst_rel_err = max(worst_rel_err, float(rel_err))
        per_stratum[st] = dict(train=tr_c, val=va_c, val_pct=round(100.0 * va_c / max(1, tot_c), 2))

    report = dict(
        total_rows=len(records),
        train_rows=train_n,
        val_rows=val_n,
        val_row_fraction=round(val_n / max(1, len(records)), 5),
        total_frames=len(frames),
        train_frames=len(train_frames),
        val_frames=len(val_frames),
        frame_overlap=0,
        chunk_frames=int(chunk_frames),
        num_chunks=len(chunks),
        seed=int(seed),
        max_stratum_relative_error=round(worst_rel_err, 5),
        per_stratum=per_stratum,
    )
    return row_split, report


def tokenize_with_question_positions(rows: list[dict], model_dir: str) -> list[dict]:
    """Attach exact input_ids, image_positions (1536), and character-exact question_positions to each row."""
    from tqdm.auto import tqdm
    from transformers import AutoTokenizer
    from internvl_benchmark.inputs import conversation_factory, render_prompt
    from internvl_online_pruning.artifacts import add_question_positions

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, use_fast=False, local_files_only=True)
    for token, expected in (('<IMG_CONTEXT>', 92546), ('<|im_end|>', 92542), ('</s>', 2)):
        if tokenizer.convert_tokens_to_ids(token) != expected:
            raise ValueError('Native tokenizer special IDs changed')
    factory = conversation_factory(model_dir)

    unique_qs = list(dict.fromkeys(r['question'] for r in rows))
    q_rows = []
    for q in tqdm(unique_qs, desc='Tokenize unique questions', unit='q'):
        ids = list(map(int, tokenizer(render_prompt(q, factory), add_special_tokens=True, truncation=False)['input_ids']))
        img_pos = [j for j, v in enumerate(ids) if v == 92546]
        if len(img_pos) != VISUAL or img_pos[-1] == len(ids) - 1:
            raise ValueError('Invalid native image/query positions')
        q_rows.append(dict(question=q, input_ids=ids, image_positions=img_pos))

    q_with_pos = add_question_positions(q_rows, model_dir)
    lookup = {
        r['question']: (r['input_ids'], r['image_positions'], r['question_positions'])
        for r in q_with_pos
    }

    out = []
    for r in rows:
        ids, img_pos, q_pos = lookup[r['question']]
        out.append(dict(r, input_ids=ids, image_positions=img_pos, question_positions=q_pos, prompt_length=len(ids)))
    return out


def build_ref_rows(unique_feature_indices: list[int], model_dir: str, reference_question: str = REFERENCE_QUESTION) -> list[dict]:
    """Build tokenized reference-question rows for every unique training frame."""
    base = [dict(eval_id=slot, feature_index=int(fidx), question=reference_question) for slot, fidx in enumerate(unique_feature_indices)]
    return tokenize_with_question_positions(base, model_dir)


def pack_question_arrays(rows: list[dict], vocab: np.ndarray) -> dict[str, np.ndarray]:
    """Pack ragged question token local IDs, unpadded RoPE question_positions, and image_positions."""
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    local_parts = []
    pos_parts = []
    img_pos_list = []
    for i, r in enumerate(rows):
        q_pos = np.asarray(r['question_positions'], dtype=np.int32)
        tok_ids = np.asarray([r['input_ids'][int(p)] for p in q_pos], dtype=np.int32)
        loc = np.searchsorted(vocab, tok_ids).astype(np.int32)
        if len(tok_ids) and (vocab[loc] != tok_ids).any():
            raise ValueError('Question token missing from vocab subset')
        offsets[i + 1] = offsets[i] + len(tok_ids)
        local_parts.append(loc)
        pos_parts.append(q_pos)
        img_pos_list.append(np.asarray(r['image_positions'], dtype=np.int32))

    local_ids = np.concatenate(local_parts) if local_parts else np.zeros(0, dtype=np.int32)
    q_positions = np.concatenate(pos_parts) if pos_parts else np.zeros(0, dtype=np.int32)
    image_positions = np.stack(img_pos_list, axis=0) if img_pos_list else np.zeros((0, VISUAL), dtype=np.int32)
    return dict(offsets=offsets, local_ids=local_ids, q_positions=q_positions, image_positions=image_positions)


def padded_question_batch(packed: dict[str, np.ndarray], indices) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (local_ids [B, M], q_positions [B, M], mask [B, M] bool) for selected row indices."""
    idx = np.asarray(indices, dtype=np.int64)
    offsets = packed['offsets']
    lengths = offsets[idx + 1] - offsets[idx]
    width = int(lengths.max()) if len(idx) else 0
    ids = np.zeros((len(idx), width), dtype=np.int64)
    pos = np.zeros((len(idx), width), dtype=np.int64)
    mask = np.zeros((len(idx), width), dtype=bool)
    for b, r_i in enumerate(idx.tolist()):
        s, e = int(offsets[r_i]), int(offsets[r_i + 1])
        n = e - s
        ids[b, :n] = packed['local_ids'][s:e]
        pos[b, :n] = packed['q_positions'][s:e]
        mask[b, :n] = True
    return ids, pos, mask
