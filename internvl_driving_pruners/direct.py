"""Direct (oracle) pruning from full-model attention: Sum24 vs QCTS top-K vs QCTS + Eq. 4.

No predictor is involved. Per test row a score over the 1536 visual tokens is computed offline:
  sum24-last : sum over the 24 layers of the last-prompt-token attention (existing prompt-attention export),
               exactly the Sum24 reduction (`internvl_sum24.data.sum_layers`).
  sum24-mean : the same sum, with MAP Eq. 1 attention (head- then question-token-averaged, then renormalised
               to sum 1 over the visual tokens) per layer.
  sum24-meanraw : the same sum of head- then question-token-averaged attention, NOT renormalised per layer
               (like sum24-last, with the question-token mean in place of the last prompt token).
  qcts-mean  : MAP Eq. 1 attention at layer l* = argmax_l JS(p^l || p^l_ref) (MAP Eq. 2), reference also Eq. 1.
  qcts-last  : the same selection on the last-prompt-token attention (the export Sum24 uses); the reference
               is the last-prompt-token attention of the reference prompt, from the same collector.
Tokens are then chosen over all cameras together and pruned before LLM layer 0:
  top-K        : the K highest scores (stable order, identical to the Sum24 selection),
  K0 (Eq. 4)   : the top K0, then greedy argmax p_i * ||v_i - B B^T v_i|| on the projected embeddings.
"""
import os
from pathlib import Path
import tempfile

import numpy as np

from internvl_benchmark.store import atomic_json, digest, read_json, read_jsonl

from .common import TOKENS_PER_VIEW
from .config import VIEWS

VISUAL = VIEWS * TOKENS_PER_VIEW


def configs(total_tokens, k0, sum24_queries=('last',), qcts_queries=('mean',)):
    """Per budget: Sum24 (each query), and per QCTS query a top-K and an Eq. 4 config (absolute K0 per budget)."""
    if not isinstance(k0, dict) or set(k0) != set(total_tokens):
        raise ValueError('K0 must be a dict with one absolute K0 per budget, e.g. {153: 76, 76: 38}')
    for queries, label in ((sum24_queries, 'SUM24_QUERIES'), (qcts_queries, 'QCTS_QUERIES')):
        allowed = ('last', 'mean', 'meanraw') if label == 'SUM24_QUERIES' else ('last', 'mean')
        if set(queries) - set(allowed) or len(set(queries)) != len(queries):
            raise ValueError(f"{label} must be a subset of {allowed}")
    if not sum24_queries and not qcts_queries:
        raise ValueError('Nothing to run: SUM24_QUERIES and QCTS_QUERIES are both empty')
    result = []
    for total in total_tokens:
        result += [dict(method='direct', score='sum24', query=q, total_tokens=total) for q in sum24_queries]
        for q in qcts_queries:
            result.append(dict(method='direct', score='qcts', query=q, total_tokens=total, k0=None))
            result.append(dict(method='direct', score='qcts', query=q, total_tokens=total, k0=k0[total]))
    return result


def sources_needed(configs):
    return sorted({c['source'] for c in configs if c['method'] == 'direct'})


def needs_export(sources):
    return any(s.endswith('-last') for s in sources)


def needs_teacher(sources):
    """Question-token attention of every test row is needed for these sources."""
    return bool({'qcts-mean', 'sum24-mean', 'sum24-meanraw'} & set(sources))


def needs_reference(sources):
    # The teacher phase also computes the QCTS teacher, which needs the reference attention.
    return bool({'qcts-mean', 'qcts-last', 'sum24-mean', 'sum24-meanraw'} & set(sources))


# ------------------------------------------------------------------ scores

def _save_npy(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix='.npy')
    os.close(fd)
    try:
        np.save(name, np.ascontiguousarray(array, dtype=np.float32))
        if path.exists():
            if digest(path) != digest(name):
                raise ValueError(f'{path} would change; scores are fixed once written (use a new OUTPUT)')
        else:
            os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
    return digest(path)


def export_layers(export_path, rows):
    """Generator of (start, [b, 24, 1536] raw last-prompt-token attention) blocks for `rows` (test order)."""
    from internvl_topk_benchmark.data import align_rows, open_export
    reader = open_export(export_path)
    align_rows(rows, [reader.samples[r['eval_id']] for r in rows])
    ids = [r['eval_id'] for r in rows]
    for start in range(0, len(ids), 256):
        yield start, np.asarray(reader.array[ids[start:start + 256]], dtype=np.float32)


def reference_last(root):
    """{feature_key: [24, 1536] last-prompt-token attention of the reference prompt}."""
    from .teacher import _chunk_path, _chunks
    refs = read_jsonl(Path(root) / 'ref.jsonl')
    out = {}
    for i, _, _ in _chunks(refs):
        data = np.load(_chunk_path(root, 'ref', i))
        out.update({str(k): v for k, v in zip(data['feature_keys'], data['layers_last'])})
    return out


def export_scores(root, export_path, rows, sources):
    """Scores from the export: sum24-last (exact Sum24 reduction) and/or qcts-last (+ its l*)."""
    import torch
    from internvl_sum24.data import sum_layers
    from .map_method import qcts
    out = {s: np.empty((len(rows), VISUAL), dtype=np.float32) for s in sources}
    layers_last = np.empty(len(rows), dtype=np.int16)
    refs = reference_last(root) if 'qcts-last' in sources else None
    for start, block in export_layers(export_path, rows):
        if 'sum24-last' in sources:
            out['sum24-last'][start:start + len(block)] = sum_layers(block)
        if refs is not None:
            for j, layers in enumerate(block):
                ref = refs[rows[start + j]['feature_key']]
                score, best, _ = qcts(torch.from_numpy(layers), torch.from_numpy(ref))
                out['qcts-last'][start + j] = score.numpy()
                layers_last[start + j] = best
    return out, layers_last


def teacher_scores(root, rows):
    """(qcts p^{l*}, sum over layers of p^l, l*, sum over layers of the non-renormalised attention or None)
    from the test teacher chunks, in `rows` order."""
    from .teacher import _chunk_path, _chunks
    qcts, total, layer, raw = [], [], [], []
    for i, start, end in _chunks(rows):
        data = np.load(_chunk_path(root, 'test', i))
        if list(data['eval_ids']) != [r['eval_id'] for r in rows[start:end]]:
            raise ValueError('Teacher chunk does not match the test rows')
        qcts.append(data['teacher'])
        total.append(data['layer_sum'])
        layer.append(data['layer'])
        raw.append(data['layer_sum_raw'] if 'layer_sum_raw' in data.files else None)
    raw = None if any(r is None for r in raw) else np.concatenate(raw)
    return np.concatenate(qcts), np.concatenate(total), np.concatenate(layer), raw


def build_scores(root):
    """Write scores/<source>.npy for every source the configs need; returns the manifest."""
    root = Path(root)
    spec = read_json(root / 'direct.json')
    rows = read_jsonl(root / 'inputs.jsonl')
    manifest = dict(rows=len(rows), files={}, layer_histograms={})
    from_export = [s for s in spec['sources'] if s.endswith('-last')]
    if from_export:
        scores, best = export_scores(root, spec['attention_input'], rows, from_export)
        for s, array in scores.items():
            manifest['files'][s] = _save_npy(root / 'scores' / f'{s}.npy', array)
        if 'qcts-last' in from_export:
            manifest['layer_histograms']['qcts-last'] = np.bincount(best, minlength=24).tolist()
    if needs_teacher(spec['sources']):
        qcts, total, layer, raw = teacher_scores(root, rows)
        if 'qcts-mean' in spec['sources']:
            manifest['files']['qcts-mean'] = _save_npy(root / 'scores' / 'qcts-mean.npy', qcts)
            manifest['layer_histograms']['qcts-mean'] = np.bincount(layer, minlength=24).tolist()
        if 'sum24-mean' in spec['sources']:
            manifest['files']['sum24-mean'] = _save_npy(root / 'scores' / 'sum24-mean.npy', total)
        if 'sum24-meanraw' in spec['sources']:
            if raw is None:
                raise ValueError('Teacher chunks predate sum24-meanraw (no layer_sum_raw); use a new OUTPUT')
            manifest['files']['sum24-meanraw'] = _save_npy(root / 'scores' / 'sum24-meanraw.npy', raw)
    atomic_json(root / 'scores' / 'manifest.json', manifest)
    return manifest


def scores_complete(root):
    root = Path(root)
    spec = read_json(root / 'direct.json')
    path = root / 'scores' / 'manifest.json'
    if not path.exists():
        return False
    files = read_json(path)['files']
    return set(files) == set(spec['sources']) and all(
        digest(root / 'scores' / f'{s}.npy') == files[s] for s in spec['sources'])


def load_scores(root, source):
    root = Path(root)
    files = read_json(root / 'scores' / 'manifest.json')['files']
    path = root / 'scores' / f'{source}.npy'
    if source not in files or digest(path) != files[source]:
        raise ValueError(f'Scores {source} missing or changed; run the scores cell again')
    return np.load(path, mmap_mode='r')


# ------------------------------------------------------------------ selection / plan

def top_k(scores, k):
    """Indices of the k largest scores; stable on ties (same set as numpy argsort(-x, kind='stable'))."""
    import torch
    return torch.sort(-scores, stable=True).indices[:k]


def make_plan(scores, rows, total_tokens, k0=None):
    """Prune before layer 0 with the precomputed per-row scores (looked up by eval_id)."""
    import torch
    from .map_method import select
    index = {r['eval_id']: i for i, r in enumerate(rows)}

    def selector(ctx):
        if ctx.layer != 0 or ctx.rows is None:
            raise ValueError('direct pruning runs before layer 0 and needs the batch rows')
        keep = []
        for row in range(ctx.batch):
            phys, ids = ctx.visual(row)
            if ids.numel() != VISUAL:
                raise ValueError(f'expected {VISUAL} visual tokens, got {ids.numel()}')
            p = torch.from_numpy(np.asarray(scores[index[ctx.rows[row]['eval_id']]], dtype=np.float32))
            p = p.to(ids.device)[ids]
            if k0 is None:
                local = top_k(p, total_tokens)
            else:
                local = select(p, ctx.hidden[row, phys], total_tokens, k0)  # layer-0 input = projected embeddings
            keep.append(ids[local])
        return keep

    return {0: selector}


# ------------------------------------------------------------------ smoke checks

def check(root, names):
    """Exact budget per row; top-K configs equal the stable top-K of their scores; Eq. 4 keeps the top-K0
    and differs from top-K. Returns one summary row per config."""
    root = Path(root)
    report, kept_by = [], {}
    for name in names:
        config = read_json(root / 'configs' / name / 'config.json')
        if config['method'] != 'direct':
            continue
        scores = load_scores(root, config['source'])
        rows = read_jsonl(root / 'inputs.jsonl')
        index = {r['eval_id']: i for i, r in enumerate(rows)}
        preds = read_jsonl(root / 'configs' / name / 'predictions.jsonl')
        k, k0 = config['total_tokens'], config['k0']
        kept = []
        for p in preds:
            ids = np.asarray(p['kept_ids']['0'], dtype=np.int64)
            if len(ids) != k or len(set(ids.tolist())) != k:
                raise AssertionError(f"{name}: eval_id {p['eval_id']} kept {len(ids)} tokens, expected {k}")
            order = np.argsort(-np.asarray(scores[index[p['eval_id']]]), kind='stable')
            want = set(order[:k if k0 is None else k0].tolist())
            have = set(ids.tolist())
            if (k0 is None and have != want) or (k0 is not None and not want <= have):
                raise AssertionError(f"{name}: eval_id {p['eval_id']} selection does not match its scores")
            kept.append(frozenset(have))
        kept_by[name] = (config, kept)
        report.append(dict(config=name, rows=len(preds), kept=k, k0=k0, selection_matches_scores=True))
    for name, (config, kept) in kept_by.items():
        if config['score'] != 'qcts' or config['k0'] is None:
            continue
        base = next((n for n, (c, _) in kept_by.items() if c['source'] == config['source'] and c['k0'] is None
                     and c['total_tokens'] == config['total_tokens']), None)
        if base is None:
            continue
        pairs = list(zip(kept_by[base][1], kept))
        changed = sum(a != b for a, b in pairs)
        if not changed:
            raise AssertionError(f'{name} selected the same tokens as {base} on every row')
        row = next(r for r in report if r['config'] == name)
        row.update(rows_different_from_topk=changed,
                   mean_overlap_with_topk=round(sum(len(a & b) / len(a) for a, b in pairs) / len(pairs), 4))
    return report
