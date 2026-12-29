"""HAWK (arXiv 2604.07812; official code github.com/peppery77/HAWK, commit 3af2071).

User decision: where the paper and the official code differ, follow the code.

Pruning (one question at a time, before decoder layer 0), official src/hawk/pruning.py:
  1. layer-0 input norm, then layer-0 Q of the question tokens and K of the visual tokens, no RoPE  (259-276)
     (the input norm is only in the code; paper Eq. 4 does not mention it)
  2. c_k^i = mean over question tokens of Q_i K_i^T / sqrt(d), no softmax   (Eq. 5-6; 96-98)
  3. L2 normalisation of every head's scores over the visual tokens         (code only; 103-104)
  4. I_k = sum_i w_i c_k^i, global top-K over all visual tokens             (Eq. 7; 126-127, 151)
  5. kept tokens stay in their original order and keep their RoPE positions (152-156)

Head weights w (offline, once): the official code ships only 28 fixed numbers for Qwen2.5-VL-7B and no script, so
this part follows paper Sec. 1 and Eq. 3: hide the visual tokens from one head, rerun the questions, and
  dS_i = S_base - S_i,   S'_i = dS_i - min_i dS_i,   w_i = S'_i / sum_i S'_i      (one dataset: DriveLM val).
Neither the paper nor the code says at which layer head i is masked, so both readings are measured (user choice):
  scope 'layer0'  head i of decoder layer 0 only
  scope 'all'     head i of every decoder layer
S = exact-match ACC on closed-answer val questions (user choice). Heads are numbered from 0.
"""
import contextlib
from pathlib import Path

import numpy as np

from internvl_benchmark.store import atomic_json, identity, read_json, read_jsonl

SCHEMA = 'hawk-head-weights-v1'
SCOPES = ('layer0', 'all')
HEADS = 16
BASE = 'full'


# ------------------------------------------------------------------ pruning

def token_scores(query, key, weights):
    """Official compute_hawk_scores(normalization='l2'). query [h, Tq, d], key [h, Tv, d], weights [h] -> [Tv].

    Computed in FP32: the official model runs in a dtype with FP32 range, ours in FP16, where Q K^T can overflow.
    """
    import torch
    from torch.nn import functional as F
    query, key = query.float(), key.float()
    if query.shape[0] != key.shape[0] or len(weights) != query.shape[0]:
        raise ValueError(f'expected {query.shape[0]} head weights, got {len(weights)}')
    scores = (query @ key.transpose(-2, -1)) / query.shape[-1] ** 0.5
    scores = torch.nan_to_num(scores.mean(dim=1), nan=0.0, posinf=0.0, neginf=0.0)
    scores = F.normalize(scores, p=2, dim=-1)
    w = torch.as_tensor(weights, dtype=torch.float32, device=scores.device)
    return (scores * w[:, None]).sum(0)


def layer0_query_key(model, hidden, question, visual):
    """Layer-0 Q of the question rows and K of the visual rows (input norm applied, no RoPE); hidden [T, D]."""
    import importlib
    layer = model.model.layers[0]
    attn = layer.attention
    g, d, h = attn.num_key_value_groups, attn.head_dim, attn.num_key_value_heads

    def packed(positions):
        x = layer.attention_norm(hidden[positions][None])
        return attn.wqkv(x).view(1, len(positions), h, g + 2, d)
    q = packed(question)[..., :g, :].reshape(1, len(question), h * g, d).transpose(1, 2)
    k = packed(visual)[..., -2, :].transpose(1, 2)
    return q[0], importlib.import_module(type(attn).__module__).repeat_kv(k, g)[0]


def make_plan(weights, total_tokens):
    """Prune before layer 0 to exactly `total_tokens` visual tokens over all cameras together."""
    from .direct import top_k

    def selector(ctx):
        if ctx.layer != 0:
            raise ValueError('HAWK prunes before layer 0')
        keep = []
        for row in range(ctx.batch):
            phys, ids = ctx.visual(row)
            q, k = layer0_query_key(ctx.model, ctx.hidden[row], ctx.question(row), phys)
            keep.append(ids[top_k(token_scores(q, k, weights), total_tokens)])
        return keep
    return {0: selector}


# ------------------------------------------------------------------ head ablation

def ablation_name(scope, head):
    return f'ablate_{scope}_h{head:02d}'


@contextlib.contextmanager
def ablate_head(model, rows, scope, head):
    """Hide every visual token from attention head `head` while `rows` (one unpruned, left-padded batch) are generated.

    The visual KEY columns of that head get the same large negative value as the model's own padding/causal mask, for
    every query row, in the prefill and in every cached decode step. The other heads are untouched.
    """
    import torch
    if scope not in SCOPES:
        raise ValueError(f'scope must be one of {SCOPES}')
    layers = list(model.model.layers) if scope == 'all' else [model.model.layers[0]]
    attn0 = layers[0].attention
    heads = attn0.num_key_value_heads * attn0.num_key_value_groups
    if type(head) is not int or not 0 <= head < heads:
        raise ValueError(f'head must be an integer 0..{heads - 1}')
    width = max(len(r['input_ids']) for r in rows)
    visual = torch.zeros((len(rows), width), dtype=torch.bool)
    for i, r in enumerate(rows):
        visual[i, torch.as_tensor(r['image_positions'], dtype=torch.long) + width - len(r['input_ids'])] = True
    cache = {}  # one mask per (queries, keys) shape: nothing is pruned, so every layer of a step shares it

    def masked(mask):
        b, _, t, total = mask.shape
        if b != len(rows) or total < width:
            raise ValueError('ablate_head needs the unpruned batch it was opened for')
        if (t, total) not in cache:
            cache.clear()
            # Row stride padded to 8, as adapter.aligned_attention_bias, so that _sdpa does not copy it again.
            out = torch.empty((b, heads, t, (total + 7) // 8 * 8), dtype=mask.dtype, device=mask.device)[..., :total]
            out.copy_(mask)
            columns = visual.to(mask.device)[:, None, :].expand(b, t, width)
            out[:, head, :, :width].masked_fill_(columns, torch.finfo(mask.dtype).min)
            cache[(t, total)] = out
        return cache[(t, total)]

    def wrap(forward):
        def run(hidden_states, attention_mask=None, **kwargs):
            if attention_mask is None:
                raise ValueError('ablate_head needs an explicit attention mask')
            return forward(hidden_states, attention_mask=masked(attention_mask), **kwargs)
        return run
    originals = [layer.attention.forward for layer in layers]
    try:
        for layer, forward in zip(layers, originals):
            layer.attention.forward = wrap(forward)
        yield
    finally:
        for layer, forward in zip(layers, originals):
            layer.attention.forward = forward
        cache.clear()


# ------------------------------------------------------------------ Eq. 3

def head_weights(base, ablated):
    """Eq. 3 with one dataset. base: S_base, ablated: S_i per head. None if every head has the same effect (0/0)."""
    drop = float(base) - np.asarray(ablated, dtype=np.float64)
    shifted = drop - drop.min()
    total = shifted.sum()
    return None if total <= 1e-12 else shifted / total


def split_half(base, ablated, repeats=200, seed=2026):
    """Mean Pearson correlation of the head drops measured on two random halves of the questions (None if undefined).

    Our own check, not in the paper: near 1 = the ranking of heads is reproducible, near 0 = mostly noise.
    base [n], ablated [heads, n]: per-question correctness.
    """
    base, ablated = np.asarray(base, dtype=np.float64), np.asarray(ablated, dtype=np.float64)
    rng, values = np.random.default_rng(seed), []
    for _ in range(repeats):
        order = rng.permutation(base.size)
        halves = np.array_split(order, 2)
        drops = [base[h].mean() - ablated[:, h].mean(1) for h in halves]
        if min(d.std() for d in drops) > 1e-12:
            values.append(np.corrcoef(*drops)[0, 1])
    return float(np.mean(values)) if values else None


def build_weights(root, scopes=None, *, smoke=False):
    """Write weights/<scope>.json for every scope whose 16 ablation runs (and the base run) are finished.

    `smoke` marks the files (the full benchmark refuses them) and writes uniform placeholder weights when too few
    questions leave every head with the same score.
    """
    from .runtime import config_complete, read_run
    root = Path(root)
    run = read_run(root)
    if not config_complete(root, BASE):
        raise ValueError('The base run is not complete')
    rows = read_jsonl(root / 'inputs.jsonl')

    def load(name):
        folder = root / 'configs' / name
        predictions = read_jsonl(folder / 'predictions.jsonl')
        if [p['eval_id'] for p in predictions] != [r['eval_id'] for r in rows]:
            raise ValueError(f'{name}: prediction order differs from the inputs')
        seconds = sum(read_json(p)['seconds'] for p in (folder / 'batches').glob('*.json'))
        return np.array([p['prediction'] == r['answer'] for p, r in zip(predictions, rows)]), seconds
    base, base_seconds = load(BASE)
    result = {}
    for scope in scopes or SCOPES:
        names = [ablation_name(scope, h) for h in range(HEADS)]
        missing = [n for n in names if not config_complete(root, n)]
        if missing:
            if scopes:
                raise ValueError(f'{scope}: runs not complete: {missing}')
            continue
        loaded = [load(n) for n in names]
        ablated = np.stack([c for c, _ in loaded])
        weights = head_weights(base.mean(), ablated.mean(1))
        flat = weights is None
        if flat:
            if not smoke:
                raise ValueError(f'{scope}: every head has the same ACC, Eq. 3 is 0/0; no weights can be derived')
            weights = np.full(HEADS, 1 / HEADS)
        record = dict(
            schema=SCHEMA, scope=scope, weights=[float(w) for w in weights], flat=flat, smoke=bool(smoke),
            base_acc=float(base.mean()), ablated_acc=[float(v) for v in ablated.mean(1)],
            drop=[float(base.mean() - v) for v in ablated.mean(1)],
            # questions the ablation turned from right to wrong / from wrong to right
            lost=[int((base & ~a).sum()) for a in ablated], gained=[int((~base & a).sum()) for a in ablated],
            split_half_correlation=split_half(base, ablated), questions=len(rows),
            split=run['experiment']['split'], seed=run['experiment']['seed'],
            model=identity(run['experiment']['model']), run=run['fingerprint'],
            seconds=dict(base=base_seconds, ablations=sum(s for _, s in loaded)))
        atomic_json(root / 'weights' / f'{scope}.json', record)
        result[scope] = record
    if not result:
        raise ValueError('No scope has all its ablation runs finished')
    return result


def read_weights(path, scope):
    """Validated weights record of one scope."""
    record = read_json(path)
    if record.get('schema') != SCHEMA or record.get('scope') != scope:
        raise ValueError(f'{path} does not hold HAWK head weights of scope {scope!r}')
    w = np.asarray(record['weights'], dtype=np.float64)
    if w.shape != (HEADS,) or not np.isfinite(w).all() or (w < 0).any() or abs(w.sum() - 1) > 1e-6:
        raise ValueError(f'{path}: expected {HEADS} non-negative weights that sum to 1')
    return record


def closed_rows(pool, samples, seed):
    """`samples` random closed-answer rows of a split, natural mix of types (drivevqa_eval template rule)."""
    from drivevqa_eval.build_key import assign_acc_types
    from .data import subset
    types = assign_acc_types(pool)
    closed = [dict(r, acc_type=types[r['sample_id']]) for r in pool if types[r['sample_id']]]
    if samples > len(closed):
        raise ValueError(f'SAMPLES {samples} exceeds the {len(closed)} closed-answer rows of this split')
    return subset(closed, samples, seed)
