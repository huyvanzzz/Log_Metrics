"""Prefill-only DriveMM attention. The single-process worker still runs the original SDPA."""
from contextlib import contextmanager
import math
from pathlib import Path

import numpy as np

from .files import write_json
from .sources import sha256
from internvl_benchmark.cache import CAMERAS


def layout(ids, span, width, patches=729):
    markers = [i for i, token in enumerate(ids) if token == -200]
    start, end = span
    if len(markers) != 6 or not markers[-1] < start < end <= len(ids):
        raise ValueError('Expected six cameras followed by a nonempty question')
    # Each marker becomes 729 patches PLUS one image_newline. Only patches are keys of interest.
    pad = width - len(ids)
    vision = [pad + pos + camera * patches + j for camera, pos in enumerate(markers) for j in range(patches)]
    shift = pad + 6 * patches
    return vision, list(range(start + shift, end + shift)) + [width + 6 * patches - 1], pad


def reduce_rows(q, k, positions, mask=None, chunk=32):
    """[heads, sequence, dim] -> [last/mean, 6, patches]. Keep the full causal softmax denominator."""
    import torch
    vision, queries, pad = positions
    keys = torch.arange(k.size(1), device=q.device)
    total = torch.zeros(len(vision), device=q.device, dtype=torch.float32)
    transposed = k.transpose(1, 2).float()
    for start in range(0, len(queries), chunk):
        block = queries[start:start + chunk]
        logits = (q.index_select(1, block).float() @ transposed) / math.sqrt(q.size(-1))
        if mask is not None:
            bias = mask.index_select(-2, block)
            if bias.dtype == torch.bool:
                logits.masked_fill_(~bias, -torch.inf)
            else:
                logits.add_(bias)
        valid = (keys >= pad) & (keys <= block[:, None])
        logits.masked_fill_(~valid, -torch.inf)
        rows = logits.softmax(-1).mean(0).index_select(1, vision)
        count = min(len(block), len(queries) - 1 - start)
        total.add_(rows[:count].sum(0))
    last = rows[-1]
    # The appended last query is a separate measurement, never part of the question mean.
    return torch.stack((last, total / (len(queries) - 1))).reshape(2, 6, -1)


@contextmanager
def capture(ids, spans, layers, *, patches=729):
    """Observe post-RoPE Q/K after KV-head expansion in transformers 4.46.3."""
    import torch
    import torch.nn.functional as F
    width = max(map(len, ids))
    size = width + 6 * patches
    layouts = [layout(row, span, width, patches) for row, span in zip(ids, spans, strict=True)]
    original = F.scaled_dot_product_attention
    positions, results = [], []

    def observed(q, k, v, *args, **kwargs):
        if q.size(-2) > 1:
            if q.shape != k.shape or q.size(0) != len(ids) or q.size(-2) != size or len(results) >= layers:
                raise ValueError(f'Unexpected DriveMM prefill geometry {q.shape}, expected length {size}')
            if not positions:
                positions.extend((torch.tensor(vis, device=q.device), torch.tensor(tokens, device=q.device), pad)
                                 for vis, tokens, pad in layouts)
            mask = kwargs.get('attn_mask', args[0] if args else None)
            if mask is not None:
                mask = mask.expand(len(ids), -1, size, size)
            results.append(torch.stack([reduce_rows(q[i], k[i], pos, None if mask is None else mask[i])
                                        for i, pos in enumerate(positions)]).half())
        return original(q, k, v, *args, **kwargs)

    F.scaled_dot_product_attention = observed
    try:
        yield results
        if len(results) != layers:
            raise RuntimeError(f'Captured {len(results)} of {layers} decoder layers')
    finally:
        F.scaled_dot_product_attention = original


def save_batch(drive, config, records, results):
    import torch
    values = torch.stack(results, dim=1).cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite prefill attention')
    ids = [r['eval_id'] for r in records]
    directory = Path(drive) / 'attention'
    directory.mkdir(exist_ok=True)
    path = directory / f'{min(ids):06d}-{len(ids)}.npz'
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as handle:
        np.savez(handle, eval_id=ids, last=values[:, :, 0], mean=values[:, :, 1], fingerprint=config['fingerprint'])
    temp.replace(path)
    info = dict(file=path.name, bytes=path.stat().st_size, sha256=sha256(path))
    for i, record in enumerate(records):
        record['attention'] = dict(info, row=i)


def verify(drive):
    """Validate shards against receipts and build an eval_id -> file/row index."""
    from . import store
    drive = Path(drive)
    config = store.read_run(drive)
    records = store.committed(drive, config)
    index, checked = {}, set()
    for e in range(len(config['sample_ids'])):
        info = records[e]['attention']
        path = drive / 'attention' / info['file']
        if path not in checked:
            if sha256(path) != info['sha256']:
                raise ValueError(f'Attention checksum mismatch: {path}')
            with np.load(path, allow_pickle=False) as data:
                if data['fingerprint'].item() != config['fingerprint']:
                    raise ValueError(f'Foreign shard: {path}')
                for row, item in enumerate(data['eval_id'].tolist()):
                    if records[item]['attention'] != dict(info, row=row):
                        raise ValueError(f'Wrong attention mapping: {path}')
                    index[str(item)] = dict(file=path.name, row=row, sample_id=config['sample_ids'][item])
                for name in ('last', 'mean'):
                    array = data[name]
                    if array.shape != (len(data['eval_id']), config['layers'], 6, 729) or array.dtype != np.float16:
                        raise ValueError(f'Invalid {name} geometry: {path}')
            checked.add(path)
    if len(index) != len(records):
        raise ValueError('Incomplete attention index')
    write_json(drive / 'attention' / 'index.json', dict(fingerprint=config['fingerprint'], cameras=list(CAMERAS),
               layers=config['layers'], patches=[27, 27], dtype='float16', records=index))
    return len(index)
