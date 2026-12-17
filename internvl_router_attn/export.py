"""Measure the layer-17 last-query attention of rows, batch by batch, with the code path of the official-test export."""
import numpy as np
from .config import BATCH_SIZE, LAYER, VISUAL_TOKENS


def default_operations():
    from internvl_analysis.collector import collect_prompt_attention
    from internvl_benchmark.adapter import fuse_and_compact
    return dict(prompt=collect_prompt_attention, fuse=fuse_and_compact)


def batch_attention(model, rows, features, *, layer=LAYER, operations=None):
    """float32 [len(rows),1536]: the attention that the last prompt query pays to the 1,536 image tokens at decoder layer `layer`
    (mean over heads, no renormalisation), for rows that carry `input_ids`/`image_positions`. This is the analysis worker's
    per-batch step: fuse the cached image features into the prompt embeddings, locate the image positions in the padded batch,
    reconstruct the attention of the last query."""
    ops = dict(default_operations(), **(operations or {}))
    fused = ops['fuse'](model, rows, features)
    if 'image_positions' not in fused and 'input_ids' in fused:
        width = fused['input_ids'].shape[1]
        fused['image_positions'] = [[width - len(r['input_ids']) + p for p in r['image_positions']] for r in rows]
    values = ops['prompt'](model, fused, layer_ids=[layer])
    values = (values.detach().cpu().numpy() if hasattr(values, 'detach') else np.asarray(values)).astype(np.float32, copy=False)
    if values.shape != (len(rows), 1, VISUAL_TOKENS):
        raise ValueError(f'Attention batch has shape {values.shape}')
    return values[:, 0]


def read_features(reader, rows, *, strict=True):
    """The projected frames of `rows` from the cache (float16 [6,256,2048], finite)."""
    frames = []
    for row in rows:
        value = np.asarray(reader[row['feature_index']])
        if strict and (value.shape != (6, 256, 2048) or value.dtype != np.float16):
            raise ValueError('Projected cache frame geometry/dtype mismatch')
        if not np.isfinite(value).all():
            raise ValueError('Nonfinite projected cache frame')
        frames.append(value)
    return frames


def batches(count, batch_size=BATCH_SIZE):
    """(start, stop) of the fixed consecutive batches of `count` rows; the last one may be shorter."""
    return [(start, min(start + batch_size, count)) for start in range(0, count, batch_size)]
