"""Token scores from the last-prompt-token attention `[N, layers, visual]` (numpy, CPU).

sum_layers : sum over the layers of the head-mean attention, no per-layer normalisation (2B repo internvl_sum24/data.py).
qcts       : MAP Eq. 2 as in the 2B repo internvl_map_qcts/qcts.py, over the 32 layers: per layer the Jensen-Shannon
             divergence between the L1-normalised attention of the question and of the reference question on the same frame;
             the scores are the question's normalised attention at the layer with the largest divergence.
lowest_entropy : the question's normalised attention at the layer, out of a range, where it has the lowest Shannon entropy.
one_layer      : the normalised attention of the same layer for every question.
"""
import numpy as np

from .config import LAYERS, VISUAL

CHUNK = 256


def load_attention(path, layers=LAYERS, visual=VISUAL):
    """Memory-mapped export, checked: shape, finite, non-negative, every (row, layer) sum in (0, 1]."""
    array = np.load(path, mmap_mode='r')
    if array.ndim != 3 or array.shape[1:] != (layers, visual) or not len(array) or array.dtype.kind != 'f':
        raise ValueError(f'{path}: expected a float [N, {layers}, {visual}] array, got {array.dtype} {array.shape}')
    for start in range(0, len(array), CHUNK):
        block = np.asarray(array[start:start + CHUNK], dtype=np.float64)
        if not np.isfinite(block).all() or (block < 0).any():
            raise ValueError(f'{path}: NaN, Inf or negative values')
        total = block.sum(-1)
        if (total <= 0).any() or (total > 1 + 1e-4).any():
            raise ValueError(f'{path}: a (row, layer) attention sum is 0 (row not written) or above 1')
    return array


def sum_layers(attention):
    return np.concatenate([np.asarray(attention[i:i + CHUNK], dtype=np.float64).sum(1) for i in range(0, len(attention), CHUNK)]).astype(np.float32)


def _normalise(values):
    values = np.asarray(values, dtype=np.float64)
    return values / values.sum(-1, keepdims=True)


def _js(p, q):
    m = 0.5 * (p + q)
    ratio = lambda x: np.divide(x, m, out=np.ones_like(x), where=x > 0)
    return np.maximum(0.5 * (p * np.log(ratio(p))).sum(-1) + 0.5 * (q * np.log(ratio(q))).sum(-1), 0.0)


def qcts(attention, reference, slots):
    """`reference` [F, layers, visual], `slots[n]` the frame row of sample n. Returns (layer [N], scores [N, visual], js [N])."""
    slots = np.asarray(slots, dtype=np.int64)
    if reference.shape[1:] != attention.shape[1:] or slots.shape != (len(attention),) or (slots < 0).any() or (slots >= len(reference)).any():
        raise ValueError('reference attention / frame slots do not match the question attention')
    layer = np.empty(len(attention), dtype=np.int32)
    scores = np.empty((len(attention), attention.shape[2]), dtype=np.float32)
    best = np.empty(len(attention), dtype=np.float64)
    for start in range(0, len(attention), CHUNK):
        p = _normalise(attention[start:start + CHUNK])
        divergence = _js(p, _normalise(reference[slots[start:start + CHUNK]]))
        rows = np.arange(len(p))
        chosen = divergence.argmax(1)
        stop = start + len(p)
        layer[start:stop], best[start:stop] = chosen, divergence[rows, chosen]
        scores[start:stop] = p[rows, chosen]
    return layer, scores, best


def lowest_entropy(attention, first, last, top=None):
    """Layers `first`..`last`, both included; ties: the lower layer. `top`: the entropy of only the `top` largest values of a layer, divided
    by their sum (None: all tokens); the scores are those of all tokens either way. Returns (layer [N], scores [N, visual], entropy [N], nats)."""
    visual = attention.shape[2]
    if not 0 <= first <= last < attention.shape[1] or not (top is None or 1 <= top <= visual):
        raise ValueError(f'layers {first}..{last} / top {top} do not fit an attention of shape {attention.shape}')
    layer = np.empty(len(attention), dtype=np.int32)
    scores = np.empty((len(attention), visual), dtype=np.float32)
    lowest = np.empty(len(attention), dtype=np.float64)
    for start in range(0, len(attention), CHUNK):
        p = _normalise(attention[start:start + CHUNK, first:last + 1])
        q = p if top is None else _normalise(np.partition(p, visual - top, axis=-1)[..., visual - top:])
        entropy = -(q * np.log(np.where(q > 0, q, 1))).sum(-1)
        rows, chosen, stop = np.arange(len(p)), entropy.argmin(1), start + len(p)
        layer[start:stop], lowest[start:stop] = first + chosen, entropy[rows, chosen]
        scores[start:stop] = p[rows, chosen]
    return layer, scores, lowest


def one_layer(attention, layer):
    """[N, visual] scores: the normalised attention of `layer`."""
    if not 0 <= layer < attention.shape[1]:
        raise ValueError(f'layer {layer} does not exist, the attention has {attention.shape[1]}')
    return _normalise(attention[:, layer]).astype(np.float32)


def top_k(scores, keep):
    """Visual ids of the `keep` largest scores per row, in image order (ties: lower id first)."""
    scores = np.asarray(scores)
    if scores.ndim != 2 or not np.isfinite(scores).all() or not 1 <= keep <= scores.shape[1]:
        raise ValueError('scores must be finite [N, visual] and 1 <= keep <= visual')
    return np.sort(np.argsort(-scores, axis=1, kind='stable')[:, :keep], axis=1).astype(np.uint16)
