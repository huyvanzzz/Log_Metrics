"""Diverse visual tokens, chosen on the projected image features of one frame (numpy, CPU).

Greedy orthogonal residual, the diversity term of MAP Eq. 4 WITHOUT its attention factor: every step adds the token with the
largest part outside the span of the tokens already kept. MAP multiplies that part by the attention, which on DriveLMM-o1
keeps most of the plain top-k. Two modes:
  unit : every token is scaled to length 1 first, so only the direction counts
  raw  : the features as they are (MAP, GOTS), so a longer token is also preferred
"""
import numpy as np

MODES = ('unit', 'raw')
NOTHING_NEW = 1e-10           # share of the largest squared length below which a residual is rounding noise


def gram(features, mode):
    """[tokens, tokens] inner products in fp64: in fp32 the near ties of the first steps change the chosen tokens."""
    if mode not in MODES:
        raise ValueError(f'unknown diversity mode {mode!r}; choose from {MODES}')
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('the features must be a finite [tokens, hidden] array')
    if mode == 'unit':
        length = np.linalg.norm(x, axis=1, keepdims=True)
        if (length == 0).any():
            raise ValueError('a token with zero length has no direction')
        x = x / length
    return x @ x.T


def complete(products, target, keep, mode):
    """`target` followed by the diverse tokens that fill it up to `keep` distinct ids, in the order they are chosen (ties: lower id).
    Without a target the first token is the one least similar to the whole image (unit: lowest mean cosine; raw: the longest).
    Pivoted Cholesky on the inner products: the residual lengths are those of Gram-Schmidt on the vectors."""
    tokens = len(products)
    target = [int(t) for t in target]
    if not 1 <= keep <= tokens or len(target) > keep or len(set(target)) != len(target):
        raise ValueError('target must hold distinct ids, at most `keep`, and keep at most the number of tokens')
    if not target and mode == 'unit':
        target = [int(products.mean(1).argmin())]
    residual = products.diagonal().copy()
    noise = NOTHING_NEW * residual.max()
    rows = np.zeros((keep, tokens))
    used = np.zeros(tokens, dtype=bool)
    chosen = []
    while len(chosen) < keep:
        step = len(chosen)
        token = target[step] if step < len(target) else int(np.where(used, -1.0, residual).argmax())
        if residual[token] > noise:
            rows[step] = (products[token] - rows[:step, token] @ rows[:step]) / np.sqrt(residual[token])
            residual = np.maximum(residual - rows[step] ** 2, 0.0)
        used[token] = True
        chosen.append(token)
    return np.array(chosen, dtype=np.int64)
