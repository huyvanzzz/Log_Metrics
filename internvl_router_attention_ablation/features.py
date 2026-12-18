"""Statistics over visual tokens only. Camera entropy is conditional within camera."""
import numpy as np

K = np.array([8, 16, 32, 64, 128, 256, 512])
NAMES = (['entropy', 'gini', 'max'] + [f'coverage_{k}' for k in K] +
         [f'gap_{k}' for k in K] + [f'mass_cam{i}' for i in range(6)] +
         [f'entropy_cam{i}' for i in range(6)])


def entropy(p):
    return -(p * np.log(np.maximum(p, 1e-300))).sum(-1) / np.log(p.shape[-1])


def statistics(values):
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != 1536:
        raise ValueError('Expected one layer with 6 × 256 visual tokens per QA')
    out = np.empty((len(values), len(NAMES)), np.float32)
    for start in range(0, len(values), 512):
        p = values[start:start+512].astype(np.float64)
        total = p.sum(1, keepdims=True)
        if not np.isfinite(p).all() or (p < 0).any() or (total <= 0).any():
            raise ValueError(f'Invalid attention near row {start}')
        p /= total
        a = np.sort(p)[:, ::-1]
        n = a.shape[1]
        gini = (a * ((n - 1 - 2*np.arange(n))/n)).sum(1)
        cameras = p.reshape(-1, 6, 256)
        mass = cameras.sum(-1)
        within = cameras / np.maximum(mass[..., None], 1e-300)
        out[start:start+len(a)] = np.column_stack((
            entropy(p), gini, a[:, 0], np.cumsum(a, axis=1)[:, K-1],
            a[:, K-1] - a[:, K], mass, entropy(within)))
    return out


def fit_scaler(x, split):
    train = x[split == 0].astype(np.float64)
    if not len(train):
        raise ValueError('Empty training split')
    std = train.std(0)
    return train.mean(0), np.where(std > 1e-10, std, 1.)
