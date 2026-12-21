"""SGPrune offline math: text-token filter (Eq. 1-2), head/token scoring (Eq. 4-7)
and exact centered PCA by streaming FP64 sufficient statistics (Eq. 8-10).

The PCA here runs on **post-projector** 2048-d tokens (the original paper uses
pre-projector tokens). Centered PCA from ``(count, sum_x, sum_xx^T)`` is exactly the
set of right singular vectors of ``X - 1 mu^T`` and two shards merge by plain
addition, so the result does not depend on how the rows were split across GPUs.
"""
from pathlib import Path

import numpy as np
import torch


def select_text_tokens(z, t):
    """Eq. (1)-(2).

    ``z``: (|P|, d) projected visual embeddings, ``t``: (|C|, d) input embeddings of the
    candidate text tokens. ``a_j = mean_P softmax_C(z . t)_j``; keep ``a_j > mean(a)``.
    Returns ``(keep_indices_into_C, a, fallback)``; if no candidate exceeds the mean
    (all scores equal) every candidate is kept and ``fallback`` is True.
    """
    z = torch.as_tensor(z).double()
    t = torch.as_tensor(t).double()
    if t.shape[0] == 0:
        raise ValueError('No candidate text tokens')
    a = torch.softmax(z @ t.T, dim=1).mean(0)
    keep = torch.nonzero(a > a.mean(), as_tuple=False).reshape(-1)
    fallback = keep.numel() == 0
    if fallback:
        keep = torch.arange(t.shape[0])
    return keep, a.float(), fallback


def score_visual_tokens(attn, *, top_heads, top_m, cameras):
    """Eq. (4)-(6) on corrected attention ``attn`` of shape ``[H, |R|, |P|]``.

    Heads are ranked by their total corrected attention (sum over R and P) and the
    top-H_s are kept *before* any averaging; the score of a visual token is the mean
    over the kept heads and over R; the top-M tokens are then taken inside each camera.
    """
    heads_total, rows, visual = attn.shape
    if visual % cameras:
        raise ValueError('Visual tokens do not split evenly over cameras')
    top_heads = min(int(top_heads), heads_total)
    heads = torch.topk(attn.sum((1, 2)), top_heads).indices
    scores = attn[heads].mean((0, 1))
    per_camera = visual // cameras
    local = torch.topk(scores.reshape(cameras, per_camera), min(int(top_m), per_camera), dim=1).indices
    offset = (torch.arange(cameras, device=local.device) * per_camera)[:, None]
    return dict(heads=heads, scores=scores, indices=local + offset)


class StreamingPCA:
    """Per-camera ``count``, ``sum_x`` and ``sum_xx^T`` in FP64."""

    def __init__(self, cameras, dim):
        self.cameras, self.dim = int(cameras), int(dim)
        self.count = np.zeros(self.cameras, dtype=np.int64)
        self.sum_x = np.zeros((self.cameras, self.dim), dtype=np.float64)
        self.sum_xxT = np.zeros((self.cameras, self.dim, self.dim), dtype=np.float64)

    def update(self, camera, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError('Expected (n, dim) vectors')
        self.count[camera] += x.shape[0]
        self.sum_x[camera] += x.sum(0)
        self.sum_xxT[camera] += x.T @ x

    def merge(self, other):
        if (other.cameras, other.dim) != (self.cameras, self.dim):
            raise ValueError('Cannot merge statistics with different geometry')
        self.count += other.count
        self.sum_x += other.sum_x
        self.sum_xxT += other.sum_xxT
        return self

    def save(self, path, *, extra=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + '.tmp.npz')
        np.savez(temporary, count=self.count, sum_x=self.sum_x, sum_xxT=self.sum_xxT,
                 **{f'extra_{k}': np.asarray(v) for k, v in (extra or {}).items()})
        temporary.replace(path)
        return path

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            pca = cls(data['count'].shape[0], data['sum_x'].shape[1])
            pca.count, pca.sum_x, pca.sum_xxT = data['count'].copy(), data['sum_x'].copy(), data['sum_xxT'].copy()
        return pca

    def finalize(self, c):
        """Return ``U (cameras, c, dim)`` float32 orthonormal rows, per-camera mean and variance ratios."""
        if c > self.dim:
            raise ValueError('Subspace dimension exceeds feature dimension')
        if (self.count < 2).any():
            raise ValueError('Every camera needs at least two collected vectors')
        basis = np.zeros((self.cameras, c, self.dim), dtype=np.float32)
        mean = np.zeros((self.cameras, self.dim), dtype=np.float64)
        ratio = np.zeros((self.cameras, c), dtype=np.float64)
        for v in range(self.cameras):
            n = float(self.count[v])
            mean[v] = self.sum_x[v] / n
            scatter = self.sum_xxT[v] - np.outer(self.sum_x[v], self.sum_x[v]) / n
            scatter = (scatter + scatter.T) / 2
            values, vectors = np.linalg.eigh(scatter)
            values, vectors = values[::-1], vectors[:, ::-1]
            rows = vectors[:, :c].T.copy()
            # Deterministic sign: largest-magnitude component positive.
            rows *= np.where(rows[np.arange(c), np.abs(rows).argmax(1)] < 0, -1.0, 1.0)[:, None]
            basis[v] = rows.astype(np.float32)
            ratio[v] = np.clip(values[:c], 0, None) / max(float(np.clip(values, 0, None).sum()), 1e-300)
        return dict(U=basis, mean=mean, explained_variance_ratio=ratio, count=self.count.copy())
