"""SGPrune Algorithm 2 (Eq. 11-16): online adaptive multi-view token pruning.

Question-agnostic: it uses only the current visual tokens and the stored subspaces, so
it runs once per unique frame (189 test frames) and the result is shared by every
question of that frame. Operates on the post-projector ``(6, 256, 2048)`` tokens
(the paper uses pre-projector tokens). ``K`` is the TOTAL budget over all views.
"""
import time

import numpy as np

from .config import BETA, CAMERAS, EPS, K, TOKENS_PER_CAM


def _flat(frame):
    f = np.asarray(frame)
    if f.ndim == 3:
        f = f.reshape(-1, f.shape[-1])
    return f


def subspace_relevance(frame, basis, eps=EPS):
    """Eq. (11): ``e = ||U_v f|| / max(||f||, eps)`` for every token, shape ``(P,)``."""
    f = _flat(frame).astype(np.float64)
    u = np.asarray(basis, dtype=np.float64)
    per_view = f.shape[0] // u.shape[0]
    out = np.empty(f.shape[0], dtype=np.float64)
    for v in range(u.shape[0]):
        block = f[v * per_view:(v + 1) * per_view]
        out[v * per_view:(v + 1) * per_view] = np.linalg.norm(block @ u[v].T, axis=1) / np.maximum(
            np.linalg.norm(block, axis=1), eps)
    return out


def rank_weights(e, beta=BETA):
    """Eq. (12): ``g = exp(beta * (rank/(|P|-1) - 1/2))`` with ascending ranks 0..|P|-1 over all views."""
    e = np.asarray(e)
    order = np.argsort(e, kind='stable')
    rank = np.empty(len(e), dtype=np.float64)
    rank[order] = np.arange(len(e))
    return np.exp(beta * (rank / (len(e) - 1) - 0.5))


def _result(selected, per_view_size):
    selection = np.sort(np.asarray(selected, dtype=np.int64)).astype(np.uint16)
    return dict(selection=selection,
                per_view=np.bincount(selection.astype(np.int64) // per_view_size, minlength=CAMERAS))


def select_sgprune_single(frame, basis, k=K, beta=BETA, eps=EPS):
    """Reference NumPy implementation (FP64) of Algorithm 2 for one frame."""
    f = _flat(frame).astype(np.float64)
    if k > len(f):
        raise ValueError('Budget exceeds the number of visual tokens')
    g = rank_weights(subspace_relevance(f, basis, eps), beta)
    unit = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), eps)
    chosen = np.zeros(len(f), dtype=bool)
    minimum = np.full(len(f), np.inf)
    selected = [int(np.argmax(g))]                       # Eq. (13)
    chosen[selected[0]] = True
    for _ in range(1, k):                                # t = 2..K
        minimum = np.minimum(minimum, 1.0 - unit @ unit[selected[-1]])      # Eq. (14), running minimum
        score = np.where(chosen, -np.inf, g * minimum)
        q = int(np.argmax(score))                        # Eq. (15)
        chosen[q] = True
        selected.append(q)
    return _result(selected, len(f) // CAMERAS)


def select_sgprune_torch(frame, basis, k=K, beta=BETA, eps=EPS):
    """Same algorithm in PyTorch FP32 (GPU friendly). Indices agree with the NumPy reference on data without ties."""
    import torch
    f = frame.float()
    f = f.reshape(-1, f.shape[-1])
    u = basis.to(device=f.device, dtype=torch.float32)
    per_view = f.shape[0] // u.shape[0]
    norm = f.norm(dim=1)
    e = torch.empty(f.shape[0], dtype=torch.float32, device=f.device)
    for v in range(u.shape[0]):
        s = slice(v * per_view, (v + 1) * per_view)
        e[s] = (f[s] @ u[v].T).norm(dim=1) / norm[s].clamp_min(eps)
    rank = torch.empty(f.shape[0], dtype=torch.float32, device=f.device)
    rank[torch.argsort(e, stable=True)] = torch.arange(f.shape[0], dtype=torch.float32, device=f.device)
    g = torch.exp(beta * (rank / (f.shape[0] - 1) - 0.5))
    unit = f / norm.clamp_min(eps)[:, None]
    chosen = torch.zeros(f.shape[0], dtype=torch.bool, device=f.device)
    minimum = torch.full((f.shape[0],), float('inf'), device=f.device)
    selected = [int(torch.argmax(g))]
    chosen[selected[0]] = True
    for _ in range(1, k):
        minimum = torch.minimum(minimum, 1.0 - unit @ unit[selected[-1]])
        score = (g * minimum).masked_fill(chosen, float('-inf'))
        q = int(torch.argmax(score))
        chosen[q] = True
        selected.append(q)
    return _result(selected, f.shape[0] // CAMERAS)


def select_sgprune_frames(get_frame, indices, basis, k=K, beta=BETA, eps=EPS, use_torch=False, device='cpu'):
    """Run Algorithm 2 once per frame. ``get_frame(i)`` returns the ``(6,256,d)`` tokens of feature index ``i``."""
    selections, per_view = [], []
    if use_torch:
        import torch
        u = torch.as_tensor(np.asarray(basis), dtype=torch.float32, device=device)
    started = time.perf_counter()
    for i in indices:
        frame = get_frame(i)
        if use_torch:
            out = select_sgprune_torch(torch.as_tensor(np.asarray(frame), device=device), u, k, beta, eps)
        else:
            out = select_sgprune_single(frame, basis, k, beta, eps)
        selections.append(out['selection'])
        per_view.append(out['per_view'])
    elapsed = time.perf_counter() - started
    return dict(selection=np.stack(selections), per_view=np.stack(per_view),
                ms_per_frame=1000.0 * elapsed / max(len(selections), 1), seconds=elapsed)


def expand_to_rows(rows, frame_indices, selection):
    """Map each row's ``feature_index`` to its frame's selection; returns ``(N, K)`` uint16."""
    position = {int(i): n for n, i in enumerate(frame_indices)}
    out = np.empty((len(rows), selection.shape[1]), dtype=np.uint16)
    for r, row in enumerate(rows):
        out[r] = selection[position[int(row['feature_index'])]]
    return out


def view_allocation_stats(per_view):
    """Per-camera K_v statistics over frames (Eq. 16)."""
    per_view = np.asarray(per_view, dtype=np.float64)
    return [dict(mean=float(c.mean()), std=float(c.std()), min=float(c.min()), max=float(c.max()))
            for c in per_view.T]
