"""Prune2Drive SigLIP layer-0 DBSCAN patch entropy computation and per-frame caching."""
from collections import Counter, deque
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from . import DBSCAN_EPS, ENTROPY_GRID, NUM_VIEWS, PATCHES_PER_VIEW


def compute_normalized_entropy(cluster_labels: Sequence[int]) -> float:
    """Normalized Shannon entropy matching Prune2Drive SigLipEncoder.compute_entropy_and_redundancy."""
    counter = Counter(int(label) for label in cluster_labels)
    total = len(cluster_labels)
    num_clusters = len(counter)
    if total == 0 or num_clusters <= 1:
        return 0.0
    entropy = sum(
        -(count / total) * math.log(count / total, 2)
        for count in counter.values()
        if count > 0
    )
    return entropy / math.log(num_clusters, 2)


def _connected_components_dbscan(distance_matrix: np.ndarray, eps: float) -> np.ndarray:
    """Exact DBSCAN(eps, min_samples=1, metric='precomputed') via BFS connected components.

    When min_samples=1, every point is a core point and DBSCAN clusters are identically
    the connected components of the threshold graph (distance <= eps).
    """
    n = distance_matrix.shape[0]
    labels = np.full(n, -1, dtype=np.int64)
    cluster_id = 0
    for start in range(n):
        if labels[start] != -1:
            continue
        labels[start] = cluster_id
        queue = deque([start])
        while queue:
            node = queue.popleft()
            neighbors = np.flatnonzero((distance_matrix[node] <= eps) & (labels == -1))
            for nb in neighbors:
                labels[nb] = cluster_id
                queue.append(int(nb))
        cluster_id += 1
    return labels


def _cluster_distance_matrix(distance_matrix: np.ndarray, eps: float) -> np.ndarray:
    try:
        from sklearn.cluster import DBSCAN

        return DBSCAN(eps=eps, min_samples=1, metric='precomputed').fit(distance_matrix).labels_
    except ImportError:
        return _connected_components_dbscan(distance_matrix, eps)


def cosine_distance_matrix(features: np.ndarray) -> np.ndarray:
    """Pairwise cosine distance matrix 1 - cos(u, v) in float32, clamped to [0, 2]."""
    arr = np.asarray(features, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    normalized = arr / norms
    cos_sim = np.clip(normalized @ normalized.T, -1.0, 1.0)
    dist = np.maximum(0.0, 1.0 - cos_sim)
    np.fill_diagonal(dist, 0.0)
    return dist


def compute_view_entropy_sum(
    view_hidden: np.ndarray,
    *,
    eps: float = DBSCAN_EPS,
    grid: int = ENTROPY_GRID,
) -> float:
    """Compute Prune2Drive's summed normalized DBSCAN entropy over a grid x grid spatial partition.

    For SigLIP-SO400M (729 tokens = 27x27), grid=3 splits the view into 9 patches of 9x9=81 tokens,
    runs DBSCAN(eps=0.25, min_samples=1) on each patch's cosine distance matrix, and sums their
    normalized Shannon entropies.
    """
    arr = np.asarray(view_hidden, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f'Expected 2D view hidden states [N, D], got shape {arr.shape}')
    n_tokens, hidden_dim = arr.shape
    side = int(round(math.sqrt(n_tokens)))
    if side * side != n_tokens or side % grid != 0:
        raise ValueError(f'Token count {n_tokens} cannot form a {grid}x{grid} spatial partition')
    patch_side = side // grid
    spatial = arr.reshape(side, side, hidden_dim)
    entropy_sum = 0.0
    for row in range(grid):
        for col in range(grid):
            patch = spatial[
                row * patch_side:(row + 1) * patch_side,
                col * patch_side:(col + 1) * patch_side,
            ].reshape(-1, hidden_dim)
            dist = cosine_distance_matrix(patch)
            labels = _cluster_distance_matrix(dist, eps=eps)
            entropy_sum += compute_normalized_entropy(labels)
    return float(entropy_sum)


def compute_frame_entropy_sums(
    layer0_hidden,
    *,
    eps: float = DBSCAN_EPS,
    grid: int = ENTROPY_GRID,
) -> list[float]:
    """Compute per-view entropy_sum list from SigLIP encoder layer-0 output [V, 729, D]."""
    if hasattr(layer0_hidden, 'detach'):
        arr = layer0_hidden.detach().float().cpu().numpy()
    else:
        arr = np.asarray(layer0_hidden, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f'Expected 3D layer-0 hidden states [V, N, D], got shape {arr.shape}')
    return [compute_view_entropy_sum(arr[v], eps=eps, grid=grid) for v in range(arr.shape[0])]


def encode_with_entropy(vision_encoder, pixel_values, *, eps: float = DBSCAN_EPS, grid: int = ENTROPY_GRID):
    """Run DriveMM VisionEncoder once and capture SigLIP encoder layer-0 output for entropy.

    Returns:
        (projected_features [V, 729, 4096] FP16 tensor, entropy_sum list[float] of length V)
    """
    captured = {}

    def _hook(_module, _inputs, outputs):
        hidden = outputs[0] if isinstance(outputs, tuple) else outputs
        captured['layer0'] = hidden.detach()

    layer0 = vision_encoder.tower.vision_tower.vision_model.encoder.layers[0]
    handle = layer0.register_forward_hook(_hook)
    try:
        projected = vision_encoder.encode(pixel_values)
    finally:
        handle.remove()

    if 'layer0' not in captured:
        raise RuntimeError('Failed to capture SigLIP encoder layer-0 hidden states')
    entropy_sum = compute_frame_entropy_sums(captured['layer0'], eps=eps, grid=grid)
    return projected, entropy_sum


class EntropyCache:
    """Lightweight per-frame cache of SigLIP layer-0 entropy sums [num_frames, 4]."""

    def __init__(self, frame_ids: Sequence[str], entropies: np.ndarray, metadata: dict):
        self.frame_ids = list(frame_ids)
        self.entropies = np.asarray(entropies, dtype=np.float32)
        self.metadata = dict(metadata)
        if self.entropies.shape != (len(self.frame_ids), NUM_VIEWS):
            raise ValueError(
                f'Expected entropy array shape ({len(self.frame_ids)}, {NUM_VIEWS}), got {self.entropies.shape}'
            )
        self._index = {fid: i for i, fid in enumerate(self.frame_ids)}

    def get(self, frame_id: str) -> list[float]:
        if frame_id not in self._index:
            raise KeyError(f'Frame {frame_id} not found in entropy cache')
        return [float(x) for x in self.entropies[self._index[frame_id]]]

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / 'entropy.npy', self.entropies)
        payload = {
            'frame_ids': self.frame_ids,
            'num_views': NUM_VIEWS,
            'patches_per_view': PATCHES_PER_VIEW,
            **self.metadata,
        }
        (directory / 'entropy_manifest.json').write_text(
            json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8'
        )

    @classmethod
    def load(cls, directory: Path) -> 'EntropyCache':
        directory = Path(directory)
        manifest = json.loads((directory / 'entropy_manifest.json').read_text(encoding='utf-8'))
        entropies = np.load(directory / 'entropy.npy', allow_pickle=False)
        frame_ids = manifest.pop('frame_ids')
        return cls(frame_ids, entropies, manifest)
