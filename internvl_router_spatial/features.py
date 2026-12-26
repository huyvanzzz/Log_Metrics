"""Offline, one frame per group of questions. No dense per-QA visual cache."""
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from internvl_benchmark.cache import CacheReader
from internvl_benchmark.store import atomic_json, digest, read_json
from internvl_router.config import K_VALUES
from internvl_router.data import load_dataset
from internvl_router.selection import stable_order


def group(x):
    # Flatten camera, region row, region col. Move within-region rows after region cols.
    return x.reshape(len(x), 6, 4, 4, 4, 4, -1).transpose(3, 4).reshape(len(x), 96, 16, -1)


def masks_from_order(order):
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(1536, device=order.device).expand_as(order))
    budgets = order.new_tensor(K_VALUES)
    masks = ranks[:, None, :] < budgets[None, :, None]
    return group(masks.transpose(1, 2)).permute(0, 3, 1, 2)


def spatial_features(frame, order):
    """One [6,256,2048] frame, multiple stable QA rankings. FP32 reductions."""
    x = group(frame[None]).float()[0]
    masks = masks_from_order(order).float()
    counts = masks.sum(-1)
    kept = torch.einsum('bkrn,rnd->bkrd', masks, x) / counts.clamp_min(1).unsqueeze(-1)
    distance = 1 - F.cosine_similarity(x.mean(1)[None, None], kept, dim=-1, eps=1e-8)
    empty = counts == 0
    return torch.stack((counts / 16, distance.masked_fill(empty, 0), empty.float()), -1)


def extract(work, cache, scores, signature, device='cuda:0'):
    work = Path(work)
    arrays = load_dataset(work)['arrays']
    frames = arrays['frame_row']
    if scores.shape != (len(frames), 1536):
        raise ValueError('Layer-17 QA/token geometry mismatch')
    layout = read_json(work/'pooled.json')['identity']
    source = layout['source_index']
    reader = CacheReader(cache)
    if source != [reader.index[key] for key in layout['frame_keys']]:
        raise ValueError('Frame order differs from pooled inputs')
    path = work/'spatial.npy'
    receipt = work/'spatial.json'
    meta = dict(inputs=digest(work/'manifest.json'), scores=signature, budgets=list(K_VALUES))
    if receipt.exists():
        saved = read_json(receipt)
        if saved['identity'] != meta or saved['sha'] != digest(path):
            raise ValueError('Stale spatial cache. Use a fresh work directory.')
        return
    features = np.lib.format.open_memmap(path, mode='w+', dtype=np.float16, shape=(len(frames), 7, 96, 3))
    groups = np.split(np.argsort(frames, kind='stable'), np.cumsum(np.bincount(frames))[:-1])
    if len(groups) != len(source) or any(len(g) == 0 for g in groups):
        raise ValueError('Unmapped frame')
    if torch.device(device).type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for index, rows in tqdm(enumerate(groups), total=len(groups), desc='Spatial features'):
        frame = torch.tensor(reader[source[index]], device=device)
        for start in range(0, len(rows), 16):
            ids = rows[start:start+16]
            order = torch.tensor(stable_order(scores[ids]), device=device, dtype=torch.long)
            features[ids] = spatial_features(frame, order).cpu().numpy()
    features.flush()
    if not np.isfinite(features).all() or not np.all(features[..., 0].sum(-1) * 16 == K_VALUES):
        raise ValueError('Invalid spatial features or Top-K counts')
    elapsed = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device)/2**20 if torch.device(device).type == 'cuda' else None
    atomic_json(receipt, dict(identity=meta, sha=digest(path), frames=len(groups), questions=len(frames),
                              elapsed_s=elapsed, ms_per_qa=elapsed * 1000 / len(frames), peak_mib=peak))


class Inputs:
    def __init__(self, work, device):
        from internvl_router.training import DeviceData
        self.storage = DeviceData(load_dataset(work), work/'pooled.npy', device)
        self.a = self.storage.arrays
        self.features = torch.tensor(np.load(work/'spatial.npy'), device=device)
        last = self.a['q_tokens'][self.a['q_offsets'][1:] - 1]
        self.text = self.storage.embedding[torch.as_tensor(last, device=device, dtype=torch.long)]
        self.frames = torch.as_tensor(self.a['frame_row'], device=device, dtype=torch.long)

    def batch(self, name, rows, *, visual_rows=None, coverage_rows=None, distance_rows=None,
              zero_visual=False, uniform=False):
        if name == 'E1':
            return self.storage.batch(rows)
        device = self.text.device
        ids = torch.as_tensor(rows, device=device)
        if name == 'E0':
            return None, self.text[ids], None
        spatial = self.features[ids].float()
        if coverage_rows is not None:
            spatial[..., 0] = self.features[coverage_rows, ..., 0]
        if distance_rows is not None:
            spatial[..., 1] = self.features[distance_rows, ..., 1]
        if uniform:
            spatial[..., 0] = spatial.new_tensor(K_VALUES)[:, None] / 1536
        visual = None
        if name != 'E3':
            source = ids if visual_rows is None else visual_rows
            visual = self.storage.pooled[self.frames[source]]
            if zero_visual:
                visual = torch.zeros_like(visual)
        return visual, self.text[ids], spatial
