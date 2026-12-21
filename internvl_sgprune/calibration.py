"""SGPrune Algorithm 1 (offline): calibration rows, per-head layer attention, subspace statistics.

Adaptation notes: attention is rebuilt at one decoder layer from the real (LoRA-merged)
projections exactly like ``internvl_analysis.collector.AttentionObserver`` but WITHOUT
averaging over heads, because Eq. (4) ranks heads. Features are the post-projector
``(6, 256, 2048)`` tokens (the paper collects pre-projector tokens).
"""
import importlib
import json

import numpy as np
import torch

from .config import CAMERAS, IMG_CONTEXT_ID, PI_FLOOR, SEED, VISUAL_TOKENS
from .rope_bias import PiTracker, correct_attention, pi_for, rope_pi_table
from .subspace import StreamingPCA, score_visual_tokens, select_text_tokens


# ----------------------------------------------------------------------------- rows

def select_calibration_rows(train_rows, calib_pairs, seed=SEED, frame_key_fn=None):
    """Deterministic frame-first sampling of distinct (frame, question) pairs from the train split.

    Pass 1 takes one row from every frame (in a seeded random frame order); pass 2 takes a
    second distinct question from each frame that has one; and so on until ``calib_pairs``.
    Returns indices into ``train_rows``.
    """
    if frame_key_fn is None:
        from internvl_benchmark.cache import frame_key as frame_key_fn
    by_frame = {}
    seen = set()
    for index, row in enumerate(train_rows):
        if row.get('split', 'train') != 'train':
            raise ValueError('Calibration rows must come from the train split only')
        key = frame_key_fn(row['camera_paths'])
        if (key, row['question']) in seen:
            continue
        seen.add((key, row['question']))
        by_frame.setdefault(key, []).append(index)
    if calib_pairs > len(seen):
        raise ValueError(f'Only {len(seen)} distinct (frame, question) pairs; cannot select {calib_pairs}')
    rng = np.random.default_rng(seed)
    keys = sorted(by_frame)
    order = [keys[i] for i in rng.permutation(len(keys))]
    shuffled = {k: [by_frame[k][i] for i in rng.permutation(len(by_frame[k]))] for k in order}
    chosen, depth = [], 0
    while len(chosen) < calib_pairs:
        progressed = False
        for key in order:
            if depth < len(shuffled[key]):
                chosen.append(shuffled[key][depth])
                progressed = True
                if len(chosen) == calib_pairs:
                    break
        if not progressed:
            break
        depth += 1
    return chosen


def tokenize_selected(rows, indices, tokenizer, render, cache_index):
    """Native prompt ids, image positions and cache feature index for the selected train rows."""
    from internvl_benchmark.cache import CAMERAS as CAMERA_NAMES, frame_key
    result = []
    for i in indices:
        row = rows[i]
        if set(row['camera_paths']) != set(CAMERA_NAMES):
            raise ValueError('Missing canonical cameras')
        key = frame_key(row['camera_paths'])
        if key not in cache_index:
            raise ValueError('Train frame missing from the projected cache')
        ids = list(map(int, tokenizer(render(row['question']), add_special_tokens=True, truncation=False)['input_ids']))
        positions = [j for j, value in enumerate(ids) if value == IMG_CONTEXT_ID]
        if len(positions) != VISUAL_TOKENS or not ids or positions[-1] == len(ids) - 1:
            raise ValueError('Native image/query positions invalid')
        result.append(dict(row, source_index=int(i), input_ids=ids, image_positions=positions,
                           feature_key=key, feature_index=int(cache_index[key]), prompt_length=len(ids)))
    return result


# ----------------------------------------------------------------------------- attention

class _StopForward(Exception):
    """Raised right after the target layer so layers above it never run."""


class PerHeadObserver:
    """Per-head text-to-vision attention at one layer, RoPE-corrected (Eq. 3), then Eq. 4-6.

    ``images[r]`` / ``queries[r]`` are PHYSICAL (padded) sequence indices of the visual tokens and
    of the retained text tokens R of row ``r``.
    """

    def __init__(self, model, layer, images, queries, attention_mask, position_ids, *, top_heads, top_m, cameras=CAMERAS,
                 floor=PI_FLOOR, keep_attention=False):
        self.model, self.layer = model, int(layer)
        self.attn = model.model.layers[self.layer].attention
        self.mask = attention_mask.bool()
        self.positions = position_ids
        self.images = [torch.as_tensor(p, dtype=torch.long) for p in images]
        self.queries = [torch.as_tensor(p, dtype=torch.long) for p in queries]
        if len(self.images) != self.mask.shape[0] or len(self.queries) != self.mask.shape[0]:
            raise ValueError('images/queries must match the batch')
        for rows in (self.images, self.queries):
            for r, p in enumerate(rows):
                if p.numel() == 0 or int(p.max()) >= self.mask.shape[1] or not bool(self.mask[r, p].all()):
                    raise ValueError('positions must be non-empty, in range and not padding')
        self.top_heads, self.top_m, self.cameras = int(top_heads), int(top_m), int(cameras)
        self.floor, self.keep = float(floor), bool(keep_attention)
        self.table = rope_pi_table(self.attn, int(self.positions.max()))
        self.tracker = PiTracker(floor)
        self.results, self.handle = [], None

    def __enter__(self):
        self.handle = self.attn.wqkv.register_forward_hook(self._capture)
        return self

    def __exit__(self, *args):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

    def run(self, args):
        try:
            self.model.model(**args, use_cache=False, return_dict=True)
        except _StopForward:
            pass
        self.require_complete()

    def require_complete(self):
        if len(self.results) != self.mask.shape[0]:
            raise RuntimeError('Target layer did not execute; no attention was captured')

    @torch.no_grad()
    def _capture(self, module, args, packed):
        attn = self.attn
        b, t, _ = packed.shape
        g, d, h = attn.num_key_value_groups, attn.head_dim, attn.num_key_value_heads
        packed = packed.view(b, t, h, g + 2, d)
        q = packed[..., :g, :].reshape(b, t, h * g, d).transpose(1, 2)
        k = packed[..., -2, :].transpose(1, 2)
        modeling = importlib.import_module(type(attn).__module__)
        positions = self.positions.to(q.device) if self.positions is not None else torch.arange(t, device=q.device)[None]
        seq_len = max(t, getattr(attn, '_rope_seq_len', attn.max_position_embeddings)) if hasattr(attn, '_native_forward') else t
        cos, sin = attn.rotary_emb(k, seq_len=seq_len)
        q, k = modeling.apply_rotary_pos_emb(q, k, cos, sin, positions)
        k = modeling.repeat_kv(k, g).float()
        keys = torch.arange(t, device=q.device)
        out = []
        for row in range(b):
            qpos = self.queries[row].to(q.device)
            ipos = self.images[row].to(q.device)
            scores = (q[row][:, qpos].float() @ k[row].transpose(-2, -1)) * (d ** -0.5)
            allowed = self.mask[row].to(q.device)[None, :] & (keys[None, :] <= qpos[:, None])
            probs = scores.masked_fill(~allowed[None], float('-inf')).softmax(-1)
            raw = probs[:, :, ipos]                                            # [H, |R|, |P|] per head
            pi = pi_for(self.table, positions[row][qpos].cpu(), positions[row][ipos].cpu()).to(raw.device)
            self.tracker.update(pi)
            corrected = correct_attention(raw, pi[None], self.floor)
            picked = score_visual_tokens(corrected, top_heads=self.top_heads, top_m=self.top_m, cameras=self.cameras)
            item = dict(heads=picked['heads'].cpu(), indices=picked['indices'].cpu())
            if self.keep:
                item['corrected'] = corrected.cpu()
            out.append(item)
        self.results = out
        raise _StopForward


class Calibrator:
    """Algorithm 1 steps 4-24 for batches of rows; accumulates PCA statistics."""

    def __init__(self, model, *, layer, top_heads, top_m, cameras, pca, floor=PI_FLOOR):
        self.model, self.layer = model, layer
        self.top_heads, self.top_m, self.cameras = top_heads, top_m, cameras
        self.pca, self.floor = pca, floor
        self.tracker = PiTracker(floor)
        heads = model.model.layers[layer].attention.num_heads
        self.stats = dict(rows=0, candidates=0, retained=0, fallbacks=0, head_hist=[0] * heads, max_delta=0)

    @torch.no_grad()
    def process(self, rows, projected):
        from internvl_benchmark.adapter import fuse_and_compact
        fused = fuse_and_compact(self.model, rows, projected, topk=False)
        width = fused['input_ids'].shape[1]
        device = fused['input_ids'].device
        embed = self.model.get_input_embeddings()
        features, images, queries, kept = [], [], [], []
        for i, row in enumerate(rows):
            offset = width - len(row['input_ids'])
            candidates = torch.tensor([offset + p for p in row['question_positions']], dtype=torch.long, device=device)
            z = torch.as_tensor(np.asarray(projected[i]), device=device).reshape(-1, projected[i].shape[-1]).float()
            t = embed(fused['input_ids'][i, candidates])
            keep, _, fallback = select_text_tokens(z, t)
            keep = keep.to(device)
            features.append(z)
            images.append([offset + p for p in row['image_positions']])
            queries.append(candidates[keep].tolist())
            kept.append((len(candidates), int(keep.numel()), fallback))
        args = dict(inputs_embeds=fused['inputs_embeds'], attention_mask=fused['attention_mask'],
                    position_ids=fused['prompt_positions'])
        with PerHeadObserver(self.model, self.layer, images, queries, fused['attention_mask'], fused['prompt_positions'],
                             top_heads=self.top_heads, top_m=self.top_m, cameras=self.cameras, floor=self.floor) as observer:
            observer.run(args)
        self.tracker.merge(observer.tracker)
        self.stats['max_delta'] = max(self.stats['max_delta'], int(fused['prompt_positions'].max()))
        chosen = [[] for _ in range(self.cameras)]
        for z, result, (n_c, n_r, fallback) in zip(features, observer.results, kept):
            self.stats['rows'] += 1
            self.stats['candidates'] += n_c
            self.stats['retained'] += n_r
            self.stats['fallbacks'] += int(fallback)
            for head in result['heads'].tolist():
                self.stats['head_hist'][head] += 1
            for camera in range(self.cameras):
                chosen[camera].append(z[result['indices'][camera].to(z.device)])
        for camera in range(self.cameras):
            self.pca.update(camera, torch.cat(chosen[camera]).double().cpu().numpy())


# ----------------------------------------------------------------------------- shards

def merge_shards(paths, subspace_dim):
    """Merge per-GPU sufficient statistics exactly and finalize the subspaces."""
    total, stats, tracker = None, None, None
    for path in paths:
        pca = StreamingPCA.load(path)
        with np.load(path, allow_pickle=False) as data:
            shard = json.loads(str(data['extra_stats_json']))
        total = pca if total is None else total.merge(pca)
        part = PiTracker.from_dict(shard['tracker'])
        tracker = part if tracker is None else tracker.merge(part)
        if stats is None:
            stats = {k: v for k, v in shard.items() if k != 'tracker'}
            stats['head_hist'] = list(shard['head_hist'])
        else:
            for key in ('rows', 'candidates', 'retained', 'fallbacks'):
                stats[key] += shard[key]
            stats['head_hist'] = [a + b for a, b in zip(stats['head_hist'], shard['head_hist'])]
            stats['seconds'] = max(stats['seconds'], shard['seconds'])
            stats['max_delta'] = max(stats.get('max_delta', 0), shard.get('max_delta', 0))
    return dict(basis=total.finalize(subspace_dim), stats=stats, tracker=tracker, counts=total.count.tolist())

