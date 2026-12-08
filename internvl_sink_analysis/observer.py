"""Observers for massive-activation calibration, sink scores, attention weights and contributions."""
import importlib
import inspect
import numpy as np
import torch
from internvl_analysis.collector import _rows
from .sink_detection import compute_sink_scores, detect_sink_dimensions


class CalibrationObserver:
    """Collect per-layer hidden-state peak/median statistics at visual tokens."""

    def __init__(self, model, batch, image_positions, *, layer_ids=None):
        self.model = model
        self.mask = batch["attention_mask"].bool()
        self.images = _rows(image_positions, self.mask, "image positions")
        n_layers = len(model.model.layers)
        self.layers = tuple(range(n_layers)) if layer_ids is None else tuple(layer_ids)
        hidden_size = model.config.hidden_size
        self.max_abs = {idx: np.zeros(hidden_size, dtype=np.float64) for idx in self.layers}
        self.samples = {idx: [] for idx in self.layers}
        self.handles = []

    def __enter__(self):
        try:
            for idx in self.layers:
                layer = self.model.model.layers[idx]

                def hook(module, args, output, idx=idx):
                    hidden = output[0] if isinstance(output, tuple) else output
                    chunks = []
                    for row, pos in enumerate(self.images):
                        vals = hidden[row, pos].detach().abs().float().cpu().numpy()
                        chunks.append(vals)
                    stacked = np.concatenate(chunks, axis=0)
                    np.maximum(self.max_abs[idx], stacked.max(axis=0), out=self.max_abs[idx])
                    # Copy the strided slice so Python does not retain the full ~50 MB `stacked` buffer per layer.
                    step = max(1, stacked.shape[0] // 64)
                    self.samples[idx].append(np.array(stacked[::step], dtype=np.float16, copy=True))

                self.handles.append(layer.register_forward_hook(hook))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *args):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def finalize_sink_dims(self, *, top_dims=4, min_ratio=5.0):
        """Return {layer_idx: [dim_indices]} and per-layer peak stats."""
        dims = {}
        stats = {}
        for idx in self.layers:
            med = np.median(np.concatenate(self.samples[idx], axis=0), axis=0) if self.samples[idx] else np.zeros_like(self.max_abs[idx])
            selected = detect_sink_dimensions(self.max_abs[idx], med, top_dims=top_dims, min_ratio=min_ratio)
            dims[idx] = selected
            stats[idx] = dict(
                sink_dims=selected,
                sink_peaks=[float(self.max_abs[idx][d]) for d in selected],
                layer_median_peak=float(np.median(self.max_abs[idx])),
            )
        return dims, stats


class SinkMetricsObserver:
    """Capture last-prompt-token attention weights, sink-dim scores, and attention contributions."""

    def __init__(self, model, batch, queries, image_positions, sink_dims, *, layer_ids=None, visual_chunk=256):
        self.model = model
        self.mask = batch["attention_mask"].bool()
        self.images = _rows(image_positions, self.mask, "image positions")
        self.queries = _rows(queries, self.mask, "queries")
        if any(q.numel() != 1 for q in self.queries):
            raise ValueError("SinkMetricsObserver expects exactly 1 query position (last prompt token) per row")
        if len({p.numel() for p in self.images}) != 1:
            raise ValueError("visual token counts must match across batch")

        n_layers = len(model.model.layers)
        self.layers = tuple(range(n_layers)) if layer_ids is None else tuple(layer_ids)
        self.sink_dims = sink_dims
        self.visual_chunk = visual_chunk
        self.handles = []
        self.state = {}

        bsz = self.mask.shape[0]
        n_vis = self.images[0].numel()
        shape = (bsz, len(self.layers), n_vis)
        self.sink_scores = torch.zeros(shape, dtype=torch.float32)
        self.attn_weights = torch.zeros(shape, dtype=torch.float32)
        self.attn_contributions = torch.zeros(shape, dtype=torch.float32)

    def __enter__(self):
        try:
            for axis, index in enumerate(self.layers):
                layer = self.model.model.layers[index]
                attn = layer.attention

                def layer_hook(module, args, output, index=index, axis=axis):
                    hidden = output[0] if isinstance(output, tuple) else output
                    dims = self.sink_dims[index]
                    for row, pos in enumerate(self.images):
                        self.sink_scores[row, axis] = compute_sink_scores(hidden[row, pos].float(), dims).cpu()

                def pre_attn(module, args, kwargs, index=index):
                    bound = inspect.signature(module.forward).bind_partial(*args, **kwargs).arguments
                    self.state[index] = {name: bound.get(name) for name in ("position_ids", "past_key_value")}

                def qkv_hook(module, args, output, attn=attn, index=index, axis=axis):
                    self._capture_attn_and_contrib(attn, index, axis, output)

                self.handles.append(layer.register_forward_hook(layer_hook))
                self.handles.append(attn.register_forward_pre_hook(pre_attn, with_kwargs=True))
                self.handles.append(attn.wqkv.register_forward_hook(qkv_hook))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *args):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.state.clear()

    def _capture_attn_and_contrib(self, attn, index, axis, packed):
        state = self.state.pop(index)
        if state.get("past_key_value") is not None:
            raise ValueError("SinkMetricsObserver replay requires no KV cache")

        b, t, _ = packed.shape
        g, d, h = attn.num_key_value_groups, attn.head_dim, attn.num_key_value_heads
        n_heads = h * g
        packed_view = packed.view(b, t, h, g + 2, d)
        q = packed_view[..., :g, :].reshape(b, t, n_heads, d).transpose(1, 2)
        k = packed_view[..., -2, :].transpose(1, 2)
        v = packed_view[..., -1, :].transpose(1, 2)

        module = importlib.import_module(type(attn).__module__)
        positions = state.get("position_ids")
        if positions is None:
            positions = torch.arange(t, device=q.device)[None]
        seq_len = max(t, getattr(attn, "_rope_seq_len", attn.max_position_embeddings)) if hasattr(attn, "_native_forward") else t
        cos, sin = attn.rotary_emb(k, seq_len=seq_len)
        q, k = module.apply_rotary_pos_emb(q, k, cos, sin, positions)
        k = module.repeat_kv(k, g).float()
        v = module.repeat_kv(v, g).float()

        # wo.weight has shape [hidden_size, n_heads * d] -> [hidden_size, n_heads, d]
        wo_weight = attn.wo.weight.detach().float().view(-1, n_heads, d)
        key_indices = torch.arange(t, device=q.device)

        for row in range(b):
            q_pos = self.queries[row][0]
            img_pos = self.images[row]
            q_vec = q[row, :, q_pos : q_pos + 1].float()  # [H, 1, d]
            scores = (q_vec @ k[row].transpose(-2, -1)).squeeze(1) * (d ** -0.5)  # [H, t]
            allowed = self.mask[row] & (key_indices <= q_pos)
            scores = scores.masked_fill(~allowed[None, :], float("-inf"))
            probs = torch.softmax(scores, dim=-1)  # [H, t]

            img_probs = probs[:, img_pos]  # [H, V]
            self.attn_weights[row, axis] = img_probs.mean(dim=0).cpu()

            # Attention contribution: || sum_h alpha_{h, j} * (v_{h, j} @ W_{O, h}^T) ||_2
            # Chunked over V to keep peak VRAM small.
            v_img = v[row, :, img_pos, :]  # [H, V, d]
            n_vis = img_pos.numel()
            contrib = torch.empty(n_vis, dtype=torch.float32, device=q.device)
            for start in range(0, n_vis, self.visual_chunk):
                end = min(start + self.visual_chunk, n_vis)
                weighted_v = img_probs[:, start:end].unsqueeze(-1) * v_img[:, start:end, :]  # [H, C, d]
                projected = torch.einsum("hcd,ohd->co", weighted_v, wo_weight)  # [C, hidden_size]
                contrib[start:end] = projected.norm(dim=-1)
            self.attn_contributions[row, axis] = contrib.cpu()
