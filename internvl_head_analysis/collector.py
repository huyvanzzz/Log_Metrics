"""Isolated FP32 post-RoPE per-head attention collector for InternLM2 (no head averaging)."""
from __future__ import annotations

import importlib
import inspect
from typing import Dict, Optional, Sequence, Tuple


def _decoder_args(batch: dict) -> dict:
    values = {k: batch[k] for k in ('attention_mask', 'inputs_embeds') if k in batch}
    if 'inputs_embeds' not in values:
        values['input_ids'] = batch['input_ids']
    positions = batch.get('position_ids', batch.get('prompt_positions'))
    if positions is not None:
        values['position_ids'] = positions
    return dict(**values, use_cache=False, output_attentions=False, return_dict=True)


def _validate_rows(rows: Sequence[Sequence[int]], mask, name: str):
    import torch

    if len(rows) != mask.shape[0]:
        raise ValueError(f'{name} batch mismatch')
    result = []
    for i, positions in enumerate(rows):
        p = torch.as_tensor(list(positions), dtype=torch.long, device=mask.device).reshape(-1)
        if p.numel() and ((p < 0).any() or (p >= mask.shape[1]).any()):
            raise ValueError(f'{name} outside sequence')
        if p.numel() and not mask[i, p].all():
            raise ValueError(f'{name} selects padding')
        if p.unique().numel() != p.numel():
            raise ValueError(f'{name} contains duplicate positions')
        result.append(p)
    return result


class PerHeadAttentionObserver:
    """Context manager extracting exact FP32 per-head visual attention [B, L, H, V] for Q, P_last, P_mean."""

    def __init__(
        self,
        model,
        batch: dict,
        *,
        image_positions: Sequence[Sequence[int]],
        prior_positions: Sequence[Sequence[int]],
        last_positions: Sequence[Sequence[int]],
        posterior_positions: Sequence[Sequence[int]],
        layer_ids: Optional[Sequence[int]] = None,
        query_chunk_size: int = 16,
        rotary_ops: Optional[Tuple] = None,
    ):
        import torch

        if query_chunk_size < 1:
            raise ValueError('query_chunk_size must be positive')
        self.model = model
        self.llm = model.language_model.model if hasattr(model, 'language_model') else model.model
        self.batch = batch
        self.mask = batch['attention_mask'].bool()
        self.images = _validate_rows(image_positions, self.mask, 'image_positions')
        if len({p.numel() for p in self.images}) != 1:
            raise ValueError('visual token counts must match across batch')
        self.num_visual = self.images[0].numel()

        total_layers = len(self.llm.layers)
        self.layers = tuple(range(total_layers)) if layer_ids is None else tuple(int(i) for i in layer_ids)
        if len(set(self.layers)) != len(self.layers) or any(i < 0 or i >= total_layers for i in self.layers):
            raise ValueError('invalid layer_ids')

        self.queries = {
            'Q': _validate_rows(prior_positions, self.mask, 'prior_positions'),
            'P_last': _validate_rows(last_positions, self.mask, 'last_positions'),
            'P_mean': _validate_rows(posterior_positions, self.mask, 'posterior_positions'),
        }
        self.chunk = int(query_chunk_size)
        self.rotary_ops = rotary_ops
        self.handles = []
        self.state: Dict[int, dict] = {}
        self.seen = set()

        first_attn = self.llm.layers[self.layers[0]].attention
        self.num_heads = int(first_attn.num_key_value_heads * first_attn.num_key_value_groups)
        shape = (self.mask.shape[0], len(self.layers), self.num_heads, self.num_visual)
        self.results = {name: torch.zeros(shape, dtype=torch.float32) for name in self.queries}

    def __enter__(self):
        try:
            for axis, index in enumerate(self.layers):
                attn = self.llm.layers[index].attention

                def pre(module, args, kwargs, index=index):
                    bound = inspect.signature(module.forward).bind_partial(*args, **kwargs).arguments
                    self.state[index] = {name: bound.get(name) for name in ('position_ids', 'past_key_value')}

                def projected(module, args, output, attn=attn, index=index, axis=axis):
                    self._capture(attn, index, axis, output)

                self.handles.append(attn.register_forward_pre_hook(pre, with_kwargs=True))
                self.handles.append(attn.wqkv.register_forward_hook(projected))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.state.clear()

    def _capture(self, attn, index: int, axis: int, packed):
        import torch

        state = self.state.pop(index)
        if state.get('past_key_value') is not None:
            raise ValueError('PerHeadAttentionObserver requires no KV cache')

        b, t, _ = packed.shape
        g = int(attn.num_key_value_groups)
        d = int(attn.head_dim)
        h_kv = int(attn.num_key_value_heads)
        h_q = h_kv * g

        packed = packed.view(b, t, h_kv, g + 2, d)
        q = packed[..., :g, :].reshape(b, t, h_q, d).transpose(1, 2)
        k = packed[..., -2, :].transpose(1, 2)

        if self.rotary_ops is not None:
            apply_rotary, repeat_kv = self.rotary_ops
        else:
            mod = importlib.import_module(type(attn).__module__)
            apply_rotary = mod.apply_rotary_pos_emb
            repeat_kv = mod.repeat_kv

        positions = state.get('position_ids')
        if positions is None:
            positions = torch.arange(t, device=q.device)[None]
        seq_len = max(t, getattr(attn, '_rope_seq_len', attn.max_position_embeddings)) if hasattr(attn, '_native_forward') else t
        cos, sin = attn.rotary_emb(k, seq_len=seq_len)
        q, k = apply_rotary(q, k, cos, sin, positions)
        k_full = repeat_kv(k, g).float()
        key_indices = torch.arange(t, device=q.device)
        scale = d ** -0.5

        layer_out = {
            name: torch.zeros((b, h_q, self.num_visual), dtype=torch.float32, device=q.device)
            for name in self.queries
        }

        for row in range(b):
            image_idx = self.images[row]
            q_row = q[row].float()
            k_row_t = k_full[row].transpose(-2, -1)
            mask_row = self.mask[row]

            for name, q_rows in self.queries.items():
                selected = q_rows[row]
                if selected.numel() == 0:
                    continue
                total = torch.zeros((h_q, self.num_visual), dtype=torch.float32, device=q.device)
                for start in range(0, selected.numel(), self.chunk):
                    qp = selected[start:start + self.chunk]
                    scores = (q_row[:, qp] @ k_row_t) * scale  # [H, chunk, T]
                    allowed = mask_row[None, :] & (key_indices[None, :] <= qp[:, None])
                    probs = scores.masked_fill(~allowed[None], float('-inf')).softmax(dim=-1)
                    total += probs[:, :, image_idx].sum(dim=1)  # [H, V]
                layer_out[name][row] = total / float(selected.numel())

        for name, val in layer_out.items():
            self.results[name][:, axis] = val.cpu()
        self.seen.add(index)

    def output(self) -> Dict[str, object]:
        import torch

        if self.seen != set(self.layers):
            raise RuntimeError('not all requested attention layers executed')
        for name, val in self.results.items():
            if not torch.isfinite(val).all() or (val < 0).any() or (val.sum(-1) > 1.0001).any():
                raise ValueError(f'invalid reconstructed per-head attention for {name}')
        return {**self.results, 'layer_ids': list(self.layers)}


def collect_per_head_attention(
    model,
    batch: dict,
    *,
    image_positions: Sequence[Sequence[int]],
    prior_positions: Sequence[Sequence[int]],
    last_positions: Sequence[Sequence[int]],
    posterior_positions: Sequence[Sequence[int]],
    layer_ids: Optional[Sequence[int]] = None,
    query_chunk_size: int = 16,
    rotary_ops: Optional[Tuple] = None,
) -> Dict[str, object]:
    """Run one prefill forward pass and return exact FP32 [B, L, H, V] visual attention for Q, P_last, P_mean."""
    import torch

    llm = model.language_model.model if hasattr(model, 'language_model') else model.model
    with torch.inference_mode():
        with PerHeadAttentionObserver(
            model,
            batch,
            image_positions=image_positions,
            prior_positions=prior_positions,
            last_positions=last_positions,
            posterior_positions=posterior_positions,
            layer_ids=layer_ids,
            query_chunk_size=query_chunk_size,
            rotary_ops=rotary_ops,
        ) as observer:
            llm(**_decoder_args(batch))
    return observer.output()
