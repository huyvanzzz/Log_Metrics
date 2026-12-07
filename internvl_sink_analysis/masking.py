"""Per-layer independent visual sink / matched-random masking during generation."""
from collections import Counter
import functools
import torch
from .config import DEFAULT_FALLBACK_MIN_K, DEFAULT_MAX_SINK_RATIO, DEFAULT_TAU, SEED
from .sink_detection import compute_sink_scores, sample_matched_random, select_sink_tokens


def _apply_key_mask(attention_mask, masked_positions, q_len, kv_len, device, dtype):
    """Apply additive -inf bias to masked_positions[row] in a 4D attention mask."""
    min_val = torch.finfo(dtype).min
    bsz = len(masked_positions)

    if attention_mask is None:
        mask = torch.zeros((bsz, 1, q_len, kv_len), device=device, dtype=dtype)
        if q_len > 1:
            causal = torch.triu(torch.full((q_len, kv_len), min_val, device=device, dtype=dtype), diagonal=kv_len - q_len + 1)
            mask = mask + causal[None, None, :, :]
    elif attention_mask.ndim == 4:
        mask = attention_mask.clone()
    elif attention_mask.ndim == 2:
        # 2D [B, kv_len] boolean/0-1 mask -> 4D additive mask
        valid = attention_mask.bool()
        mask = torch.zeros((bsz, 1, q_len, kv_len), device=device, dtype=dtype)
        mask = mask.masked_fill(~valid[:, None, None, :], min_val)
        if q_len > 1:
            causal = torch.triu(torch.full((q_len, kv_len), min_val, device=device, dtype=dtype), diagonal=kv_len - q_len + 1)
            mask = mask + causal[None, None, :, :]
    else:
        raise ValueError(f"Unsupported attention_mask ndim={attention_mask.ndim}")

    for row, pos in enumerate(masked_positions):
        if pos.numel() > 0:
            mask[row, :, :, pos] = min_val
    return mask


class PerLayerSinkMasker:
    """Context manager that independently masks sink (or matched random) tokens per layer."""

    def __init__(
        self,
        model,
        rows,
        image_positions,
        sink_dims,
        *,
        mode="mask_sink",
        tau=DEFAULT_TAU,
        fallback_min_k=DEFAULT_FALLBACK_MIN_K,
        max_sink_ratio=DEFAULT_MAX_SINK_RATIO,
        seed=SEED,
        repeat=0,
    ):
        if mode not in ("baseline", "mask_sink", "mask_random"):
            raise ValueError(f"Unknown masking mode: {mode}")
        self.model = model
        self.rows = rows
        self.image_positions = image_positions
        self.sink_dims = sink_dims
        self.mode = mode
        self.tau = tau
        self.fallback_min_k = fallback_min_k
        self.max_sink_ratio = max_sink_ratio
        self.seed = seed
        self.repeat = repeat
        self._originals = {}
        self.active_masked_positions = {}
        self.mode_counts = Counter()
        self.masked_k_history = []

    def __enter__(self):
        if self.mode == "baseline":
            return self
        try:
            for idx, layer in enumerate(self.model.model.layers):
                attn = layer.attention
                orig_forward = attn.forward
                self._originals[idx] = (attn, orig_forward)

                @functools.wraps(orig_forward)
                def wrapped(hidden_states, *args, _idx=idx, _orig=orig_forward, **kwargs):
                    q_len = hidden_states.shape[1]
                    if q_len > 1:
                        self._select_for_layer(_idx, hidden_states)
                    masked_pos = self.active_masked_positions.get(_idx)
                    if masked_pos is not None:
                        past = kwargs.get("past_key_value")
                        if past is None:
                            past_len = 0
                        elif hasattr(past, "get_seq_length"):
                            past_len = past.get_seq_length(_idx)
                        elif isinstance(past, (tuple, list)) and len(past) >= 1 and torch.is_tensor(past[0]):
                            past_len = past[0].shape[-2]
                        else:
                            past_len = 0
                        kv_len = past_len + q_len
                        kwargs["attention_mask"] = _apply_key_mask(
                            kwargs.get("attention_mask"),
                            masked_pos,
                            q_len,
                            kv_len,
                            hidden_states.device,
                            hidden_states.dtype,
                        )
                    return _orig(hidden_states, *args, **kwargs)

                attn.forward = wrapped
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *args):
        for attn, orig_forward in self._originals.values():
            attn.forward = orig_forward
        self._originals.clear()
        self.active_masked_positions.clear()

    def _select_for_layer(self, layer_idx, hidden_states):
        dims = self.sink_dims[layer_idx]
        bsz = hidden_states.shape[0]
        selected = []
        for row_i in range(bsz):
            img_pos = torch.as_tensor(self.image_positions[row_i], dtype=torch.long, device=hidden_states.device)
            scores = compute_sink_scores(hidden_states[row_i, img_pos].detach().float(), dims).cpu().numpy()
            sink_local, sel_mode = select_sink_tokens(
                scores,
                tau=self.tau,
                fallback_min_k=self.fallback_min_k,
                max_ratio=self.max_sink_ratio,
            )
            self.mode_counts[sel_mode] += 1
            self.masked_k_history.append(len(sink_local))
            if self.mode == "mask_sink":
                chosen_local = sink_local
            else:
                chosen_local = sample_matched_random(
                    img_pos.numel(),
                    sink_local,
                    self.rows[row_i]["sample_id"],
                    layer_idx,
                    seed=self.seed,
                    repeat=self.repeat,
                )
            chosen_seq = img_pos[torch.as_tensor(chosen_local, dtype=torch.long, device=img_pos.device)]
            selected.append(chosen_seq)
        self.active_masked_positions[layer_idx] = selected
