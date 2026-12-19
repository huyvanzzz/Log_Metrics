"""SDPA replacement for InternLM2Attention.forward + per-layer attention export taken from the same prefill pass.

The vendored (checkpoint) model only has eager and flash-attn attention. `install()` keeps the eager class (so the model
still builds the same 4-D additive mask) and swaps its forward: identical q/k/v/RoPE/GQA math, attention by
F.scaled_dot_product_attention. While a `Capture` is armed, the prefill step also rebuilds the post-RoPE fp32 attention
probabilities of the chosen queries and keeps, per layer and per sample, the mean over heads of the weights on the image keys:

    last : the final prompt token as query
    mean : mean over every query after `</img>` (the whole question + assistant header)

Nothing is averaged across layers. Output arrays are [batch, layers, image_tokens] float32."""
import math

import torch
import torch.nn.functional as F

from .remote import modeling_internlm2 as internlm2


class Capture:
    """Armed for one `generate` call; filled during the prefill forward of every layer."""

    def __init__(self, num_layers, image_tokens):
        self.num_layers, self.image_tokens = num_layers, image_tokens
        self.armed = False

    def arm(self, text_start, image_index):
        """`text_start[b]`: first query row of the mean span (b-th sample, padded coordinates).
        `image_index[b]`: LongTensor [image_tokens] with the key positions of the image tokens."""
        batch = len(text_start)
        self.text_start = [int(t) for t in text_start]
        self.image_index = [torch.as_tensor(i, dtype=torch.long) for i in image_index]
        self.last = torch.full((batch, self.num_layers, self.image_tokens), float('nan'))
        self.mean = torch.full((batch, self.num_layers, self.image_tokens), float('nan'))
        self.armed = True

    def disarm(self):
        """Returns (last, mean); raises if any layer was never recorded."""
        self.armed = False
        for name in ('last', 'mean'):
            if bool(torch.isnan(getattr(self, name)).any()):
                raise RuntimeError(f'attention `{name}` was not recorded for every layer/sample')
        return self.last, self.mean

    @torch.no_grad()
    def record(self, layer, query, key, mask, scale):
        """query [B,H,Q,D] and key [B,Hkv,K,D] after RoPE; mask additive [B,1,Q,K] or None."""
        batch, heads, q_len, _ = query.shape
        groups = heads // key.shape[1]
        for b in range(batch):
            rows = slice(self.text_start[b], q_len)
            q = query[b, :, rows].float()                                     # [H, nq, D]
            k = key[b].float().repeat_interleave(groups, dim=0)               # [H, K, D]
            logits = torch.matmul(q, k.transpose(1, 2)) * scale              # [H, nq, K]
            if mask is not None:
                logits = logits + mask[b, 0, rows].float().unsqueeze(0)
            probs = torch.softmax(logits, dim=-1)
            index = self.image_index[b].to(probs.device)
            image = probs.index_select(-1, index)                            # [H, nq, image_tokens]
            self.last[b, layer] = image[:, -1].mean(0).cpu()
            self.mean[b, layer] = image.mean(1).mean(0).cpu()


def _forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
             output_attentions=False, use_cache=False, **kwargs):
    bsz, q_len, _ = hidden_states.size()
    qkv_states = self.wqkv(hidden_states)
    qkv_states = internlm2.rearrange(qkv_states, 'b q (h gs d) -> b q h gs d', gs=2 + self.num_key_value_groups, d=self.head_dim)
    query_states = qkv_states[..., : self.num_key_value_groups, :]
    query_states = internlm2.rearrange(query_states, 'b q h gs d -> b q (h gs) d')
    key_states = qkv_states[..., -2, :]
    value_states = qkv_states[..., -1, :]
    query_states = query_states.transpose(1, 2)
    key_states = key_states.transpose(1, 2)
    value_states = value_states.transpose(1, 2)

    kv_seq_len = key_states.shape[-2]
    if past_key_value is not None:
        kv_seq_len += past_key_value[0].shape[-2]
    cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
    query_states, key_states = internlm2.apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

    if past_key_value is not None:
        key_states = torch.cat([past_key_value[0], key_states], dim=2)
        value_states = torch.cat([past_key_value[1], value_states], dim=2)
    past_key_value = (key_states, value_states) if use_cache else None

    capture = getattr(self, '_capture', None)
    if capture is not None and capture.armed and q_len == key_states.shape[2] and q_len > 1:
        capture.record(self._layer_index, query_states, key_states, attention_mask, 1.0 / math.sqrt(self.head_dim))

    key_states = internlm2.repeat_kv(key_states, self.num_key_value_groups)
    value_states = internlm2.repeat_kv(value_states, self.num_key_value_groups)
    if getattr(self, '_unpadded', False) and q_len > 1 and q_len == key_states.shape[2]:
        # no padding in the batch: the mask is exactly "causal", so let SDPA build it (enables the flash kernel, no mask tensor read)
        attn_output = F.scaled_dot_product_attention(query_states, key_states, value_states, is_causal=True)
    elif getattr(self, '_unpadded', False) and q_len == 1:
        attn_output = F.scaled_dot_product_attention(query_states, key_states, value_states)        # one query sees every cached key
    else:
        attn_output = F.scaled_dot_product_attention(query_states, key_states, value_states, attn_mask=attention_mask)
    attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, self.hidden_size)
    return self.wo(attn_output), None, past_key_value


def install(language_model, capture=None):
    """Swap the attention forward of every layer of an InternLM2 model built with attn_implementation='eager'.
    Works on the peft-wrapped language model too. Returns the number of patched layers."""
    layers = _find_layers(language_model)
    for index, layer in enumerate(layers):
        attention = layer.attention
        if type(attention) is not internlm2.InternLM2Attention:
            raise TypeError(f'layer {index} uses {type(attention).__name__}; build the model with attn_implementation=eager')
        attention._layer_index = index
        attention._capture = capture
        attention.forward = _forward.__get__(attention, type(attention))
    return len(layers)


def set_unpadded(language_model, flag):
    """Tell every layer whether the batch being generated has no padding (all prompts equally long, e.g. batch size 1): then SDPA can use
    is_causal instead of the additive mask. Must be reset to False before a padded batch."""
    for layer in _find_layers(language_model):
        layer.attention._unpadded = bool(flag)


def _find_layers(language_model):
    module = language_model
    for name in ('base_model', 'model', 'model'):  # peft: PeftModel.base_model(LoraModel).model(InternLM2ForCausalLM).model(InternLM2Model)
        if hasattr(module, 'layers'):
            break
        module = getattr(module, name)
    if not hasattr(module, 'layers'):
        raise AttributeError('could not find .layers on the language model')
    return list(module.layers)
