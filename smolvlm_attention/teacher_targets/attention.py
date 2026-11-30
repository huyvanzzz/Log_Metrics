"""Last-prompt-query teacher targets; zero-based index 22 is layer 23.

Only prefix decoder blocks execute. At the target block we evaluate its input
normalization and Q/K projections, without V, FFN, later blocks, or LM head.
"""
import math

import spacy
import torch
from transformers.models.llama.modeling_llama import rotate_half, repeat_kv

from smolvlm_attention.collector import _prepare
from smolvlm_inference.decoder import _mask

GIFT_POS_TAGS = {'NOUN', 'PROPN', 'VERB', 'ADJ', 'ADV'}
_NLP = None
_POS_CACHE = {}


def _get_nlp():
    global _NLP
    if _NLP is None:
        _NLP = spacy.load('en_core_web_sm', disable=['ner', 'parser', 'lemmatizer'])
    return _NLP


def _pos_query_columns(model, batch, images, last):
    """Select GIFT POS-tagged question token columns [B, Q] and mask [B, Q]."""
    tokenizer = model.processor.tokenizer
    ids = batch['input_ids']
    eou_id = tokenizer.convert_tokens_to_ids('<end_of_utterance>')
    if eou_id == tokenizer.unk_token_id:
        eou_id = None
    per_row = []
    for i in range(ids.shape[0]):
        start = int(images[i].max().item()) + 1
        end = int(last[i].item()) + 1
        row_ids = ids[i, start:end].tolist()
        if eou_id is not None and eou_id in row_ids:
            row_ids = row_ids[:row_ids.index(eou_id)]
        cache_key = tuple(row_ids)
        if cache_key not in _POS_CACHE:
            if not row_ids:
                _POS_CACHE[cache_key] = []
            else:
                q_text = tokenizer.decode(row_ids, skip_special_tokens=False)
                doc = _get_nlp()(q_text)
                kept_spans = [(tok.idx, tok.idx + len(tok.text))
                              for tok in doc if tok.pos_ in GIFT_POS_TAGS]
                enc = tokenizer(q_text, add_special_tokens=False, return_offsets_mapping=True)
                rel = []
                if kept_spans and 'offset_mapping' in enc and len(enc['input_ids']) == len(row_ids):
                    for pos, (s, e) in enumerate(enc['offset_mapping']):
                        if s < e and any(not (e <= ks or s >= ke) for ks, ke in kept_spans):
                            rel.append(pos)
                else:
                    kept_words = {tok.text.lower() for tok in doc if tok.pos_ in GIFT_POS_TAGS}
                    for pos, tid in enumerate(row_ids):
                        if tokenizer.decode([tid]).strip().lower() in kept_words:
                            rel.append(pos)
                _POS_CACHE[cache_key] = rel
        rel = _POS_CACHE[cache_key]
        cols = [start + p for p in rel] if rel else [int(last[i].item())]
        per_row.append(cols)
    max_q = max(len(c) for c in per_row)
    device = last.device
    q_cols = torch.zeros((ids.shape[0], max_q), dtype=torch.long, device=device)
    q_mask = torch.zeros((ids.shape[0], max_q), dtype=torch.bool, device=device)
    for i, cols in enumerate(per_row):
        q_cols[i, :len(cols)] = torch.tensor(cols, dtype=torch.long, device=device)
        q_mask[i, :len(cols)] = True
    return q_cols, q_mask


def _finite(name, value):
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError(f'{name} contains NaN/Inf')


def normalized_visual_log_probs(logits, valid, image_positions):
    """All-key softmax, mean heads, then visual normalization, in log space.

    ``logits`` is [B,H,T], ``valid`` [B,T], positions [B,V]. FP64 is
    preserved for independent numeric tests; production inputs are FP32.
    """
    if logits.ndim != 3 or valid.shape != (logits.shape[0], logits.shape[2]):
        raise ValueError('logits/valid must be [B,H,T] and [B,T]')
    if logits.dtype not in (torch.float32, torch.float64):
        raise ValueError('teacher score computation requires FP32 or FP64')
    if image_positions.ndim != 2 or image_positions.shape[0] != logits.shape[0] or not image_positions.shape[1]:
        raise ValueError('image_positions must be nonempty [B,V]')
    if not bool(((valid == 0) | (valid == 1)).all()) or not bool(valid.bool().any(-1).all()):
        raise ValueError('each row requires binary valid keys')
    if bool((image_positions < 0).any()) or bool((image_positions >= logits.shape[-1]).any()):
        raise ValueError('visual positions outside context')
    if not bool(valid.bool().gather(1, image_positions).all()):
        raise ValueError('visual positions must be valid keys')
    _finite('attention logits', logits)
    masked = logits.masked_fill(~valid[:, None].bool(), -torch.inf)
    log_attention = masked - masked.logsumexp(-1, keepdim=True)
    visual = log_attention.gather(2, image_positions[:, None].expand(-1, logits.shape[1], -1))
    mean_log = visual.logsumexp(1) - math.log(logits.shape[1])
    result = mean_log - mean_log.logsumexp(-1, keepdim=True)
    _finite('teacher log probabilities', result)
    return result


@torch.inference_mode()
def collect_teacher_log_scores(model, batch, layer_index=22):
    """Return FP32 CPU [B,V] log probabilities using the target layer's Q/K."""
    layers = model.native.model.text_model.layers
    if type(layer_index) is not int or not 0 <= layer_index < len(layers):
        raise ValueError('layer_index must identify an existing zero-based decoder block')
    text, hidden, mask, positions, last, images = _prepare(model, batch)
    _finite('fused inputs', hidden)
    causal_mask = _mask(mask.bool(), hidden.shape[1], dtype=hidden.dtype)
    cache_positions = torch.arange(hidden.shape[1], device=hidden.device)
    rotary = text.rotary_emb(hidden, positions)
    for layer in layers[:layer_index]:
        hidden = layer(hidden, attention_mask=causal_mask, position_ids=positions,
                       past_key_value=None, use_cache=False, output_attentions=False,
                       cache_position=cache_positions, position_embeddings=rotary)[0]
    _finite('target layer input', hidden)
    target = layers[layer_index]
    normalized = target.input_layernorm(hidden)
    q_cols, q_mask = _pos_query_columns(model, batch, images, last)
    attention = target.self_attn
    q_norm = normalized.gather(1, q_cols[..., None].expand(-1, -1, normalized.shape[-1]))
    query = attention.q_proj(q_norm).view(
        hidden.shape[0], q_cols.shape[1], attention.num_heads, attention.head_dim).transpose(1, 2)
    keys = attention.k_proj(normalized).view(
        hidden.shape[0], hidden.shape[1], attention.num_key_value_heads, attention.head_dim).transpose(1, 2)
    _finite('target Q', query)
    _finite('target K', keys)
    cos, sin = rotary
    q_cos = cos.gather(1, q_cols[..., None].expand(-1, -1, cos.shape[-1]))[:, None]
    q_sin = sin.gather(1, q_cols[..., None].expand(-1, -1, sin.shape[-1]))[:, None]
    query = query * q_cos + rotate_half(query) * q_sin
    keys = keys * cos[:, None] + rotate_half(keys) * sin[:, None]
    keys = repeat_kv(keys, attention.num_key_value_groups)
    logits = (query @ keys.transpose(-2, -1)) / math.sqrt(attention.head_dim)
    _finite('attention logits', logits)
    t_idx = torch.arange(hidden.shape[1], device=hidden.device)[None, None, :]
    causal_valid = mask.bool()[:, None, :] & (t_idx <= q_cols[:, :, None])
    masked = logits.masked_fill(~causal_valid[:, None, :, :], -torch.inf)
    log_attention = masked - masked.logsumexp(-1, keepdim=True)
    visual = log_attention.gather(3, images[:, None, None, :].expand(-1, attention.num_heads, q_cols.shape[1], -1))
    mean_head_log = visual.logsumexp(1) - math.log(attention.num_heads)
    per_query_visual = mean_head_log - mean_head_log.logsumexp(-1, keepdim=True)
    per_query_visual = per_query_visual.masked_fill(~q_mask[..., None], -torch.inf)
    mean_query = per_query_visual.logsumexp(1) - q_mask.sum(1).to(per_query_visual.dtype).log().unsqueeze(-1)
    result = mean_query - mean_query.logsumexp(-1, keepdim=True)
    _finite('teacher log probabilities', result)
    if not bool(torch.allclose(result.logsumexp(-1), torch.zeros_like(result[:, 0]), atol=2e-5, rtol=0)):
        raise FloatingPointError('teacher log probabilities are not normalized')
    return result.float().cpu()
