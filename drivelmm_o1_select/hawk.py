"""HAWK (CVPR 2026): visual tokens scored by the text after the images with the query / key projections of LLM layer 0.

Follows the released Qwen2.5-VL code (github.com/peppery77/HAWK, src/hawk/pruning.py, Apache-2.0): input norm + Q / K of layer 0 without
RoPE, Q K^T / sqrt(d), mean over the text tokens, every head scaled to unit length, weighted sum over the heads, top-k over all cameras
together, kept in image order. Computed in the model dtype, as there. Text = everything between </img> and <|im_end|>: the line break, the
question and, for multiple choice, "Choose from ..." with the options. Head weights of this model: hawk_weights.py. Exactly `keep` tokens
(the code would round 10% of 1536 up to 154)."""
import math

import torch
from torch.nn import functional as F

from drivelmm_o1.files import read_json
from drivelmm_o1.remote.modeling_internlm2 import repeat_kv
from drivelmm_o1_prune.positions import positions


def load_weights(path, heads):
    weights = torch.tensor(read_json(path)['weights'], dtype=torch.float32)
    if weights.shape != (heads,) or not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()) or abs(float(weights.sum()) - 1) > 1e-4:
        raise ValueError(f'{path}: expected {heads} non-negative head weights that sum to 1')
    return weights


def project(layer, hidden):
    """[tokens, C] -> q, k [heads, tokens, d] of `layer`, before RoPE."""
    a = layer.attention
    packed = a.wqkv(layer.attention_norm(hidden)).view(len(hidden), a.num_key_value_heads, a.num_key_value_groups + 2, a.head_dim)
    q = packed[:, :, :a.num_key_value_groups].reshape(len(hidden), a.num_heads, a.head_dim).transpose(0, 1)
    return q, repeat_kv(packed[:, :, -2].transpose(0, 1)[None], a.num_key_value_groups)[0]


def head_scores(q, k):
    """[heads, visual]: mean score over the text tokens, unit length per head."""
    scores = (q @ k.transpose(1, 2) / math.sqrt(q.shape[-1])).mean(1)
    return F.normalize(scores, dim=-1).float()


@torch.inference_mode()
def select_questions(engine, source, samples, weights, keep):
    """[N, keep] visual ids in image order."""
    lm = engine.model.language_model
    layer, embed = lm.model.layers[0], lm.get_input_embeddings()
    weights = weights.to(engine.device)
    by_frame, chosen = {}, [None] * len(samples)
    for n, sample in enumerate(samples):
        by_frame.setdefault(sample['frame'], []).append(n)
    for rows in by_frame.values():
        entries = engine.encode_all([samples[n] for n in rows])
        features = source.visual(entries[:1])['visual_features'].reshape(engine.image_tokens, -1)
        k = project(layer, features)[1]
        for n, entry in zip(rows, entries):
            question = positions(entry, eos_id=engine.eos_id)['question_positions']
            text = torch.tensor(entry['ids'][question[0] - 1:question[-1] + 1], device=engine.device)      # with the line break after </img>
            scores = weights @ head_scores(project(layer, embed(text))[0], k)
            if not bool(torch.isfinite(scores).all()):
                raise FloatingPointError(f'{samples[n]["id"]}: non-finite scores')
            chosen[n] = scores.topk(keep).indices.sort().values.cpu()
    return torch.stack(chosen)
