"""HAWK head weights for DriveLMM-o1 (the authors released them for Qwen2.5-VL only).

For every calibration question of the TRAIN split the reference answer is scored 1 + heads times: as it is, and with the image tokens
hidden from one attention head (their key columns masked for every query of that head): of layer 0 only (`blind_layers='first'`), or the
head with the same number in every layer ('all'); the paper does not say which of the two it does. Importance of a head = rise of the
loss (mean over the tokens of the whole reference answer, reasoning included). Eq. 3 of the paper turns the mean rises of one question
type into weights (minus the minimum, divided by the sum); the weights of the types are averaged.
The paper measures the drop of benchmark scores; the loss on reference answers is our choice."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import random
import time
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

from drivelmm_o1 import attention
from drivelmm_o1.files import read_json, write_json
from drivelmm_o1.images import load_pixel_values
from drivelmm_o1.monitor import measured
from drivelmm_o1.prompt import build_query, build_question
from drivelmm_o1.remote import modeling_internlm2 as internlm2
from drivelmm_o1_prune.runner import _append, _read_jsonl, ids_digest

CALIBRATION = Path(__file__).resolve().parent / 'data' / 'hawk_calibration.json'
PER_TYPE, SEED = 150, 0
CHUNK = 11                    # variants per forward: 33 = 3 x 11
BLIND = {'first': 'one head of layer 0, image keys, every query', 'all': 'the head with the same number in every layer, image keys, every query'}


def _split(idx):
    frame, _, qtype = idx.rpartition('_')
    return frame, int(qtype)


# ------------------------------------------------------------------ questions

def sample_questions(records, per_type=PER_TYPE, seed=SEED):
    """`per_type` ids of every question type, every id from another frame, only answers that reach a final answer. The rarest type
    chooses first. Order: one id of each type in turn, so that any prefix covers the types evenly."""
    pools = {}
    for record in records:
        if 'Final Answer' in record['answer']:
            pools.setdefault(_split(record['idx'])[1], []).append(record['idx'])
    rng, used, chosen = random.Random(seed), set(), {}
    for qtype in sorted(pools, key=lambda t: (len(pools[t]), t)):
        pool, chosen[qtype] = sorted(pools[qtype]), []
        rng.shuffle(pool)
        for idx in pool:
            if len(chosen[qtype]) < per_type and _split(idx)[0] not in used:
                chosen[qtype].append(idx)
                used.add(_split(idx)[0])
        if len(chosen[qtype]) < per_type:
            raise ValueError(f'type {qtype}: only {len(chosen[qtype])} questions on unused frames, {per_type} needed')
    return [chosen[t][i] for i in range(per_type) for t in sorted(chosen)]


def load_samples(train_json, ids):
    """The questions `ids` of DriveLMMo1_TRAIN.json, shaped like drivelmm_o1.data.load_samples()."""
    records = {r['idx']: r for r in read_json(train_json)}
    missing = [i for i in ids if i not in records]
    if missing:
        raise ValueError(f'{len(missing)} calibration questions are not in {train_json}, e.g. {missing[0]}')
    return [dict(id=i, images=records[i]['image'], question=records[i]['question'].strip(), answer=records[i]['answer'].strip(),
                 frame=_split(i)[0], qtype=_split(i)[1]) for i in ids]


class ZipImages:
    """Camera images read straight from a zip, found by file name (the zip is never unpacked)."""

    def __init__(self, path):
        self.zip = zipfile.ZipFile(path)
        self.names = {n.rsplit('/', 1)[-1]: n for n in self.zip.namelist()}

    def check(self, samples):
        missing = [p for s in samples for p in s['images'] if p.rsplit('/', 1)[-1] not in self.names]
        if missing:
            raise FileNotFoundError(f'{len(missing)} images are not in the zip, e.g. {missing[0]}')

    def pixels(self, sample, size):
        return load_pixel_values([io.BytesIO(self.zip.read(self.names[p.rsplit('/', 1)[-1]])) for p in sample['images']], size)


# ------------------------------------------------------------------ losses

def build_input(engine, sample, features):
    """Prompt + text of the reference answer (without the closing <|im_end|>) as embeddings. `start`: index of the first answer token;
    `image`: [first, last + 1) visual token; `answer`: the answer token ids."""
    query, _ = build_query(build_question(sample), num_patches=engine.views, num_image_token=engine.tokens_per_view)
    entry = engine.encode(sample)
    prompt, ids = entry['ids'], engine.tokenizer(query + sample['answer'])['input_ids']
    if ids[:len(prompt)] != prompt or len(ids) == len(prompt):
        raise ValueError(f'{sample["id"]}: the answer changes the tokens of the prompt')
    embed = engine.model.language_model.get_input_embeddings()
    ids = torch.tensor(ids, device=engine.device)
    hidden = embed(ids).clone()
    first, last = entry['span']['image_start'], entry['span']['image_end']
    hidden[first:last] = features.to(device=hidden.device, dtype=hidden.dtype)
    return dict(hidden=hidden[None], image=(first, last), start=len(prompt), answer=ids[len(prompt):])


def _project(attn, hidden, image):
    """q, k, v [n, heads, T, d] after RoPE; masks [T, T]: causal, and causal without the image columns."""
    b, t, _ = hidden.shape
    groups, d, kv = attn.num_key_value_groups, attn.head_dim, attn.num_key_value_heads
    packed = attn.wqkv(hidden).view(b, t, kv, groups + 2, d)
    q = packed[..., :groups, :].reshape(b, t, kv * groups, d).transpose(1, 2)
    k, v = packed[..., -2, :].transpose(1, 2), packed[..., -1, :].transpose(1, 2)
    cos, sin = attn.rotary_emb(v, seq_len=t)
    q, k = internlm2.apply_rotary_pos_emb(q, k, cos, sin, torch.arange(t, device=hidden.device)[None])
    k, v = internlm2.repeat_kv(k, groups), internlm2.repeat_kv(v, groups)
    seen = torch.ones(t, t, dtype=torch.bool, device=hidden.device).tril()
    blind = seen.clone()
    blind[:, image[0]:image[1]] = False
    return q, k, v, seen[None, None], blind[None, None]


def _first_attention(attn, hidden, image):
    """Output per head of layer 0 [1, heads, T, d] with every token visible, and with the image columns hidden."""
    q, k, v, seen, blind = _project(attn, hidden, image)
    # the same kernel for both, so that they differ by the mask only
    return [F.scaled_dot_product_attention(q, k, v, attn_mask=mask) for mask in (seen, blind)]


def _blinded_layer(layer, hidden, rows, heads, image):
    """One decoder layer on [n, T, C] where row rows[i] has its head heads[i] blind to the image."""
    attn = layer.attention
    q, k, v, seen, blind = _project(attn, layer.attention_norm(hidden), image)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=seen)
    if rows:
        one = [x[rows, heads][:, None] for x in (q, k, v)]
        out[rows, heads] = F.scaled_dot_product_attention(*one, attn_mask=blind)[:, 0]
    hidden = hidden + attn.wo(out.transpose(1, 2).reshape(hidden.shape))
    return hidden + layer.feed_forward(layer.ffn_norm(hidden))


@torch.inference_mode()
def answer_losses(lm, item, chunk=CHUNK, blind_layers='first'):
    """[1 + heads] mean losses of the answer: unchanged, then with head 0, 1, ... of layer 0 (or of every layer) blind to the image.
    Layer 0 attention is computed once; the other layers run on `chunk` variants at a time (same length: no padding)."""
    if blind_layers not in BLIND:
        raise ValueError(f'blind_layers must be one of {sorted(BLIND)}, not {blind_layers!r}')
    layers, x = lm.model.layers, item['hidden']
    attn, t = layers[0].attention, x.shape[1]
    full, blind = _first_attention(attn, layers[0].attention_norm(x), item['image'])
    variants = [None] + list(range(attn.num_heads))
    positions, losses = torch.arange(t, device=x.device)[None], []
    head = getattr(lm.output, 'head', lm.output)                       # LastPositionHead only looks at the last token
    attention.set_unpadded(lm, True)
    try:
        for start in range(0, len(variants), chunk):
            part = variants[start:start + chunk]
            out = full.repeat(len(part), 1, 1, 1)
            rows = [i for i, blinded in enumerate(part) if blinded is not None]
            heads = [part[i] for i in rows]
            for i, blinded in zip(rows, heads):
                out[i, blinded] = blind[0, blinded]
            hidden = x + attn.wo(out.transpose(1, 2).reshape(len(part), t, attn.hidden_size))
            hidden = hidden + layers[0].feed_forward(layers[0].ffn_norm(hidden))
            for layer in layers[1:]:
                hidden = _blinded_layer(layer, hidden, rows, heads, item['image']) if blind_layers == 'all' else layer(hidden, position_ids=positions)[0]
            hidden = lm.model.norm(hidden[:, item['start'] - 1:-1])
            losses += [float(F.cross_entropy(head(row).float(), item['answer'])) for row in hidden]
    finally:
        attention.set_unpadded(lm, False)
    if not np.isfinite(losses).all():
        raise FloatingPointError(f'non-finite loss: {losses}')
    return losses


# ------------------------------------------------------------------ weights

def _equation_3(records):
    """Weights [heads]: per question type, mean rise of the loss of every head, minus the smallest, divided by the sum; mean over the types."""
    types, rises, weights = sorted({r['qtype'] for r in records}), {}, []
    for qtype in types:
        losses = np.array([r['losses'] for r in records if r['qtype'] == qtype])
        rise = (losses[:, 1:] - losses[:, :1]).mean(0)
        shifted = rise - rise.min()
        if shifted.sum() <= 0:
            raise ValueError(f'type {qtype}: every head has the same importance')
        rises[qtype] = rise.tolist()
        weights.append(shifted / shifted.sum())
    return np.mean(weights, 0), rises


def weights_from_losses(records):
    """The weights and what is needed to judge them: the same from every other question of each type (two halves) and their correlation."""
    weights, rises = _equation_3(records)
    report = dict(weights=weights.tolist(), questions=len(records), mean_loss=float(np.mean([r['losses'][0] for r in records])), rise_per_type=rises)
    halves, seen = ([], []), {}
    for record in sorted(records, key=lambda r: r['row']):
        seen[record['qtype']] = seen.get(record['qtype'], -1) + 1
        halves[seen[record['qtype']] % 2].append(record)
    if min(seen.values()) >= 1:
        pair = [_equation_3(half)[0] for half in halves]
        report.update(halves=[w.tolist() for w in pair], half_correlation=float(np.corrcoef(*pair)[0, 1]))
    return report


def save_weights(out_dir):
    """weights.json from losses.jsonl. `complete`: every calibration question was measured."""
    out_dir = Path(out_dir)
    meta, records = read_json(out_dir / 'run.json'), _read_jsonl(out_dir / 'losses.jsonl')
    report = dict(weights_from_losses(records), complete=len(records) == meta['questions'], calibration=meta)
    report = json.loads(json.dumps(report))
    write_json(out_dir / 'weights.json', report)
    return report


def measure(engine, encode, images, samples, out_dir, monitor, size=448, limit=None, env=None, log=print, blind_layers='first'):
    """Append the losses of every sample not yet in <out_dir>/losses.jsonl (the first `limit` ones), then write weights.json.
    `encode`: pixels [6, 3, size, size] -> projected features [visual, C]. A run with `limit` is continued by a later full run."""
    out_dir = Path(out_dir)
    identity = dict(questions=len(samples), ids_sha256=ids_digest([s['id'] for s in samples]),
                    dtype=str(next(engine.model.language_model.parameters()).dtype).replace('torch.', ''), blind=BLIND[blind_layers],
                    loss='mean over the tokens of the reference answer')
    if (out_dir / 'run.json').exists() and read_json(out_dir / 'run.json') != identity:
        raise ValueError(f'{out_dir} belongs to a different measurement')
    images.check(samples)
    write_json(out_dir / 'run.json', identity)
    done = {r['id'] for r in _read_jsonl(out_dir / 'losses.jsonl')}
    todo = [(n, s) for n, s in enumerate(samples[:limit]) if s['id'] not in done]
    log(f'{len(done)}/{len(samples)} questions measured; measuring {len(todo)}')
    if todo:
        with measured(monitor, out_dir, 'hawk_measure', env), ThreadPoolExecutor(1) as pool:
            began, waiting = time.time(), pool.submit(images.pixels, todo[0][1], size)
            for index, (row, sample) in enumerate(todo):
                pixels = waiting.result()
                if index + 1 < len(todo):
                    waiting = pool.submit(images.pixels, todo[index + 1][1], size)
                item = build_input(engine, sample, encode(pixels))
                losses = answer_losses(engine.model.language_model, item, blind_layers=blind_layers)
                _append(out_dir / 'losses.jsonl', dict(row=row, id=sample['id'], qtype=sample['qtype'], tokens=len(item['answer']), losses=losses))
                if (index + 1) % 10 == 0 or index + 1 == len(todo):
                    log(f'{index + 1}/{len(todo)} questions, {(time.time() - began) / (index + 1):.1f} s each, loss of the last one {losses[0]:.3f}')
    return save_weights(out_dir)
