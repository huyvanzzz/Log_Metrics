"""Attention averaged over the question tokens (MAP Eq. 1) for the `qcts_mean_*` configs, for the questions and for the
reference question. Per layer: softmax over every key, mean over the heads and over the M question tokens.

  mean_q  : the question itself, up to its `?` (multiple choice: without the "Choose from ..." line and the options)
  mean_qa : the whole question text, options included

Both leave out the \\n after </img> and the chat-template tokens, and are the same span for open questions and for the
reference question. The paper only says "question tokens"; it does not say whether options count."""
import os
from pathlib import Path

import numpy as np
import torch

from drivelmm_o1.attention import Capture
from drivelmm_o1.data import frames_of
from drivelmm_o1.files import read_json, write_json
from drivelmm_o1.runner import ids_digest
from drivelmm_o1_prune.positions import positions

from .config import REFERENCE_QUESTION
from .reference import check_order
from .scores import load_attention

LEAD_IN = 'Choose from the following answers only'       # on every MCQ question of the split, on no open question
KINDS = ('mean_q', 'mean_qa')
REF_MEAN_NAME, REF_MEAN_META = 'ref_attention_mean.npy', 'ref_meta_mean.json'


def attention_name(kind):
    return f'attn_{kind}.npy'


def question_spans(engine, entry):
    """Token positions (unpadded prompt) of both spans; `mean_q` is always a prefix of `mean_qa`."""
    sample = entry['sample']
    text, is_mcq = sample['question'], bool(sample.get('is_mcq'))
    if text.count(LEAD_IN) != int(is_mcq):
        raise ValueError(f'{sample["id"]}: expected the lead-in {LEAD_IN!r} on multiple-choice questions only')
    full = positions(entry, eos_id=engine.eos_id)['question_positions']
    if not is_mcq:
        return dict(mean_q=full, mean_qa=full)
    stem = engine.encode(dict(sample, question=text.split(LEAD_IN)[0].rstrip()))
    short = positions(stem, eos_id=engine.eos_id)['question_positions']
    if short != full[:len(short)] or [stem['ids'][i] for i in short] != [entry['ids'][i] for i in short]:
        raise ValueError(f'{sample["id"]}: the question does not end on a token boundary')
    return dict(mean_q=short, mean_qa=full)


class SpanCapture(Capture):
    """The base capture (`last`, `mean` unchanged) plus the mean over each question span.
    Set `spans` (one `question_spans` dict per sample of the batch) before `Engine.generate`; read `means` after it."""
    spans = None

    def arm(self, text_start, image_index):
        if self.spans is None or len(self.spans) != len(text_start):
            raise ValueError('set `spans` for every sample of the batch first')
        super().arm(text_start, image_index)
        self.means = {kind: torch.full_like(self.last, float('nan')) for kind in KINDS}

    def disarm(self):
        result = super().disarm()
        self.spans = None
        if any(bool(torch.isnan(m).any()) for m in self.means.values()):
            raise RuntimeError('a question mean was not recorded for every layer/sample')
        return result

    @torch.no_grad()
    def record(self, layer, query, key, mask, scale):
        super().record(layer, query, key, mask, scale)
        groups = query.shape[1] // key.shape[1]
        for b, spans in enumerate(self.spans):
            # question = the tokens right after the \n at text_start (padded coordinates); mean_q is a prefix of mean_qa
            start = self.text_start[b] + 1
            rows = slice(start, start + len(spans['mean_qa']))
            q = query[b, :, rows].float()
            k = key[b].float().repeat_interleave(groups, dim=0)
            logits = torch.matmul(q, k.transpose(1, 2)) * scale
            if mask is not None:
                logits = logits + mask[b, 0, rows].float().unsqueeze(0)
            index = self.image_index[b].to(logits.device)
            image = torch.softmax(logits, dim=-1).index_select(-1, index)            # [H, question tokens, image tokens]
            for kind in KINDS:
                self.means[kind][b, layer] = image[:, :len(spans[kind])].mean(1).mean(0).cpu()


def capture_for(checkpoint_dir):
    from drivelmm_o1.model import capture_for as base
    size = base(checkpoint_dir)
    return SpanCapture(size.num_layers, size.image_tokens)


def measure(engine, source, entries):
    """One prefill of `entries`: a dict {kind: [layers, visual] fp32} per entry."""
    if not isinstance(engine.capture, SpanCapture):
        raise ValueError('the engine needs a SpanCapture')
    engine.capture.spans = [question_spans(engine, e) for e in entries]
    engine.generate(entries, source.visual(entries), max_new_tokens=1, min_new_tokens=1)
    return [{kind: engine.capture.means[kind][b].numpy() for kind in KINDS} for b in range(len(entries))]


def _check(directory, engine):
    for kind in KINDS:
        load_attention(directory / attention_name(kind), layers=engine.layers, visual=engine.image_tokens)


def extract_question_means(engine, source, samples, out_dir, batch_size=4, log=print, max_batches=None, save_every=20):
    """`attn_mean_q.npy`, `attn_mean_qa.npy` [rows, layers, visual] fp32 in the order of `samples` + `run.json` (written last).
    Longest prompts first, as in the base run. Resumes from the .partial.npy files. True once every row is measured."""
    out_dir = Path(out_dir)
    meta, progress = out_dir / 'run.json', out_dir / 'progress.json'
    partial = {kind: out_dir / f'attn_{kind}.partial.npy' for kind in KINDS}
    if meta.exists():
        check_order(samples, out_dir)
        _check(out_dir, engine)
        log(f'question means: reusing {out_dir}')
        return True
    out_dir.mkdir(parents=True, exist_ok=True)
    digest, shape = ids_digest([s['id'] for s in samples]), (len(samples), engine.layers, engine.image_tokens)
    done = set()
    if progress.exists() and all(p.exists() for p in partial.values()):
        old = read_json(progress)
        if old['ids_sha256'] != digest:
            raise ValueError(f'{out_dir} belongs to another question set or order')
        done = set(old['done'])
    arrays = {kind: np.lib.format.open_memmap(path, mode='r+' if done else 'w+', dtype=np.float32, shape=shape) for kind, path in partial.items()}
    pending = [(row, entry) for row, entry in enumerate(engine.encode_all(samples)) if row not in done]
    if batch_size > 1:
        pending.sort(key=lambda item: -len(item[1]['ids']))
    batches = [pending[i:i + batch_size] for i in range(0, len(pending), batch_size)][:max_batches]
    log(f'question means: {len(done)}/{len(samples)} done')
    for index, batch in enumerate(batches, 1):
        for (row, _), result in zip(batch, measure(engine, source, [entry for _, entry in batch])):
            for kind in KINDS:
                arrays[kind][row] = result[kind]
            done.add(row)
        if index % save_every == 0 or index == len(batches):
            for kind in KINDS:
                arrays[kind].flush()
            write_json(progress, dict(ids_sha256=digest, done=sorted(done)))
            log(f'question means {len(done)}/{len(samples)}')
    del arrays                                                                      # close the files before renaming them
    if len(done) < len(samples):
        return False
    for kind in KINDS:
        os.replace(partial[kind], out_dir / attention_name(kind))
    _check(out_dir, engine)                                                         # finite, no empty row
    write_json(meta, dict(ids_sha256=digest, rows=len(samples), batch_size=batch_size, kinds=list(KINDS), torch=torch.__version__,
                          gpu=torch.cuda.get_device_name(engine.device) if torch.cuda.is_available() else None))
    progress.unlink()
    return True


def extract_reference_mean(engine, source, samples, out_dir, batch_size=4, question=REFERENCE_QUESTION, log=print):
    """[frames, layers, visual] of the reference question, averaged over its own tokens; reused if already complete."""
    out_dir = Path(out_dir)
    frames = frames_of(samples)
    names = [frame for frame, _ in frames]
    path, meta = out_dir / REF_MEAN_NAME, out_dir / REF_MEAN_META
    if path.exists() and meta.exists():
        old = read_json(meta)
        if old.get('question') != question or old.get('frames') != names:
            raise ValueError(f'{path} is for another question or frame list; use a new folder')
        log(f'reference mean: reusing {path}')
        return np.load(path)
    entries = engine.encode_all([dict(id=frame, frame=frame, images=images, question=question) for frame, images in frames])
    rows = []
    for start in range(0, len(entries), batch_size):
        rows.extend(r['mean_qa'] for r in measure(engine, source, entries[start:start + batch_size]))
        if (start // batch_size + 1) % 20 == 0 or len(rows) == len(entries):
            log(f'reference mean {len(rows)}/{len(entries)}')
    array = np.stack(rows).astype(np.float32)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / (REF_MEAN_NAME + '.tmp')
    with open(tmp, 'wb') as handle:
        np.save(handle, array)
    os.replace(tmp, path)
    write_json(meta, dict(question=question, frames=names, shape=list(array.shape)))
    return array
