"""Last-prompt-token attention of every question (`extract_questions`) and of the reference question, once per frame
(`extract`), both measured exactly like the base run's export
(drivelmm_o1.runner.Engine.generate with the attention capture). The prompt keeps the instruction prefix; only the
question text is replaced."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from drivelmm_o1.data import frames_of
from drivelmm_o1.files import read_json, write_json
from drivelmm_o1.runner import ids_digest

from .config import LAYERS, REFERENCE_QUESTION, VISUAL
from .scores import load_attention

REF_NAME, META_NAME = 'ref_attention.npy', 'ref_meta.json'


def capture_last(engine, source, samples, batch_size, log=None):
    """[len(samples), layers, visual] fp32 attention of the last prompt token."""
    if engine.capture is None:
        raise ValueError('the engine needs an attention capture')
    entries = engine.encode_all(samples)
    out = []
    for start in range(0, len(entries), batch_size):
        batch = entries[start:start + batch_size]
        results = engine.generate(batch, source.visual(batch), max_new_tokens=1, min_new_tokens=1)
        out.extend(r['attn_last'] for r in results)
        done = start // batch_size + 1
        if log and (done % 20 == 0 or len(out) == len(entries)):
            log(f'attention {len(out)}/{len(entries)}')
    return np.stack(out).astype(np.float32)


def check_order(samples, attn_dir):
    """The export in `attn_dir` must be for these questions in this order (run.json of the base run)."""
    meta = read_json(Path(attn_dir) / 'run.json')
    if meta.get('ids_sha256') != ids_digest([s['id'] for s in samples]):
        raise ValueError(f'{attn_dir}: run.json belongs to another question set or order')


def extract_questions(engine, source, samples, out_dir, batch_size=4, log=print, max_batches=None, save_every=20):
    """`attn_last.npy` [rows, layers, visual] fp32 in the order of `samples` + `run.json`, the files `select` reads.
    Longest prompts first, as in the base run. Resumes from attn_last.partial.npy; the final names appear only when every row
    is measured (returns None before that)."""
    if engine.capture is None:
        raise ValueError('the engine needs an attention capture')
    out_dir = Path(out_dir)
    path, meta = out_dir / 'attn_last.npy', out_dir / 'run.json'
    partial, progress = out_dir / 'attn_last.partial.npy', out_dir / 'progress.json'
    digest, shape = ids_digest([s['id'] for s in samples]), (len(samples), engine.layers, engine.image_tokens)
    if path.exists() and meta.exists():
        check_order(samples, out_dir)
        log(f'question attention: reusing {path}')
        return load_attention(path, layers=engine.layers, visual=engine.image_tokens)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    if partial.exists() and progress.exists():
        old = read_json(progress)
        if old['ids_sha256'] != digest:
            raise ValueError(f'{partial} belongs to another question set or order')
        done = set(old['done'])
    array = np.lib.format.open_memmap(partial, mode='r+' if done else 'w+', dtype=np.float32, shape=shape)
    pending = [(row, entry) for row, entry in enumerate(engine.encode_all(samples)) if row not in done]
    if batch_size > 1:
        pending.sort(key=lambda item: -len(item[1]['ids']))
    batches = [pending[i:i + batch_size] for i in range(0, len(pending), batch_size)][:max_batches]
    log(f'question attention: {len(done)}/{len(samples)} done')
    for index, batch in enumerate(batches, 1):
        entries = [entry for _, entry in batch]
        results = engine.generate(entries, source.visual(entries), max_new_tokens=1, min_new_tokens=1)
        for (row, _), result in zip(batch, results):
            array[row] = result['attn_last']
            done.add(row)
        if index % save_every == 0 or index == len(batches):
            array.flush()
            write_json(progress, dict(ids_sha256=digest, done=sorted(done)))
            log(f'question attention {len(done)}/{len(samples)}')
    del array
    if len(done) < len(samples):
        return None
    load_attention(partial, layers=engine.layers, visual=engine.image_tokens)      # finite, no empty row
    os.replace(partial, path)
    write_json(meta, dict(ids_sha256=digest, rows=len(samples), batch_size=batch_size, torch=torch.__version__,
                          gpu=torch.cuda.get_device_name(engine.device) if torch.cuda.is_available() else None))
    progress.unlink()
    return load_attention(path, layers=engine.layers, visual=engine.image_tokens)


def check_against_saved(engine, source, samples, attn_dir, count=8, batch_size=4, min_cosine=0.99, layers=LAYERS, visual=VISUAL):
    """Re-measure `count` questions spread over the split and compare with the saved export, so the reference attention and
    the question attention are known to be measured the same way."""
    check_order(samples, attn_dir)
    saved = load_attention(Path(attn_dir) / 'attn_last.npy', layers=layers, visual=visual)
    if len(saved) != len(samples):
        raise ValueError(f'the export has {len(saved)} rows for {len(samples)} questions')
    rows = sorted({int(i) for i in np.linspace(0, len(samples) - 1, min(count, len(samples)))})
    fresh = capture_last(engine, source, [samples[i] for i in rows], batch_size).astype(np.float64)
    old = np.asarray(saved[rows], dtype=np.float64)
    cosine = (fresh * old).sum(-1) / (np.linalg.norm(fresh, axis=-1) * np.linalg.norm(old, axis=-1))
    report = dict(rows=len(rows), indices=rows, min_cosine=float(cosine.min()), mean_cosine=float(cosine.mean()),
                  max_abs_diff=float(np.abs(fresh - old).max()))
    if not report['min_cosine'] >= min_cosine:
        raise ValueError(f'attention measured here differs from the saved export (cosine {report["min_cosine"]:.4f} < {min_cosine}): {report}')
    return report


def extract(engine, source, samples, out_dir, batch_size=4, question=REFERENCE_QUESTION, log=print):
    """[frames, layers, visual] for the frames of `samples` (first-seen order); reused if already complete."""
    out_dir = Path(out_dir)
    frames = frames_of(samples)
    names = [frame for frame, _ in frames]
    path, meta = out_dir / REF_NAME, out_dir / META_NAME
    if path.exists() and meta.exists():
        old = read_json(meta)
        if old.get('question') == question and old.get('frames') == names:
            log(f'reference attention: reusing {path}')
            return np.load(path)
        raise ValueError(f'{path} is for another question or frame list; use a new folder')
    requests = [dict(id=frame, frame=frame, images=images, question=question) for frame, images in frames]
    array = capture_last(engine, source, requests, batch_size, log=log)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / (REF_NAME + '.tmp')
    with open(tmp, 'wb') as handle:
        np.save(handle, array)
    os.replace(tmp, path)
    write_json(meta, dict(question=question, frames=names, shape=list(array.shape)))
    return array
