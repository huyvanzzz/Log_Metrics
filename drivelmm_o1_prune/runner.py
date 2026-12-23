"""Resumable generation of one pruning configuration over the test split.

Output folder:
  run.json          identity: config, generation policy, dtype, mode, ids sha256, sha256 of this package's files
  predictions.jsonl row, id, answer, new_tokens, eos, prompt_tokens, batch  (the fields of drivelmm_o1.runner.RunStore.put
                    minus timing), so `python -m drivelmm_o1.judge --run-dir <folder>` works unchanged
  stages.jsonl      per sample: row, id, the selected visual ids of every stage with per-view counts, per-layer token counts
  resources.json    VRAM / RAM / disk peaks (drivelmm_o1.monitor)
Batching follows the base run (drivelmm_o1/runner.py:186-188): longest prompt first when the batch size is above 1.
"""
import hashlib
import json
import os
from pathlib import Path

from drivelmm_o1.files import read_json, write_json
from drivelmm_o1.monitor import measured
from drivelmm_o1.prompt import TEMPLATE

from .config import EOS_TEXT
from .engine import PruningSession, generate_batch
from .positions import positions

PACKAGE = Path(__file__).resolve().parent


def ids_digest(ids):
    return hashlib.sha256('\n'.join(ids).encode('utf-8')).hexdigest()


def code_digest():
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(PACKAGE.glob('*.py'))}


def identity(engine, source, method):
    dtype = str(next(engine.model.language_model.parameters()).dtype).replace('torch.', '')
    return dict(config=method, mode=source.mode, dtype=dtype, layers=engine.layers, visual_tokens=engine.image_tokens, template=TEMPLATE,
                generation=dict(do_sample=False, num_beams=1, max_new_tokens=engine.max_new_tokens, min_new_tokens=engine.min_new_tokens, eos=EOS_TEXT),
                question_span='whole question: after the \\n that follows </img>, up to <|im_end|>',
                rope='original positions for every kept token; decode at original_length + step - 1',
                code=code_digest())


def _read_jsonl(path):
    """Complete records of a jsonl file; a last line cut by a crash is removed from the file."""
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b'\n'):
        data = data[:data.rfind(b'\n') + 1]
        with open(path, 'wb') as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    return [json.loads(line) for line in data.decode('utf-8').splitlines() if line.strip()]


def _append(path, record):
    with open(path, 'a', encoding='utf-8') as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


class PruneStore:
    def __init__(self, directory, ids, identity_):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ids = list(ids)
        self.identity = dict(identity_, ids_sha256=ids_digest(self.ids), rows=len(self.ids))
        meta = self.dir / 'run.json'
        if meta.exists():
            old = read_json(meta)
            if old != self.identity:
                raise ValueError(f'{meta} belongs to a different run: {old} != {self.identity}')
        else:
            write_json(meta, self.identity)
        self.row_of = {i: r for r, i in enumerate(self.ids)}
        self.predictions, self.stages = self.dir / 'predictions.jsonl', self.dir / 'stages.jsonl'
        self.done = {}
        for record in _read_jsonl(self.predictions):
            if self.ids[record['row']] != record['id']:
                raise ValueError('predictions.jsonl does not match run.json')
            self.done[record['id']] = record
        # stage records of rows whose prediction was never written are dropped (they are generated again)
        kept = {}
        for record in _read_jsonl(self.stages):
            if record['id'] in self.done:
                kept[record['id']] = record
        if self.stages.exists():
            tmp = self.stages.with_name(self.stages.name + '.tmp')
            with open(tmp, 'w', encoding='utf-8') as handle:
                for record in kept.values():
                    handle.write(json.dumps(record, ensure_ascii=False) + '\n')
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.stages)

    def put(self, sample_id, result, batch):
        row = self.row_of[sample_id]
        _append(self.stages, dict(row=row, id=sample_id, stages=result['stages'], layer_counts=result['layer_counts']))
        record = dict(row=row, id=sample_id, answer=result['answer'], new_tokens=result['new_tokens'], eos=result['eos'],
                      prompt_tokens=result['prompt_tokens'], batch=batch)
        _append(self.predictions, record)
        self.done[sample_id] = record

    def answers(self):
        return {i: r['answer'] for i, r in self.done.items()}


def run(engine, source, samples, method, out_dir, batch_size, monitor, env=None, log=print, max_batches=None):
    """Generate `method` for every sample not yet in `out_dir`. `engine`: drivelmm_o1.runner.Engine (tokenisation, eos/pad, model);
    `source`: drivelmm_o1.runner.CacheSource."""
    store = PruneStore(out_dir, [s['id'] for s in samples], identity(engine, source, method))
    pending = engine.encode_all([s for s in samples if s['id'] not in store.done])
    if batch_size > 1:
        pending.sort(key=lambda e: -len(e['ids']))
    log(f'{len(store.done)}/{len(samples)} done; generating {len(pending)} ({method["name"]}, {source.mode} mode, batch {batch_size})')
    batches = [pending[i:i + batch_size] for i in range(0, len(pending), batch_size)]
    if max_batches:
        batches = batches[:max_batches]
    if not batches:
        return store
    session = PruningSession(engine.model.language_model, method, batch_capacity=batch_size,
                             max_prompt_length=max(len(e['ids']) for e in pending), max_new_tokens=engine.max_new_tokens,
                             visual_tokens=engine.image_tokens, num_views=engine.views, pad_id=engine.pad_id)
    try:
        with measured(monitor, out_dir, f'generate_{method["name"]}', env):
            for index, entries in enumerate(batches):
                rows = [dict(input_ids=e['ids'], **positions(e, eos_id=engine.eos_id)) for e in entries]
                features = source.visual(entries)['visual_features']
                features = features.reshape(len(entries), engine.image_tokens, features.shape[-1])
                results = generate_batch(session, engine.tokenizer, rows, features, eos_id=engine.eos_id, pad_id=engine.pad_id,
                                         max_new_tokens=engine.max_new_tokens, min_new_tokens=engine.min_new_tokens)
                for entry, result in zip(entries, results):
                    store.put(entry['sample']['id'], result, len(entries))
                done = index + 1
                if done % 10 == 0 or done == len(batches):
                    log(f'{done}/{len(batches)} batches ({len(store.done)}/{len(samples)} rows)')
    finally:
        session.close()
    return store
