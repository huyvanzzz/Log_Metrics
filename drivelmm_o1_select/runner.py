"""Token selection files and resumable generation. Output of a configuration is the same as drivelmm_o1_prune
(run.json, predictions.jsonl, stages.jsonl, resources.json), so `drivelmm_o1_prune acc` and `drivelmm_o1.judge` read it."""
import hashlib
import os
from pathlib import Path

import numpy as np

from drivelmm_o1.files import read_json, write_json
from drivelmm_o1.monitor import measured
from drivelmm_o1.prompt import TEMPLATE
from drivelmm_o1_prune.config import EOS_TEXT
from drivelmm_o1_prune.engine import generate_batch
from drivelmm_o1_prune.positions import positions
from drivelmm_o1_prune.runner import PruneStore

from . import scores
from .config import LAYERS, VISUAL
from .reference import META_NAME, REF_NAME, check_order
from .session import SelectionSession


def select(method, samples, attn_dir, out_dir, reference_dir=None, layers=LAYERS, visual=VISUAL):
    """Choose the tokens of every question of the split: <out_dir>/<name>.npz (selected, ids; qcts: layer, js)."""
    out_dir = Path(out_dir)
    check_order(samples, attn_dir)
    attention = scores.load_attention(Path(attn_dir) / 'attn_last.npy', layers=layers, visual=visual)
    if len(attention) != len(samples):
        raise ValueError(f'the export has {len(attention)} rows for {len(samples)} questions')
    extra = {}
    if method['score'] == 'sum32':
        values = scores.sum_layers(attention)
    elif method['score'] == 'qcts':
        if reference_dir is None:
            raise ValueError('qcts needs the reference attention (run the `reference` command)')
        meta = read_json(Path(reference_dir) / META_NAME)
        slot = {frame: i for i, frame in enumerate(meta['frames'])}
        reference = scores.load_attention(Path(reference_dir) / REF_NAME, layers=layers, visual=visual)
        layer, values, js = scores.qcts(attention, reference, [slot[s['frame']] for s in samples])
        extra = dict(layer=layer, js=js)
    else:
        raise ValueError(f'unknown score {method["score"]!r}')
    selected = scores.top_k(values, method['keep'])
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f'{method["name"]}.npz.tmp'
    with open(tmp, 'wb') as handle:
        np.savez(handle, selected=selected, ids=np.array([s['id'] for s in samples]), **extra)
    os.replace(tmp, out_dir / f'{method["name"]}.npz')
    stats = dict(config=method, rows=len(samples), tokens_per_camera=(np.bincount(selected.ravel() // (visual // 6), minlength=6) / len(samples)).tolist())
    if extra:
        stats.update(question=meta['question'], layer_histogram=np.bincount(extra['layer'], minlength=layers).tolist(), mean_js=float(extra['js'].mean()))
    write_json(out_dir / f'{method["name"]}_stats.json', stats)
    return selected


def load_selection(directory, method, samples):
    """Selected ids for `samples` (the split or its first rows), checked against the ids they were chosen for."""
    with np.load(Path(directory) / f'{method["name"]}.npz') as data:
        selected, ids = data['selected'], data['ids']
    if [s['id'] for s in samples] != ids[:len(samples)].tolist():
        raise ValueError('the selection file was built for other questions')
    return selected[:len(samples)]


def identity(engine, source, method, selected):
    value = dict(config=method, mode=source.mode, dtype=str(next(engine.model.language_model.parameters()).dtype).replace('torch.', ''),
                 layers=engine.layers, visual_tokens=engine.image_tokens, template=TEMPLATE,
                 generation=dict(do_sample=False, num_beams=1, max_new_tokens=engine.max_new_tokens, min_new_tokens=engine.min_new_tokens, eos=EOS_TEXT),
                 rope='original positions for every kept token; decode at original_length + step - 1')
    if selected is not None:     # not a version pin: a resumed run must not mix two different token selections
        value['selection'] = hashlib.sha256(np.ascontiguousarray(selected, dtype=np.uint16).tobytes()).hexdigest()
    return value


def run(engine, source, samples, method, out_dir, batch_size, monitor, selected=None, env=None, log=print, max_batches=None):
    """Generate `method` for every sample not yet in `out_dir`. `selected` [len(samples), keep]: family 'scores' only."""
    if (method['family'] == 'scores') != (selected is not None) or (selected is not None and len(selected) != len(samples)):
        raise ValueError("family 'scores' needs one selection per sample; 'tfps' takes none")
    store = PruneStore(out_dir, [s['id'] for s in samples], identity(engine, source, method, selected))
    pending = engine.encode_all([s for s in samples if s['id'] not in store.done])
    if batch_size > 1:
        pending.sort(key=lambda e: -len(e['ids']))
    log(f'{len(store.done)}/{len(samples)} done; generating {len(pending)} ({method["name"]}, {source.mode} mode, batch {batch_size})')
    batches = [pending[i:i + batch_size] for i in range(0, len(pending), batch_size)]
    if max_batches:
        batches = batches[:max_batches]
    if not batches:
        return store
    session = SelectionSession(engine.model.language_model, method, batch_capacity=batch_size,
                               max_prompt_length=max(len(e['ids']) for e in pending), max_new_tokens=engine.max_new_tokens,
                               visual_tokens=engine.image_tokens, num_views=engine.views, pad_id=engine.pad_id)
    try:
        with measured(monitor, out_dir, f'generate_{method["name"]}', env):
            for index, entries in enumerate(batches):
                rows = []
                for entry in entries:
                    number = store.row_of[entry['sample']['id']]
                    row = dict(input_ids=entry['ids'], row=number, **positions(entry, eos_id=engine.eos_id))
                    if selected is not None:
                        row['selected'] = selected[number].tolist()
                    rows.append(row)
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
