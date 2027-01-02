"""Token selection files and resumable generation. Output of a configuration is the same as drivelmm_o1_prune
(run.json, predictions.jsonl, stages.jsonl, resources.json), so `drivelmm_o1_prune acc` and `drivelmm_o1.judge` read it."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from drivelmm_o1.files import read_json, write_json
from drivelmm_o1.monitor import measured
from drivelmm_o1.prompt import TEMPLATE
from drivelmm_o1_prune.config import EOS_TEXT
from drivelmm_o1_prune.engine import generate_batch
from drivelmm_o1_prune.positions import positions
from drivelmm_o1_prune.runner import PruneStore, _read_jsonl

from . import agile, diversity, hawk, prunesid, scores
from .config import LAYERS, NUM_VIEWS, VISUAL
from .question_mean import REF_MEAN_META, REF_MEAN_NAME, attention_name
from .reference import META_NAME, REF_NAME, check_order
from .session import SelectionSession
from .tfps import select_views

PAD = np.iinfo(np.uint16).max        # fills the rows of a `dynamic` selection up to the longest one


def _fill_with_diverse(method, samples, features, target, visual):
    """[N, keep] ids in image order: the `target` ids of each question ([N, target] or None) + diverse tokens of its frame."""
    selected = np.empty((len(samples), method['keep']), dtype=np.uint16)
    by_frame = {}
    for n, sample in enumerate(samples):
        by_frame.setdefault(sample['frame'], []).append(n)
    for frame, rows in by_frame.items():
        products = diversity.gram(features.get(frame), method['diversity'])
        if len(products) != visual:
            raise ValueError(f'the feature cache has {len(products)} visual tokens per frame, expected {visual}')
        if target is None:                # no question involved: one choice per frame
            selected[rows] = np.sort(diversity.complete(products, [], method['keep'], method['diversity']))
        else:
            for n in rows:
                selected[n] = np.sort(diversity.complete(products, target[n], method['keep'], method['diversity']))
    return selected


def _farthest_points(method, samples, features, visual):
    """[N, keep] ids in image order: T-FPS per camera on the projected features. The row number seeds the first token, as in `run`."""
    selected = np.empty((len(samples), method['keep']), dtype=np.uint16)
    for n, sample in enumerate(samples):
        tokens = torch.from_numpy(np.array(features.get(sample['frame'])))[None]
        if tokens.shape[1] != visual:
            raise ValueError(f'the feature cache has {tokens.shape[1]} visual tokens per frame, expected {visual}')
        selected[n] = select_views(tokens, [n], method['views'], method['seed'])[0].numpy()
    return selected


def _without_near_duplicates(method, samples, features, values, visual):
    """AgilePruner's rule on the scores `values` [N, visual]: ([N, keep] ids in image order, arrays for the npz, numbers for the stats)."""
    by_frame = {}
    for n, sample in enumerate(samples):
        by_frame.setdefault(sample['frame'], []).append(n)
    slot = np.empty(len(samples), dtype=np.int64)
    for i, rows in enumerate(by_frame.values()):
        slot[rows] = i

    def tokens(frame):
        x = np.array(features.get(frame))
        if len(x) != visual:
            raise ValueError(f'the feature cache has {len(x)} visual tokens per frame, expected {visual}')
        return x

    extra, stats, erank = {}, {}, np.ones(len(by_frame))
    if method['variant'].startswith('erank'):           # one number per frame, every camera centred on its own mean token
        erank = np.array([agile.effective_rank(tokens(frame), views=NUM_VIEWS) for frame in by_frame])
        extra, stats = dict(erank=erank[slot]), dict(erank_mean=float(erank.mean()), erank_std=float(erank.std()))
    factor = agile.factors(erank, slot, agile.entropy(values))[method['variant']]
    selected, found = np.empty((len(samples), method['keep']), dtype=np.uint16), np.empty(len(samples), dtype=np.int16)
    for frame, rows in by_frame.items():
        dist = agile.distances(tokens(frame))
        for n in rows:
            ids, found[n] = agile.select(agile.ranking(values[n]), dist, method['keep'], method['slope'], method['cap'], factor[n])
            selected[n] = np.sort(ids)
    stats.update(factor_min=float(factor.min()), factor_mean=float(factor.mean()), factor_max=float(factor.max()),
                 filled_share=float((found < method['keep']).mean()))
    return selected, dict(extra, factor=factor, found=found), stats


def _prunesid(method, samples, features, visual):
    """([N, largest budget] ids in image order, filled with PAD; scale of the budgets): one choice per frame."""
    by_frame = {}
    for n, sample in enumerate(samples):
        by_frame.setdefault(sample['frame'], []).append(n)
    tokens = lambda frame: torch.from_numpy(np.array(features.get(frame))).float()        # noqa: E731
    similarity = [prunesid.similarity_mean(tokens(frame)) for frame in by_frame]
    budgets, scale = prunesid.dynamic_budgets(similarity, [len(rows) for rows in by_frame.values()], method['keep'])
    if not 0 < budgets.min() <= budgets.max() <= visual:
        raise ValueError(f'budgets {budgets.min()}..{budgets.max()} are outside 1..{visual}')
    selected = np.full((len(samples), budgets.max()), PAD, dtype=np.uint16)
    for (frame, rows), budget, value in zip(by_frame.items(), budgets.tolist(), similarity):
        x = tokens(frame)
        if len(x) != visual:
            raise ValueError(f'the feature cache has {len(x)} visual tokens per frame, expected {visual}')
        selected[rows, :budget] = prunesid.select_frame(x, budget, method['seed'], value)
    return selected, scale


def select(method, samples, attn_dir, out_dir, reference_dir=None, layers=LAYERS, visual=VISUAL, features=None, engine=None, source=None, weights=None):
    """Choose the tokens of every question of the split: <out_dir>/<name>.npz (selected, ids; qcts: layer, js; minent: layer, entropy).
    A config with `query` reads the question means of that kind and the reference mean, the others the last-token files.
    A config with `diversity` or `variant` also reads `features` (FeatureStore); with target 0 it reads no attention at all.
    Scores `tfps` and `prunesid` read only `features`; `hawk` needs the model (`engine`, `source`) and the head weights (`weights`, a file)."""
    out_dir = Path(out_dir)
    if ('diversity' in method or 'variant' in method or method['score'] in ('tfps', 'prunesid')) and features is None:
        raise ValueError(f'{method["name"]} needs the image features (--cache-dir)')
    if method['score'] == 'diversity':
        return _save(method, samples, _fill_with_diverse(method, samples, features, None, visual), out_dir, visual)
    if method['score'] == 'tfps':
        return _save(method, samples, _farthest_points(method, samples, features, visual), out_dir, visual)
    if method['score'] == 'prunesid':
        selected, scale = _prunesid(method, samples, features, visual)
        return _save(method, samples, selected, out_dir, visual, more_stats=dict(scale=scale))
    if method['score'] == 'hawk':
        if engine is None or source is None or weights is None:
            raise ValueError(f'{method["name"]} needs the model and the head weights')
        weights = hawk.load_weights(weights, engine.model.language_model.config.num_attention_heads)
        selected = hawk.select_questions(engine, source, samples, weights, method['keep']).numpy().astype(np.uint16)
        return _save(method, samples, selected, out_dir, visual, more_stats=dict(head_weights=[round(w, 6) for w in weights.tolist()]))
    if attn_dir is None:
        raise ValueError(f'{method["name"]} needs the attention (--attn)')
    query = method.get('query')
    attn_name = attention_name(query) if query else 'attn_last.npy'
    ref_name, meta_name = (REF_MEAN_NAME, REF_MEAN_META) if query else (REF_NAME, META_NAME)
    check_order(samples, attn_dir)
    attention = scores.load_attention(Path(attn_dir) / attn_name, layers=layers, visual=visual)
    if len(attention) != len(samples):
        raise ValueError(f'the export has {len(attention)} rows for {len(samples)} questions')
    extra, stats = {}, {}
    if method['score'] == 'sum32':
        values = scores.sum_layers(attention)
    elif method['score'] == 'qcts':
        if reference_dir is None:
            raise ValueError('qcts needs the reference attention (run the `reference` command)')
        meta = read_json(Path(reference_dir) / meta_name)
        slot = {frame: i for i, frame in enumerate(meta['frames'])}
        reference = scores.load_attention(Path(reference_dir) / ref_name, layers=layers, visual=visual)
        layer, values, js = scores.qcts(attention, reference, [slot[s['frame']] for s in samples])
        extra = dict(layer=layer, js=js)
        stats = dict(question=meta['question'], layer_histogram=np.bincount(layer, minlength=layers).tolist(), mean_js=float(js.mean()))
    elif method['score'] == 'minent':
        layer, values, entropy = scores.lowest_entropy(attention, *method['layers'], top=method.get('top'))
        extra = dict(layer=layer, entropy=entropy)
        stats = dict(layer_histogram=np.bincount(layer, minlength=layers).tolist(), mean_entropy=float(entropy.mean()))
    elif method['score'] == 'layer':
        values = scores.one_layer(attention, method['layer'])
    else:
        raise ValueError(f'unknown score {method["score"]!r}')
    selected = scores.top_k(values, method['keep'])
    if 'diversity' in method:
        top = selected
        selected = _fill_with_diverse(method, samples, features, scores.top_k(values, method['target']), visual)
        stats['mean_overlap_with_top_k'] = float(np.mean([len(np.intersect1d(a, b)) for a, b in zip(selected, top)]))
    if 'variant' in method:
        top = selected
        selected, more, numbers = _without_near_duplicates(method, samples, features, values, visual)
        extra, stats = dict(extra, **more), dict(stats, **numbers)
        stats['mean_overlap_with_top_k'] = float(np.mean([len(np.intersect1d(a, b)) for a, b in zip(selected, top)]))
    return _save(method, samples, selected, out_dir, visual, extra, stats)


def replay(method, samples, run_dir, out_dir, visual=VISUAL):
    """The visual tokens the finished run `run_dir` of config method['source'] kept, saved as the selection of `method`.
    The run is only read (no `_read_jsonl`, which repairs a cut file in place)."""
    run_dir = Path(run_dir)
    source = read_json(run_dir / 'run.json')['config']
    if source['name'] != method['source']:
        raise ValueError(f'{run_dir} is a run of {source["name"]}, not of {method["source"]}')
    if source['keep'] != method['keep']:
        raise ValueError(f'{run_dir} keeps {source["keep"]} tokens, {method["name"]} needs {method["keep"]}')
    with open(run_dir / 'stages.jsonl', encoding='utf-8') as handle:
        stages = {r['id']: r['stages'] for r in map(json.loads, handle)}
    if set(stages) != {s['id'] for s in samples}:
        raise ValueError(f'{run_dir} does not hold the same questions: {len(stages)} for {len(samples)}')
    kept = []
    for sample in samples:
        ids = stages[sample['id']][0]['indices']
        if len(stages[sample['id']]) != 1 or len(ids) != method['keep'] or len(set(ids)) != len(ids) or not 0 <= min(ids) <= max(ids) < visual:
            raise ValueError(f'{sample["id"]}: expected one cut to {method["keep"]} distinct visual ids below {visual}')
        kept.append(sorted(ids))
    return _save(method, samples, np.array(kept, dtype=np.uint16), Path(out_dir), visual)


def _save(method, samples, selected, out_dir, visual, extra=None, more_stats=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f'{method["name"]}.npz.tmp'
    with open(tmp, 'wb') as handle:
        np.savez(handle, selected=selected, ids=np.array([s['id'] for s in samples]), **(extra or {}))
    os.replace(tmp, out_dir / f'{method["name"]}.npz')
    stats = dict(config=method, rows=len(samples), tokens_per_camera=(np.bincount(selected[selected != PAD] // (visual // 6), minlength=6) / len(samples)).tolist())
    if method.get('dynamic'):
        counts = (selected != PAD).sum(1)
        stats.update(tokens_min=int(counts.min()), tokens_mean=float(counts.mean()), tokens_max=int(counts.max()))
    stats.update(more_stats or {})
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


def reuse_open(store, samples, selected, source_dir):
    """Copy the answers of the open questions from the finished run `source_dir` (same policy, same questions) into `store`.
    Refused unless that run kept exactly the visual tokens selected here for each of them. Returns the number of rows copied."""
    source_dir = Path(source_dir)
    if not (source_dir / 'run.json').exists():
        raise ValueError(f'{source_dir} is not complete')
    other = read_json(source_dir / 'run.json')
    differ = [k for k in store.identity if k not in ('config', 'selection') and other.get(k) != store.identity[k]]
    if differ:
        raise ValueError(f'{source_dir} was generated with another {", ".join(differ)}')
    answers = {r['id']: r for r in _read_jsonl(source_dir / 'predictions.jsonl')}
    stages = {r['id']: r for r in _read_jsonl(source_dir / 'stages.jsonl')}
    if set(answers) != set(store.ids):
        raise ValueError(f'{source_dir} is not complete: {len(answers)}/{len(store.ids)} questions')
    rows = [(n, s['id']) for n, s in enumerate(samples) if not s['is_mcq']]
    for n, sample_id in rows:
        if stages[sample_id]['stages'][0]['indices'] != selected[n].tolist():
            raise ValueError(f'{source_dir} kept other visual tokens for {sample_id}')
    for _, sample_id in rows:
        if sample_id not in store.done:
            store.put(sample_id, dict(answers[sample_id], **{k: stages[sample_id][k] for k in ('stages', 'layer_counts')}), answers[sample_id]['batch'])
    write_json(store.dir / 'reused.json', dict(source=str(source_dir), config=other['config']['name'], rows=len(rows), what='open questions'))
    return len(rows)


def _own_counts(result, ids, engine):
    """The records of one row of a `dynamic` run: the session filled its ids up to the longest row by repeating one."""
    per_view = engine.image_tokens // engine.views
    stage = dict(result['stages'][0], keep=len(ids), indices=ids, camera_counts=np.bincount(np.array(ids) // per_view, minlength=engine.views).tolist())
    return dict(result, stages=[stage], layer_counts=[len(ids)] * len(result['layer_counts']))


def run(engine, source, samples, method, out_dir, batch_size, monitor, selected=None, env=None, log=print, max_batches=None, reuse=None):
    """Generate `method` for every sample not yet in `out_dir`. `selected` [len(samples), keep]: family 'scores' only.
    `reuse`: folder of a finished run whose answers to the open questions are copied first (see `reuse_open`)."""
    if (method['family'] == 'scores') != (selected is not None) or (selected is not None and len(selected) != len(samples)):
        raise ValueError("family 'scores' needs one selection per sample; 'tfps' takes none")
    store = PruneStore(out_dir, [s['id'] for s in samples], identity(engine, source, method, selected))
    if reuse is not None:
        log(f'{reuse_open(store, samples, selected, reuse)} open questions taken from {reuse}')
    pending = engine.encode_all([s for s in samples if s['id'] not in store.done])
    if batch_size > 1:
        pending.sort(key=lambda e: -len(e['ids']))
    log(f'{len(store.done)}/{len(samples)} done; generating {len(pending)} ({method["name"]}, {source.mode} mode, batch {batch_size})')
    batches = [pending[i:i + batch_size] for i in range(0, len(pending), batch_size)]
    if max_batches:
        batches = batches[:max_batches]
    if not batches:
        return store
    dynamic = method.get('dynamic', False)       # the session then needs room for the longest row
    size = dict(method, keep=int((selected != PAD).sum(1).max())) if dynamic else method
    session = SelectionSession(engine.model.language_model, size, batch_capacity=batch_size,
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
                        row['selected'] = selected[number][selected[number] != PAD].tolist()
                    rows.append(row)
                features = source.visual(entries)['visual_features']
                features = features.reshape(len(entries), engine.image_tokens, features.shape[-1])
                results = generate_batch(session, engine.tokenizer, rows, features, eos_id=engine.eos_id, pad_id=engine.pad_id,
                                         max_new_tokens=engine.max_new_tokens, min_new_tokens=engine.min_new_tokens)
                if dynamic:
                    results = [_own_counts(result, row['selected'], engine) for result, row in zip(results, rows)]
                for entry, result in zip(entries, results):
                    store.put(entry['sample']['id'], result, len(entries))
                done = index + 1
                if done % 10 == 0 or done == len(batches):
                    log(f'{done}/{len(batches)} batches ({len(store.done)}/{len(samples)} rows)')
    finally:
        session.close()
    return store
