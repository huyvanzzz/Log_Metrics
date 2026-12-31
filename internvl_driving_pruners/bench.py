"""Benchmark worker: build each method's plan, generate the test split, journal batches."""
import contextlib
from pathlib import Path
import time

import numpy as np

from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl

from .common import TOKENS_PER_VIEW
from .config import average_retention


def build_plan(config, model, device, mv_log=None, root=None):
    method = config['method']
    if method in ('full', 'hawk_ablation'):
        return {}
    if method == 'hawk':
        from .hawk import make_plan
        return make_plan(config['weights'], config['total_tokens'])
    if method == 'prune2drive':
        from .prune2drive import make_plan, view_counts
        counts = view_counts(config['ratios'], config['budget'])
        return make_plan(config['layer'], counts)
    if method == 'mvpruner':
        from .mvpruner import make_plan
        return make_plan(config['stage1_layer'], config['stage2_layer'], config['k1_total'], config['k2_total'],
                         relevance_norm=config['relevance_norm'], log=mv_log)
    if method == 'map':
        from .map_method import load_predictor, make_plan
        if digest(config['predictor']) != config['predictor_sha256']:
            raise ValueError('MAP predictor file changed since prepare')
        predictor, _ = load_predictor(config['predictor'], device)
        return make_plan(predictor, config.get('tokens_per_view'), mode=config['mode'], k0_ratio=config['k0_ratio'],
                         total_tokens=config.get('total_tokens'))
    if method == 'direct':
        from .direct import load_scores, make_plan
        return make_plan(load_scores(root, config['source']), read_jsonl(Path(root) / 'inputs.jsonl'),
                         config['total_tokens'], config['k0'])
    if method == 'prunesid':
        from .prunesid import load_selection, make_plan
        return make_plan(load_selection(root, config)['frames'])
    raise ValueError(method)


def ablation(config, model, rows):
    """HAWK head-weight measurement: one head blind to the visual tokens; a no-op for every other method."""
    if config['method'] != 'hawk_ablation':
        return contextlib.nullcontext()
    from .hawk import ablate_head
    return ablate_head(model, rows, config['scope'], config['head'])


def _view_counts(ids, views):
    return np.bincount(np.asarray(ids, dtype=np.int64) // TOKENS_PER_VIEW, minlength=views).tolist()


def run_batch(model, tokenizer, rows, features, plan, *, max_new_tokens=512):
    """Generate one batch. Returns per-row records with kept-token diagnostics."""
    from internvl_benchmark.adapter import fuse_and_compact
    from .engine import generate, records
    # RoPE must cover every decode position (max_new_tokens may exceed the default 512, e.g. TPE on test_llama).
    fused = fuse_and_compact(model, rows, features, topk=False, rope_extra=max_new_tokens)
    generated, info = generate(model, fused, rows, plan, max_new_tokens=max_new_tokens)
    result = records(tokenizer, generated)
    visual = len(rows[0]['image_positions'])
    views = visual // TOKENS_PER_VIEW
    for i, rec in enumerate(result):
        stages = {str(layer): _view_counts(kept[i], views) for layer, kept in info['kept'].items() if kept[i] is not None}
        rec['kept_per_view'] = stages
        rec['kept_ids'] = {str(layer): kept[i] for layer, kept in info['kept'].items() if kept[i] is not None}
        rec['avg_retention'] = average_retention([[alive[i]] for alive in info['visual_alive']], visual)
    return result, info['selection_seconds']


def preflight(model, rows, cache, steps=8):
    """GPU parity: engine with a keep-all plan must generate the same tokens as native HF greedy."""
    from transformers import GenerationConfig
    from internvl_benchmark.adapter import fuse_and_compact
    from .engine import generate
    batch = rows[:2]
    fused = fuse_and_compact(model, batch, [cache[r['feature_index']] for r in batch], topk=False)
    width = fused['input_ids'].shape[1]
    config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=steps,
                              eos_token_id=92542, pad_token_id=2, use_cache=True)
    native = model.generate(**fused, generation_config=config)[:, width:].tolist()
    ours, _ = generate(model, fused, batch, {1: lambda ctx: None}, max_new_tokens=steps)
    ours = [ids[:len(n)] for ids, n in zip(ours, native)]
    if ours != native:
        raise RuntimeError(f'Engine/native generation mismatch: {ours} vs {native}')
    return dict(steps=steps, rows=len(batch), equal=True)


def execute_config(root, name, model, tokenizer, cache, *, update, check):
    import torch
    root = Path(root)
    run = read_json(root / 'run.json')
    rows = read_jsonl(root / 'inputs.jsonl')
    batch_size = run['experiment']['batch_size']
    folder = root / 'configs' / name
    config = read_json(folder / 'config.json')
    fingerprint = identity(dict(run=run['fingerprint'], config=config))
    device = next(model.parameters()).device
    mv_log = [] if config['method'] == 'mvpruner' else None
    plan = build_plan(config, model, device, mv_log, root=root)
    total = len(rows)
    cuda = device.type == 'cuda'

    def sync():
        if cuda:
            torch.cuda.synchronize(device)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    for start in range(0, total, batch_size):
        check()
        path = folder / 'batches' / f'{start:06d}.json'
        if path.exists():
            saved = read_json(path)
            if saved['fingerprint'] != fingerprint or identity(saved['rows']) != saved['sha256']:
                raise ValueError(f'Corrupt or foreign batch journal {path}')
            update(stage=name, processed=start + len(saved['rows']), total=total)
            continue
        batch = rows[start:start + batch_size]
        features = [cache[r['feature_index']] for r in batch]
        hidden = model.get_input_embeddings().weight.shape[1]
        if any(np.asarray(a).shape != (6, TOKENS_PER_VIEW, hidden) or np.asarray(a).dtype != np.float16 for a in features):
            raise ValueError('Invalid projected cache batch')
        if mv_log is not None:
            mv_log.clear()
        sync()
        started = time.perf_counter()
        with ablation(config, model, batch):
            result, selection_seconds = run_batch(model, tokenizer, batch, features, plan)
        sync()
        seconds = time.perf_counter() - started
        out = []
        for j, (row, rec) in enumerate(zip(batch, result)):
            item = dict(rec, sample_id=row['sample_id'], eval_id=row['eval_id'], question=row['question'],
                        reference=row['answer'])
            if mv_log:
                item['mvpruner_budget'] = mv_log[j]
            out.append(item)
        atomic_json(path, dict(fingerprint=fingerprint, start=start, rows=out, sha256=identity(out),
                               seconds=seconds, selection_seconds=selection_seconds))
        update(stage=name, processed=start + len(batch), total=total, detail=f'{seconds:.1f}s/batch')
    predictions = []
    for start in range(0, total, batch_size):
        predictions.extend(read_json(folder / 'batches' / f'{start:06d}.json')['rows'])
    if [p['eval_id'] for p in predictions] != [r['eval_id'] for r in rows]:
        raise ValueError('Prediction coverage/order mismatch')
    atomic_jsonl(folder / 'predictions.jsonl', predictions)
    atomic_json(folder / 'complete.json', dict(fingerprint=fingerprint, count=len(predictions),
                                               predictions_sha256=digest(folder / 'predictions.jsonl'),
                                               peak_vram_bytes=int(torch.cuda.max_memory_allocated(device)) if cuda else 0))
