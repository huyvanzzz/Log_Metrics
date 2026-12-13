"""2-GPU workers for Stage 1 (last-token PriorTR score extraction on selected layers) and Stage 2 (before-block0 Top-K generation)."""
import argparse
import contextlib
import math
import os
from pathlib import Path
import threading
import time

import numpy as np
from filelock import FileLock

from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from internvl_priortr_benchmark.data import read_selection
from .config import config_name, shard_indices
from .storage import BatchStore, ScoreShard, compute_priortr_last_batch, read_run


def _numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)


def execute_score_batches(root, run, rank, rows, model, reader, progress=lambda **k: None, *, operations=None):
    """Extract Q (img_end+1 '\\n') and P_last (last prompt token '-1') on ONLY run['experiment']['layers']."""
    ops = dict(operations or {})
    if 'fuse' not in ops:
        from internvl_benchmark.adapter import fuse_and_compact
        ops['fuse'] = fuse_and_compact
    if 'replay' not in ops:
        from internvl_analysis.collector import collect_replay_attention
        ops['replay'] = collect_replay_attention

    exp = run['experiment']
    indices = shard_indices(exp['count'], rank, 2)
    batch_size = int(exp['batch_size'])
    layers = list(exp['layers'])
    shard = ScoreShard(root, run, rank)

    for local in range(0, len(indices), batch_size):
        ids = indices[local:local + batch_size]
        if all(i in shard.done for i in range(local, local + len(ids))):
            progress(stage='scores', processed=local + len(ids))
            continue
        if any(i in shard.done for i in range(local, local + len(ids))):
            raise ValueError('Partial score batch commit')

        batch_rows = [rows[i] for i in ids]
        projected = [reader[r['feature_index']] for r in batch_rows]
        if operations is None and any(np.asarray(a).shape != (6, 256, 2048) or np.asarray(a).dtype != np.float16
                                      or not np.isfinite(a).all() for a in projected):
            raise ValueError('Invalid projected cache batch')

        fused = ops['fuse'](model, batch_rows, projected)
        width = int(fused['attention_mask'].shape[1])

        image_positions = []
        prior_queries = []
        last_queries = []
        for row in batch_rows:
            length = len(row['input_ids'])
            offset = width - length
            image_positions.append([offset + int(p) for p in row['image_positions']])
            prior_queries.append([offset + int(row['prior_pos'])])
            last_queries.append([offset + length - 1])  # last prompt token (-1)

        progress(stage='scores_batch', processed=local)
        attn_out = ops['replay'](
            model,
            fused,
            prior_queries,
            image_positions,
            layer_ids=layers,
            query_groups={'posterior_last': last_queries},
            query_chunk_size=int(exp.get('query_chunk_size', 16)),
        )
        raw_q = _numpy(attn_out['visual']).astype(np.float32, copy=False)
        raw_p_last = _numpy(attn_out['targets']['posterior_last']).astype(np.float32, copy=False)
        shard.commit(local, compute_priortr_last_batch(raw_q, raw_p_last, eps=float(exp['eps'])))
        progress(stage='scores', processed=local + len(ids))

    progress(stage='done', processed=len(indices))


def execute_bench_task(root, run, task, rows, model, tokenizer, cache, attempt, *, rank=0,
                       generate_fn=None, progress=lambda **k: None, check=lambda: None):
    """Offline before-block0 Top-K generation using precomputed S_last selections."""
    if generate_fn is None:
        from internvl_topk_benchmark.generation import generate_batch as generate_fn

    root = Path(root)
    layer = task['layer']
    starts = list(task['batch_starts'])
    finalize = bool(task.get('finalize_in_worker', True))
    store = BatchStore(root, run, layer)
    exp = run['experiment']
    folder = store.folder
    selection = read_selection(folder, len(rows), exp['k'])

    torch = None
    device = None
    if model is not None:
        import torch
        device = next(model.parameters()).device
    on_cuda = device is not None and device.type == 'cuda'

    def sync():
        if on_cuda:
            torch.cuda.synchronize(device)

    guard = FileLock(str(folder / 'config.lock'), timeout=0) if finalize else contextlib.nullcontext()
    processed = 0
    with guard:
        sync()
        if on_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        started_task = time.monotonic()
        for start in starts:
            check()
            old = store.load(start)
            if old is not None:
                processed += len(old['rows'])
                progress(layer=layer, processed=processed, stage='generation', resumed=True)
                continue
            sync()
            began = time.monotonic()
            progress(layer=layer, processed=processed, stage='generation', batch_start=time.time())
            batch = [dict(r, selection=selection[start + i].tolist())
                     for i, r in enumerate(rows[start:start + exp['batch_size']])]
            features = [cache[r['feature_index']] for r in batch]
            if any(np.asarray(a).shape != (6, 256, 2048) or np.asarray(a).dtype != np.float16
                   or not np.isfinite(a).all() for a in features):
                raise ValueError('Invalid projected cache batch')
            generated = generate_fn(model, tokenizer, batch, features)
            if len(generated) != len(batch):
                raise ValueError('Generation count differs')
            records = [dict(value, sample_id=r['sample_id'], eval_id=r['eval_id'],
                            question=r['question'], reference=r['answer'])
                       for r, value in zip(batch, generated)]
            store.commit(start, records, dict(attempt=attempt, rank=rank, seconds=time.monotonic() - began))
            sync()
            atomic_json(folder / 'attempts' / f'{attempt}-{start:06d}.json',
                        dict(start=start, end=start + len(batch), seconds=time.monotonic() - began))
            processed += len(batch)
            progress(layer=layer, processed=processed, stage='generation', batch_start=None)
            del features, batch, generated
        seconds = time.monotonic() - started_task
        if finalize:
            result = store.complete_rows()
            atomic_jsonl(folder / 'predictions.jsonl', result)
            atomic_json(folder / 'complete.json', dict(fingerprint=store.fingerprint, count=len(result),
                                                       predictions_sha256=digest(folder / 'predictions.jsonl')))
        peak = int(torch.cuda.max_memory_allocated(device)) if on_cuda else 0
    progress(layer=layer, processed=processed, stage='config_done', peak_vram_bytes=peak)
    return dict(layer=layer, processed=processed, seconds=seconds, peak_vram_bytes=peak, batch_count=len(starts))


def _load_model_and_data(root):
    import torch
    from internvl_benchmark.cache import CacheReader
    from transformers import AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    execution = read_json(root / 'execution.json')
    if execution.get('is_merged', True):
        from internvl_analysis.checkpoint import load_merged
        model = load_merged(execution['model_dir'], 'cuda:0')
    else:
        from internvl_benchmark.adapter import build_adapter, load_llm
        model = build_adapter(load_llm(execution['model_dir'], 'cuda:0')).requires_grad_(False)
    model.eval().requires_grad_(False)
    if hasattr(model, 'gradient_checkpointing_disable'):
        model.gradient_checkpointing_disable()
    tokenizer = AutoTokenizer.from_pretrained(execution['model_dir'], trust_remote_code=True, use_fast=False, local_files_only=True)
    reader = CacheReader(execution['cache_receipt'])
    rows = read_jsonl(root / 'inputs.jsonl')
    return model, tokenizer, reader, rows


def run_worker(root, stage, rank, attempt):
    root = Path(root)
    run = read_run(root)
    status_file = root / f'status_{stage}_{rank}.json'
    status = dict(stage_kind=stage, rank=rank, attempt=attempt, state='loading', stage='loading_model',
                  processed=0, done_questions=0, completed_layers=[], heartbeat=time.time(), pid=os.getpid())
    lock = FileLock(str(root / f'worker_{stage}_{rank}.lock'), timeout=0)
    with lock:
        stop = threading.Event()
        guard = threading.Lock()

        def update(**val):
            with guard:
                status.update(val, heartbeat=time.time())
                atomic_json(status_file, status)

        def heartbeat():
            while not stop.wait(5):
                update()

        update()
        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            model, tokenizer, reader, rows = _load_model_and_data(root)
            if stage == 'scores':
                update(state='ready', stage='waiting_go')
                while not (root / 'attempts' / attempt / 'go.json').exists():
                    time.sleep(0.5)
                update(state='running', stage='scores')
                execute_score_batches(root, run, rank, rows, model, reader,
                                      progress=lambda **v: update(state='running', done_questions=v.get('processed', 0), **v))
                update(state='done', stage='done')
                return

            # Stage 2: offline before-block0 Top-K generation
            schedule = read_json(root / 'attempts' / attempt / 'schedule.json')
            tasks = schedule['tasks'][rank]
            k = run['experiment']['k']
            from internvl_topk_benchmark.preflight import numerical_preflight
            first_sel = read_selection(root / 'configs' / config_name(tasks[0]['layer'], k), len(rows), k)
            report = numerical_preflight(model, tokenizer, rows, reader, first_sel, run['experiment']['batch_size'],
                                         progress=lambda detail: update(stage='preflight', detail=detail))
            atomic_json(root / 'attempts' / attempt / f'preflight{rank}.json', report)
            update(state='ready', stage='preflight_passed')
            while not (root / 'attempts' / attempt / 'go.json').exists():
                time.sleep(0.5)
            update(state='running')
            done_before = 0
            for task in tasks:
                base = done_before

                def progress(**val):
                    update(done_questions=base + val.get('processed', 0), **val)

                res = execute_bench_task(root, run, task, rows, model, tokenizer, reader, attempt,
                                         rank=rank, progress=progress)
                done_before += res['processed']
                atomic_json(root / 'attempts' / attempt / f'timing{rank}_{task["layer"]}.json',
                            dict(layer=task['layer'], rank=rank, mode=schedule['mode'],
                                 question_count=res['processed'], seconds=res['seconds'],
                                 peak_vram_bytes=res['peak_vram_bytes']))
                update(completed_layers=[*status['completed_layers'], task['layer']], done_questions=done_before)
            update(state='done', stage='done')
        except BaseException as exc:
            update(state='failed', stage='failed', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            stop.set()
            thread.join(timeout=6)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True)
    p.add_argument('--stage', choices=('scores', 'benchmark'), required=True)
    p.add_argument('--rank', type=int, choices=(0, 1), required=True)
    p.add_argument('--attempt', required=True)
    a = p.parse_args()
    run_worker(a.output, a.stage, a.rank, a.attempt)


if __name__ == '__main__':
    main()
