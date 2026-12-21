"""2-GPU benchmark worker (one process per GPU). Logic copied from ``internvl_bias_swap.worker``.

Each rank generates its contiguous half of the test batches with the SGPrune token selection,
original RoPE positions and natural-EOS greedy decoding; finished batches are skipped on rerun.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from .runtime import StatusWriter, _store


def _batch_file(folder, start):
    return folder / f'batch_{int(start):06d}.jsonl'


def _timing_file(folder, start):
    return folder / f'batch_{int(start):06d}.timing.json'


def execute_shard(root, *, rows, selection, model, tokenizer, reader, batch_size, starts, attempt, rank,
                  generate_fn=None, progress=lambda **kw: None):
    """Generate the batches in ``starts`` (skipping finished ones). Returns the number of rows completed."""
    store = _store()
    if generate_fn is None:
        from internvl_topk_benchmark.generation import generate_batch as generate_fn
    folder = Path(root) / 'benchmark' / 'batches'
    folder.mkdir(parents=True, exist_ok=True)
    torch = None
    on_cuda = False
    if model is not None:
        import torch
        device = next(model.parameters()).device
        on_cuda = device.type == 'cuda'
    processed = 0
    for start in starts:
        batch_file, timing_file = _batch_file(folder, start), _timing_file(folder, start)
        if batch_file.exists() and timing_file.exists():
            processed += len(store.read_jsonl(batch_file))
            progress(stage='generation', processed=processed)
            continue
        batch = [dict(r, selection=selection[start + i].tolist()) for i, r in enumerate(rows[start:start + batch_size])]
        projected = [reader[r['feature_index']] for r in batch]
        if on_cuda:
            torch.cuda.synchronize(device)
        t0 = time.monotonic()
        generated = generate_fn(model, tokenizer, batch, projected)
        if on_cuda:
            torch.cuda.synchronize(device)
        elapsed = time.monotonic() - t0
        if len(generated) != len(batch):
            raise ValueError('generate_fn returned an unexpected batch length')
        records = [dict(value, sample_id=r['sample_id'], eval_id=r['eval_id'], question=r.get('question', ''),
                        reference=r.get('answer', r.get('reference', ''))) for r, value in zip(batch, generated)]
        store.atomic_jsonl(batch_file, records)
        store.atomic_json(timing_file, dict(start=int(start), count=len(records), elapsed_s=float(elapsed),
                                            rank=int(rank), attempt=str(attempt)))
        processed += len(records)
        progress(stage='generation', processed=processed)
    return processed


def run_worker(root_dir, rank, attempt):
    root = Path(root_dir).resolve()
    store = _store()
    status = StatusWriter(root / f'status_bench_rank{rank}.json', state='starting', stage='loading_model', rank=int(rank),
                          attempt=str(attempt), processed=0).start()
    try:
        import torch
        from transformers import AutoTokenizer
        from internvl_analysis.checkpoint import load_merged
        from internvl_benchmark.cache import CacheReader
        from internvl_topk_benchmark.preflight import numerical_preflight
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required for the benchmark worker')
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        run = store.read_json(root / 'run.json')
        execution = store.read_json(root / 'execution.json')
        batch_size, k = int(run['batch_size']), int(run['k'])
        model = load_merged(execution['model_dir'], 'cuda:0')
        model.eval().requires_grad_(False)
        tokenizer = AutoTokenizer.from_pretrained(execution['model_dir'], trust_remote_code=True, use_fast=False,
                                                  local_files_only=True)
        reader = CacheReader(execution['cache_receipt'])
        rows = store.read_jsonl(root / 'inputs.jsonl')
        selection = np.load(root / 'selection.npy', mmap_mode='r')
        if selection.shape != (len(rows), k) or selection.dtype != np.uint16:
            raise ValueError(f'Selection mismatch: {selection.shape} {selection.dtype} vs ({len(rows)}, {k}) uint16')
        if run.get('run_preflight', True):
            status.update(stage='preflight')
            report = numerical_preflight(model, tokenizer, rows, reader, selection, batch_size,
                                         progress=lambda detail: status.update(stage=f'preflight:{detail}'))
            store.atomic_json(root / f'preflight_rank{rank}.json', report)
        status.update(state='ready', stage='waiting_go')
        while not (root / 'go.json').exists():
            time.sleep(0.5)
        schedule = store.read_json(root / 'shard_schedule.json')
        starts = [int(s) for s in schedule['shards'][rank]]
        status.update(state='running', stage='generation')
        execute_shard(root, rows=rows, selection=selection, model=model, tokenizer=tokenizer, reader=reader,
                      batch_size=batch_size, starts=starts, attempt=attempt, rank=rank,
                      progress=lambda **kw: status.update(state='running', **kw))
        status.update(state='done', stage='done')
    except BaseException as exc:
        status.update(state='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        status.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    run_worker(args.root, args.rank, args.attempt)


if __name__ == '__main__':
    main()
