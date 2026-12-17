"""2-GPU parallel worker: GPU 0 runs QCTS_top64, GPU 1 runs QCTS_div64 (with numerical_preflight)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import threading
import time

import numpy as np

from internvl_benchmark.store import atomic_json, atomic_jsonl, read_json, read_jsonl


def _batch_file(batches_dir: Path, start: int) -> Path:
    return batches_dir / f'batch_{int(start):06d}.jsonl'


def _timing_file(batches_dir: Path, start: int) -> Path:
    return batches_dir / f'batch_{int(start):06d}.timing.json'


def execute_config(
    root,
    *,
    config_name: str,
    batch_size: int,
    k: int,
    rows: list[dict],
    selection: np.ndarray,
    model,
    tokenizer,
    reader,
    attempt: str,
    rank: int = 0,
    batch_starts: list[int] | None = None,
    generate_fn=None,
    progress=lambda **kw: None,
) -> int:
    if generate_fn is None:
        from internvl_topk_benchmark.generation import generate_batch as generate_fn

    root = Path(root)
    batches_dir = root / 'configs' / config_name / 'batches'
    batches_dir.mkdir(parents=True, exist_ok=True)

    torch = None
    device = None
    if model is not None:
        import torch

        device = next(model.parameters()).device
    on_cuda = device is not None and device.type == 'cuda'

    def sync():
        if on_cuda:
            torch.cuda.synchronize(device)

    starts = (
        list(range(0, len(rows), batch_size))
        if batch_starts is None
        else [int(s) for s in batch_starts]
    )
    processed = 0
    for start in starts:
        bfile = _batch_file(batches_dir, start)
        tfile = _timing_file(batches_dir, start)
        if bfile.exists() and tfile.exists():
            old = read_jsonl(bfile)
            processed += len(old)
            progress(stage='generation', config=config_name, processed=processed)
            continue

        batch_rows = rows[start:start + batch_size]
        batch = [
            dict(r, selection=selection[start + i].tolist())
            for i, r in enumerate(batch_rows)
        ]
        projected = [reader[r['feature_index']] for r in batch]

        sync()
        t0 = time.monotonic()
        generated = generate_fn(model, tokenizer, batch, projected)
        sync()
        elapsed = time.monotonic() - t0

        if len(generated) != len(batch):
            raise ValueError('generate_fn returned unexpected batch length')
        records = [
            dict(
                value,
                sample_id=r.get('sample_id', f"eval-{r['eval_id']}"),
                eval_id=r['eval_id'],
                question=r.get('question', ''),
                reference=r.get('answer', r.get('reference', '')),
            )
            for r, value in zip(batch, generated)
        ]
        atomic_jsonl(bfile, records)
        atomic_json(
            tfile,
            dict(
                start=int(start),
                count=len(records),
                elapsed_s=float(elapsed),
                rank=int(rank),
                attempt=str(attempt),
                k=int(k),
            ),
        )
        processed += len(records)
        progress(stage='generation', config=config_name, processed=processed)

    return processed


def run_worker(root_dir: str, rank: int, config_name: str, attempt: str):
    root = Path(root_dir).resolve()
    status_path = root / f'status_rank{rank}.json'
    lock = threading.Lock()
    current = dict(
        state='starting',
        stage='loading_model',
        config=config_name,
        rank=int(rank),
        attempt=str(attempt),
        pid=os.getpid(),
        processed=0,
        heartbeat=time.time(),
    )

    def write_status(**updates):
        with lock:
            current.update(updates)
            current['heartbeat'] = time.time()
            atomic_json(status_path, dict(current))

    stop_event = threading.Event()

    def hb():
        while not stop_event.wait(10):
            write_status()

    hb_thread = threading.Thread(target=hb, daemon=True)
    hb_thread.start()

    try:
        import torch
        from transformers import AutoTokenizer

        from internvl_analysis.checkpoint import load_merged
        from internvl_benchmark.cache import CacheReader
        from internvl_topk_benchmark.preflight import numerical_preflight

        write_status(stage='loading_model')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required for GPU worker')
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        run = read_json(root / 'run.json')
        execution = read_json(root / 'execution.json')
        k = int(run['k'])
        batch_size = int(run['batch_size'])

        model = load_merged(execution['model_dir'], 'cuda:0')
        model.eval().requires_grad_(False)
        if hasattr(model, 'gradient_checkpointing_disable'):
            model.gradient_checkpointing_disable()
        tokenizer = AutoTokenizer.from_pretrained(
            execution['model_dir'],
            trust_remote_code=True,
            use_fast=False,
            local_files_only=True,
        )
        reader = CacheReader(execution['cache_receipt'])
        rows = read_jsonl(root / 'inputs.jsonl')
        selection = np.load(root / 'configs' / config_name / 'selection.npy', mmap_mode='r')
        if selection.shape != (len(rows), k):
            raise ValueError(
                f'Selection shape mismatch: {selection.shape} vs ({len(rows)}, {k})'
            )

        if run.get('run_preflight', True):
            write_status(stage='preflight')
            pf_report = numerical_preflight(
                model,
                tokenizer,
                rows,
                reader,
                selection,
                batch_size,
                progress=lambda detail: write_status(stage=f'preflight:{detail}'),
            )
            atomic_json(root / f'preflight_rank{rank}_{config_name}.json', pf_report)

        write_status(state='ready', stage='waiting_go')
        go_file = root / 'go.json'
        while not go_file.exists():
            time.sleep(0.5)

        write_status(state='running', stage='generation')
        shard_starts = None
        sched_path = root / 'shard_schedule.json'
        if sched_path.exists():
            sched = read_json(sched_path)
            if sched.get('config') == config_name and rank < len(sched.get('shards', [])):
                shard_starts = [int(s) for s in sched['shards'][rank]]

        execute_config(
            root,
            config_name=config_name,
            batch_size=batch_size,
            k=k,
            rows=rows,
            selection=selection,
            model=model,
            tokenizer=tokenizer,
            reader=reader,
            attempt=attempt,
            rank=rank,
            batch_starts=shard_starts,
            progress=lambda **kw: write_status(state='running', **kw),
        )
        write_status(state='done', stage='done')
    except BaseException as exc:
        write_status(state='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        stop_event.set()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    run_worker(args.root, args.rank, args.config, args.attempt)


if __name__ == '__main__':
    main()
