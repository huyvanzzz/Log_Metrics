"""GPU subprocess worker: 24-layer test mean-query extraction and multi-layer sequential Top-K benchmark."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import threading
import time

import numpy as np

from internvl_benchmark.store import atomic_json, read_json, read_jsonl
from internvl_map_predictor.extract import run_extraction_chunks
from .config import config_name


def _status_writer(status_path: Path, phase: str, rank: int, attempt: str):
    lock = threading.Lock()
    current = dict(
        state='starting',
        stage='init',
        phase=phase,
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

    threading.Thread(target=hb, daemon=True).start()
    return write_status, stop_event


def _setup_cuda():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for GPU worker')
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _load_llm(model_dir: str):
    from internvl_analysis.checkpoint import load_merged

    model = load_merged(model_dir, 'cuda:0')
    model.eval().requires_grad_(False)
    if hasattr(model, 'gradient_checkpointing_disable'):
        model.gradient_checkpointing_disable()
    return model


def _run_extract_test(root: Path, rank: int, write_status):
    from internvl_benchmark.cache import CacheReader

    _setup_cuda()
    run = read_json(root / 'run.json')
    execution = read_json(root / 'execution.json')

    write_status(stage='loading_model')
    model = _load_llm(execution['model_dir'])
    reader = CacheReader(execution['cache_receipt'])
    rows = read_jsonl(root / 'test_inputs.jsonl')
    sched = read_json(root / 'test_extract_schedule.json')
    chunk_starts = [int(s) for s in sched['shards'][rank]]

    write_status(state='running', stage='extract_test')
    run_extraction_chunks(
        root / 'attention_24layer' / 'test_chunks',
        rows,
        chunk_starts,
        int(run['extract_chunk_size']),
        model,
        reader,
        batch_size=int(run['extract_batch_size']),
        progress=lambda **kw: write_status(state='running', stage='extract_test', **kw),
    )


def _run_benchmark_layers(root: Path, rank: int, attempt: str, write_status):
    from transformers import AutoTokenizer

    from internvl_benchmark.cache import CacheReader
    from internvl_map_qcts.worker import execute_config
    from internvl_topk_benchmark.preflight import numerical_preflight

    _setup_cuda()
    run = read_json(root / 'run.json')
    execution = read_json(root / 'execution.json')
    sched = read_json(root / 'benchmark_schedule.json')
    assigned_layers = [int(l) for l in sched['shards'][rank]]
    if not assigned_layers:
        return

    top_k = int(run['top_k'])
    batch_size = int(run['batch_size'])

    write_status(stage='loading_model')
    model = _load_llm(execution['model_dir'])
    tokenizer = AutoTokenizer.from_pretrained(
        execution['model_dir'],
        trust_remote_code=True,
        use_fast=False,
        local_files_only=True,
    )
    reader = CacheReader(execution['cache_receipt'])
    rows = read_jsonl(root / 'test_inputs.jsonl')

    first_cname = config_name(assigned_layers[0], top_k)
    first_sel = np.load(root / 'configs' / first_cname / 'selection.npy', mmap_mode='r')
    if first_sel.shape != (len(rows), top_k):
        raise ValueError(f'{first_cname}: selection shape {first_sel.shape} != {(len(rows), top_k)}')

    if run.get('run_preflight', True):
        write_status(stage=f'preflight:{first_cname}')
        pf_report = numerical_preflight(
            model,
            tokenizer,
            rows,
            reader,
            first_sel,
            batch_size,
            progress=lambda detail: write_status(stage=f'preflight:{detail}'),
        )
        atomic_json(root / f'preflight_rank{rank}_{first_cname}.json', pf_report)

    write_status(state='ready', stage='waiting_go')
    go_file = root / 'go.json'
    while not go_file.exists():
        time.sleep(0.5)

    completed_offset = 0
    for idx, layer in enumerate(assigned_layers, start=1):
        cname = config_name(layer, top_k)
        sel = np.load(root / 'configs' / cname / 'selection.npy', mmap_mode='r')
        if sel.shape != (len(rows), top_k):
            raise ValueError(f'{cname}: selection shape {sel.shape} != {(len(rows), top_k)}')
        tag = f'{cname} ({idx}/{len(assigned_layers)})'
        write_status(state='running', stage=tag, processed=completed_offset)
        done_layer = execute_config(
            root,
            config_name=cname,
            batch_size=batch_size,
            k=top_k,
            rows=rows,
            selection=sel,
            model=model,
            tokenizer=tokenizer,
            reader=reader,
            attempt=attempt,
            rank=rank,
            progress=lambda processed=0, **_kw: write_status(
                state='running', stage=tag, processed=completed_offset + int(processed)
            ),
        )
        completed_offset += int(done_layer)
        write_status(state='running', stage=tag, processed=completed_offset)


def run_worker(root_dir: str, phase: str, rank: int, attempt: str):
    root = Path(root_dir).resolve()
    status_path = root / f'status_{phase}_rank{rank}.json'
    write_status, stop_event = _status_writer(status_path, phase, rank, attempt)
    try:
        if phase == 'extract_test':
            _run_extract_test(root, rank, write_status)
        elif phase == 'benchmark_layers':
            _run_benchmark_layers(root, rank, attempt, write_status)
        else:
            raise ValueError(f'Unknown worker phase: {phase}')
        write_status(state='done', stage='done')
    except BaseException as exc:
        write_status(state='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        stop_event.set()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--phase', required=True, choices=('extract_test', 'benchmark_layers'))
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    run_worker(args.root, args.phase, args.rank, args.attempt)


if __name__ == '__main__':
    main()
