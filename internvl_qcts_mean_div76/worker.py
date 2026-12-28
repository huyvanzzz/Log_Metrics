"""GPU worker for Oracle QCTS-mean_div76: extract_ref, select, benchmark."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import threading
import time

import numpy as np

from internvl_benchmark.store import atomic_json, read_json, read_jsonl
from internvl_map_predictor.extract import _atomic_npy, run_extraction_chunks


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

    thread = threading.Thread(target=hb, daemon=True)
    thread.start()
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


def _run_extract_ref(root: Path, rank: int, write_status):
    from internvl_benchmark.cache import CacheReader

    _setup_cuda()
    run = read_json(root / 'run.json')
    execution = read_json(root / 'execution.json')

    write_status(stage='loading_model')
    model = _load_llm(execution['model_dir'])
    reader = CacheReader(execution['cache_receipt'])
    rows = read_jsonl(root / 'test_ref_inputs.jsonl')
    sched = read_json(root / 'ref_schedule.json')
    chunk_starts = [int(s) for s in sched['shards'][rank]]

    write_status(state='running', stage='extract_ref')
    run_extraction_chunks(
        root / 'attention_24layer' / 'ref_chunks',
        rows,
        chunk_starts,
        int(run['extract_chunk_size']),
        model,
        reader,
        batch_size=int(run['extract_batch_size']),
        progress=lambda **kw: write_status(state='running', stage='extract_ref', **kw),
    )


def _run_select(root: Path, write_status):
    from internvl_benchmark.cache import CacheReader
    from internvl_div_ablation.selection import select_diversity_all

    _setup_cuda()
    run = read_json(root / 'run.json')
    execution = read_json(root / 'execution.json')
    reader = CacheReader(execution['cache_receipt'])

    cname = run['config_name']
    k = int(run['k'])
    k0 = int(run['k0'])
    p_star = np.load(root / 'qcts' / 'p_star.npy')
    frame_indices = np.load(root / 'test_frame_indices.npy')

    write_status(state='running', stage=f'select_{cname}')
    sel = select_diversity_all(
        p_star,
        frame_indices,
        reader,
        k=k,
        k0=k0,
        desc=f'Diversity {cname} (K={k}, K0={k0})',
        use_gpu=True,
    )
    cdir = root / 'configs' / cname
    cdir.mkdir(parents=True, exist_ok=True)
    _atomic_npy(cdir / 'selection.npy', sel)

    top_k_idx = np.argsort(-p_star, axis=-1, kind='stable')[:, :k]
    overlaps = [len(set(a.tolist()).intersection(b.tolist())) for a, b in zip(top_k_idx, sel)]
    atomic_json(
        root / 'configs' / 'selection_stats.json',
        dict(
            config=cname,
            count=int(len(frame_indices)),
            k=k,
            k0=k0,
            mean_overlap_vs_topk=round(float(np.mean(overlaps)) if overlaps else 0.0, 3),
        ),
    )
    write_status(processed=len(frame_indices))


def _run_benchmark(root: Path, rank: int, attempt: str, write_status):
    from transformers import AutoTokenizer

    from internvl_benchmark.cache import CacheReader
    from internvl_map_qcts.worker import execute_config
    from internvl_topk_benchmark.preflight import numerical_preflight

    _setup_cuda()
    run = read_json(root / 'run.json')
    execution = read_json(root / 'execution.json')
    cname = run['config_name']
    k = int(run['k'])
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
    selection = np.load(root / 'configs' / cname / 'selection.npy', mmap_mode='r')
    if selection.shape != (len(rows), k):
        raise ValueError(f'Selection shape mismatch: {selection.shape} vs ({len(rows)}, {k})')

    if run.get('run_preflight', False):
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
        atomic_json(root / f'preflight_rank{rank}_{cname}.json', pf_report)

    write_status(state='ready', stage='waiting_go')
    go_file = root / 'go.json'
    while not go_file.exists():
        time.sleep(0.5)

    write_status(state='running', stage='generation')
    sched = read_json(root / 'shard_schedule.json')
    shard_starts = [int(s) for s in sched['shards'][rank]]

    execute_config(
        root,
        config_name=cname,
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


def run_worker(root_dir: str, phase: str, rank: int, attempt: str):
    root = Path(root_dir).resolve()
    status_path = root / f'status_{phase}_rank{rank}.json'
    write_status, stop_event = _status_writer(status_path, phase, rank, attempt)
    try:
        if phase == 'extract_ref':
            _run_extract_ref(root, rank, write_status)
        elif phase == 'select':
            _run_select(root, write_status)
        elif phase == 'benchmark':
            _run_benchmark(root, rank, attempt, write_status)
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
    parser.add_argument('--phase', required=True, choices=('extract_ref', 'select', 'benchmark'))
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    run_worker(args.root, args.phase, args.rank, args.attempt)


if __name__ == '__main__':
    main()
