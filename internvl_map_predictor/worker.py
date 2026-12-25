"""GPU subprocess worker for full online MAP: extract_ref, extract_train, train, predict_and_select, benchmark."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import threading
import time

import numpy as np

from internvl_benchmark.store import atomic_json, read_json, read_jsonl
from .extract import _atomic_npy, run_extraction_chunks
from .model import load_predictor, predict_test_attention, train_predictor


def _status_writer(status_path: Path, phase: str, rank: int, attempt: str, config_name: str = ''):
    lock = threading.Lock()
    current = dict(
        state='starting',
        stage='init',
        phase=phase,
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


def _load_packed(npz_path: Path, prefix: str) -> dict[str, np.ndarray]:
    data = np.load(npz_path)
    return dict(
        offsets=data[f'{prefix}_offsets'],
        local_ids=data[f'{prefix}_local_ids'],
        q_positions=data[f'{prefix}_q_positions'],
        image_positions=data[f'{prefix}_image_positions'],
    )


def _run_extract_phase(root: Path, phase: str, rank: int, write_status):
    from internvl_benchmark.cache import CacheReader

    _setup_cuda()
    run = read_json(root / 'run.json')
    execution = read_json(root / 'execution.json')

    is_ref = phase == 'extract_ref'
    rows_path = root / ('ref_inputs.jsonl' if is_ref else 'train_inputs.jsonl')
    sched_path = root / ('ref_schedule.json' if is_ref else 'train_schedule.json')
    chunks_dir = root / 'attention_24layer' / ('ref_chunks' if is_ref else 'train_chunks')

    write_status(stage='loading_model')
    model = _load_llm(execution['model_dir'])
    reader = CacheReader(execution['cache_receipt'])
    rows = read_jsonl(rows_path)
    sched = read_json(sched_path)
    chunk_starts = [int(s) for s in sched['shards'][rank]]

    write_status(state='running', stage=phase)
    run_extraction_chunks(
        chunks_dir,
        rows,
        chunk_starts,
        int(run['extract_chunk_size']),
        model,
        reader,
        batch_size=int(run['extract_batch_size']),
        progress=lambda **kw: write_status(state='running', stage=phase, **kw),
    )


def _run_train_phase(root: Path, write_status):
    from internvl_benchmark.cache import CacheReader

    _setup_cuda()
    run = read_json(root / 'run.json')
    execution = read_json(root / 'execution.json')
    reader = CacheReader(execution['cache_receipt'])

    npz_path = root / 'predictor_inputs.npz'
    npz = np.load(npz_path)
    train_packed = _load_packed(npz_path, 'train')
    embedding = np.load(root / 'embedding.npy')
    split = np.load(root / 'split.npy')
    frame_indices = npz['train_frame_indices']

    write_status(state='running', stage='training')
    train_predictor(
        root / 'predictor',
        train_packed=train_packed,
        embedding_table=embedding,
        frame_indices=frame_indices,
        p_star_path=root / 'qcts' / 'p_star.npy',
        split=split,
        cache_reader=reader,
        predictor_cfg=run['predictor_cfg'],
        train_cfg=run['train_cfg'],
        device='cuda:0',
        progress=lambda **kw: write_status(state='running', **kw),
    )


def _run_predict_and_select_phase(root: Path, write_status):
    from internvl_benchmark.cache import CacheReader
    from internvl_div_ablation.selection import select_diversity_all

    _setup_cuda()
    run = read_json(root / 'run.json')
    execution = read_json(root / 'execution.json')
    reader = CacheReader(execution['cache_receipt'])

    npz_path = root / 'predictor_inputs.npz'
    npz = np.load(npz_path)
    test_packed = _load_packed(npz_path, 'test')
    test_frame_indices = npz['test_frame_indices']
    embedding = np.load(root / 'embedding.npy')

    write_status(state='running', stage='predict_test')
    model, _meta = load_predictor(root / 'predictor' / 'best_predictor.pt', device='cuda:0')
    p_hat = predict_test_attention(
        model,
        test_packed,
        embedding,
        reader,
        test_frame_indices,
        batch_size=int(run['train_cfg'].get('batch_size', 32)),
        device='cuda:0',
    )
    _atomic_npy(root / 'predictor' / 'test_pred_p_hat.npy', p_hat)

    stats = dict(
        test_count=int(len(test_frame_indices)),
        p_hat_min=float(p_hat.min()),
        p_hat_max=float(p_hat.max()),
        p_hat_mean_sum=float(p_hat.sum(axis=-1, dtype=np.float64).mean()),
        configs={},
    )
    for spec in run['eval_specs']:
        cname = spec['name']
        k = int(spec['k'])
        k0 = int(spec['k0'])
        write_status(state='running', stage=f'select_{cname}')
        sel = select_diversity_all(
            p_hat,
            test_frame_indices,
            reader,
            k=k,
            k0=k0,
            desc=f'Diversity {cname} (K={k}, K0={k0})',
            use_gpu=True,
        )
        cdir = root / 'configs' / cname
        cdir.mkdir(parents=True, exist_ok=True)
        _atomic_npy(cdir / 'selection.npy', sel)

        top_k_idx = np.argsort(-p_hat, axis=-1, kind='stable')[:, :k]
        overlaps = [len(set(a.tolist()).intersection(b.tolist())) for a, b in zip(top_k_idx, sel)]
        stats['configs'][cname] = dict(
            k=k,
            k0=k0,
            mean_overlap_vs_topk=round(float(np.mean(overlaps)) if overlaps else 0.0, 3),
        )

    atomic_json(root / 'configs' / 'selection_stats.json', stats)
    write_status(processed=len(test_frame_indices))


def _run_benchmark_phase(root: Path, rank: int, config_name: str, attempt: str, write_status):
    from transformers import AutoTokenizer

    from internvl_benchmark.cache import CacheReader
    from internvl_map_qcts.worker import execute_config
    from internvl_topk_benchmark.preflight import numerical_preflight

    _setup_cuda()
    run = read_json(root / 'run.json')
    execution = read_json(root / 'execution.json')
    specs = {s['name']: s for s in run['eval_specs']}
    if config_name not in specs:
        raise ValueError(f'Unknown benchmark config: {config_name}')
    spec = specs[config_name]
    k = int(spec['k'])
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
    selection = np.load(root / 'configs' / config_name / 'selection.npy', mmap_mode='r')
    if selection.shape != (len(rows), k):
        raise ValueError(f'Selection shape mismatch: {selection.shape} vs ({len(rows)}, {k})')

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


def run_worker(root_dir: str, phase: str, rank: int, attempt: str, config_name: str = ''):
    root = Path(root_dir).resolve()
    status_path = root / f'status_{phase}_rank{rank}.json'
    write_status, stop_event = _status_writer(status_path, phase, rank, attempt, config_name)
    try:
        if phase in ('extract_ref', 'extract_train'):
            _run_extract_phase(root, phase, rank, write_status)
        elif phase == 'train':
            _run_train_phase(root, write_status)
        elif phase == 'predict_and_select':
            _run_predict_and_select_phase(root, write_status)
        elif phase == 'benchmark':
            _run_benchmark_phase(root, rank, config_name, attempt, write_status)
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
    parser.add_argument('--phase', required=True, choices=('extract_ref', 'extract_train', 'train', 'predict_and_select', 'benchmark'))
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--attempt', required=True)
    parser.add_argument('--config', default='')
    args = parser.parse_args()
    run_worker(args.root, args.phase, args.rank, args.attempt, args.config)


if __name__ == '__main__':
    main()
