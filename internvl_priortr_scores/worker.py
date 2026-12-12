"""Isolated 2-GPU worker computing batched 24-layer PriorTR (Q, P, S) across all test samples."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import threading
import time
import numpy as np

from internvl_benchmark.store import atomic_json, read_json, read_jsonl
from .storage import PriorTRShard, compute_priortr_batch, shard_indices


def _numpy(value):
    if hasattr(value, 'detach'):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def execute_batches(config: dict, rank: int, rows: list, model, reader, progress=lambda value: None, *, operations=None):
    """Run fixed-membership batches on GPU `rank`, committing Q, P, S in float16."""
    from internvl_analysis.collector import collect_replay_attention
    from internvl_benchmark.adapter import fuse_and_compact

    ops = dict(fuse=fuse_and_compact, replay=collect_replay_attention)
    ops.update(operations or {})

    indices = shard_indices(config['count'], rank, config['shards'])
    batch_size = int(config['batch_size'])
    work_total = math.ceil(len(indices) / batch_size)
    work = 0
    shard = PriorTRShard(config, rank)

    def notify(stage, processed, **extra):
        progress(dict(stage=stage, processed=processed, work=work, work_total=work_total, **extra))

    for local in range(0, len(indices), batch_size):
        ids = indices[local:local + batch_size]
        if all(i in shard.done for i in range(local, local + len(ids))):
            work += 1
            notify('priortr', local + len(ids))
            continue
        if any(i in shard.done for i in range(local, local + len(ids))):
            raise ValueError('Partial fixed batch commit detected; inspect shard receipts')

        batch_rows = [rows[i] for i in ids]
        projected = [reader[r['feature_index']] for r in batch_rows]
        for value in projected:
            arr = np.asarray(value)
            if not np.isfinite(arr).all():
                raise ValueError('Nonfinite projected cache batch')
            if operations is None and (arr.shape != (6, 256, 2048) or arr.dtype != np.float16):
                raise ValueError('Projected cache batch geometry/dtype mismatch')

        fused = ops['fuse'](model, batch_rows, projected)
        width = int(fused['attention_mask'].shape[1])

        image_positions = []
        prior_queries = []
        posterior_queries = []
        for row in batch_rows:
            length = len(row['input_ids'])
            offset = width - length
            image_positions.append([offset + int(p) for p in row['image_positions']])
            prior_queries.append([offset + int(row['prior_pos'])])
            posterior_queries.append([offset + p for p in range(int(row['img_end']), length)])

        notify('priortr_batch', local)
        attn_out = ops['replay'](
            model,
            fused,
            prior_queries,
            image_positions,
            layer_ids=config['layers'],
            query_groups={'posterior': posterior_queries},
            query_chunk_size=int(config.get('query_chunk_size', 16)),
        )
        raw_prior = _numpy(attn_out['visual']).astype(np.float32, copy=False)
        raw_posterior = _numpy(attn_out['targets']['posterior']).astype(np.float32, copy=False)
        batch_scores = compute_priortr_batch(raw_prior, raw_posterior, eps=float(config.get('eps', 1e-10)))
        shard.commit(local, batch_scores)
        work += 1
        notify('priortr', local + len(ids))

    notify('done', len(indices))


def run_worker(config_path: str, rank: int):
    config = read_json(config_path)
    root = Path(config['output'])
    status_path = root / f'status{rank}.json'
    state_lock = threading.Lock()
    current = dict(state='starting', rank=rank, pid=os.getpid(), stage='init', processed=0, work=0, work_total=0, heartbeat=time.time())

    def write_status(**updates):
        with state_lock:
            current.update(updates)
            current['heartbeat'] = time.time()
            atomic_json(status_path, dict(current))

    stop_event = threading.Event()

    def heartbeat_loop():
        while not stop_event.wait(15):
            write_status()

    hb_thread = threading.Thread(target=heartbeat_loop, daemon=True)
    hb_thread.start()
    try:
        import torch
        from internvl_analysis.checkpoint import load_merged
        from internvl_benchmark.adapter import build_adapter, load_llm
        from internvl_benchmark.cache import open_cache

        write_status(stage='loading_model')
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        if config.get('merged_dir'):
            model = load_merged(config['merged_dir'], device)
        else:
            model = build_adapter(load_llm(config['base_dir'], device)).requires_grad_(False)

        write_status(stage='loading_cache')
        reader = open_cache(config['cache_receipt'])
        rows = read_jsonl(config['inputs_file'])

        write_status(state='ready', stage='waiting_go')
        go_file = root / 'go.json'
        while not go_file.exists():
            time.sleep(0.5)

        write_status(state='running', stage='priortr')
        execute_batches(
            config,
            rank,
            rows,
            model,
            reader,
            progress=lambda info: write_status(state='running', **info),
        )
        write_status(state='done', stage='done')
    except BaseException as exc:
        write_status(state='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        stop_event.set()


def main():
    parser = argparse.ArgumentParser(description='2-GPU PriorTR full-test worker')
    parser.add_argument('--config', required=True)
    parser.add_argument('--rank', type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    run_worker(args.config, args.rank)


if __name__ == '__main__':
    main()
