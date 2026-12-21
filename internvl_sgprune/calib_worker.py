"""2-GPU offline calibration worker (Algorithm 1), one process per GPU.

GPU ``r`` processes ``calib_inputs.jsonl[r::2]`` and writes ``calib_shard{r}.npz`` once, when done
(no periodic checkpoint). The parent merges the two exact sufficient-statistic shards.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from . import config as C
from .calibration import Calibrator
from .rope_bias import pi_stats, rope_pi_table
from .runtime import StatusWriter, _store
from .subspace import StreamingPCA


def calibrate_rows(model, rows, reader, *, layer, top_heads, top_m, cameras, feature_dim, batch_size, fingerprint,
                   progress=lambda **kw: None):
    pca = StreamingPCA(cameras, feature_dim)
    calibrator = Calibrator(model, layer=layer, top_heads=top_heads, top_m=top_m, cameras=cameras, pca=pca)
    started = time.monotonic()
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        calibrator.process(batch, [np.array(reader[r['feature_index']]) for r in batch])
        progress(stage='calibration', processed=min(start + batch_size, len(rows)))
    attn = model.model.layers[layer].attention
    table = rope_pi_table(attn, max(calibrator.stats['max_delta'], 1))
    return dict(pca=pca, stats=calibrator.stats, tracker=calibrator.tracker, seconds=time.monotonic() - started,
                pi_table=pi_stats(table), fingerprint=fingerprint)


def save_shard(path, result, *, rank):
    stats = dict(result['stats'], seconds=result['seconds'], tracker=result['tracker'].as_dict(), pi_table=result['pi_table'],
                 fingerprint=result['fingerprint'], rank=int(rank))
    return result['pca'].save(path, extra=dict(stats_json=json.dumps(stats)))


def run_worker(root_dir, rank, attempt):
    root = Path(root_dir).resolve()
    store = _store()
    status = StatusWriter(root / f'status_calib_rank{rank}.json', state='starting', stage='loading_model', rank=int(rank),
                          attempt=str(attempt), processed=0).start()
    try:
        import torch
        from internvl_analysis.checkpoint import load_merged
        from internvl_benchmark.cache import CacheReader
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required for the calibration worker')
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        run = store.read_json(root / 'run.json')
        execution = store.read_json(root / 'execution.json')
        model = load_merged(execution['model_dir'], 'cuda:0')
        model.eval().requires_grad_(False)
        reader = CacheReader(execution['cache_receipt'])
        rows = store.read_jsonl(root / 'calib_inputs.jsonl')[rank::2]
        status.update(state='running', stage='calibration')
        result = calibrate_rows(model, rows, reader, layer=run['layer'], top_heads=run['top_heads'], top_m=run['top_m'],
                                cameras=run['cameras'], feature_dim=run['feature_dim'], batch_size=run['batch_size'],
                                fingerprint=run['fingerprint'], progress=lambda **kw: status.update(state='running', **kw))
        save_shard(root / f'calib_shard{rank}.npz', result, rank=rank)
        status.update(state='done', stage='done', processed=len(rows))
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
