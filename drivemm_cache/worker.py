"""One GPU worker: build the DriveMM vision encoder once, encode its assigned frames one frame (6 images) per forward."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np

from internvl_benchmark.cache import _json, _read
from .cache import commit, committed, read_config


def environment():
    import torch
    versions = {}
    for name in ('torch', 'transformers', 'safetensors', 'numpy', 'Pillow'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return dict(versions=versions, gpu=gpu, cuda=torch.version.cuda)


def run(config_path, worker, device='cuda'):
    from .encoder import VisionEncoder
    from .images import load_frame
    config = read_config(config_path)
    root = Path(config['output'])
    status = root / f'status-{worker}.json'
    try:
        execution = _read(root / 'execution.json')
        rows = _read(root / f'assignment-{worker}.json')['rows']
        done = committed(config)
        rows = [r for r in rows if r not in done]
        resolved = {k: Path(v) for k, v in execution['images'].items()}
        files = {k: Path(v) for k, v in execution['model_files'].items()}
        started = time.time()
        encoder = VisionEncoder.from_files(files, device=device)
        env = dict(environment(), load_seconds=time.time() - started)
        _json(status, dict(state='running', completed=0, total=len(rows), environment=env, heartbeat=time.time()))
        batch = int(execution['commit_frames'])
        completed = 0
        for start in range(0, len(rows), batch):
            chunk = rows[start:start + batch]
            tick = time.time()
            values = np.stack([encoder.encode_frame(load_frame(config['frames'][r], resolved)) for r in chunk])
            stats = dict(max_abs=float(np.abs(values.astype(np.float32)).max()), seconds=time.time() - tick)
            commit(config, chunk, values, worker=worker, stats=stats)
            completed += len(chunk)
            _json(status, dict(state='running', completed=completed, total=len(rows), environment=env, heartbeat=time.time()))
        _json(status, dict(state='complete', completed=completed, total=len(rows), environment=env, heartbeat=time.time()))
    except BaseException as exc:
        _json(status, dict(state='error', error=repr(exc), log=str(root / f'worker-{worker}.log'), heartbeat=time.time()))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--worker', type=int, required=True)
    args = parser.parse_args()
    run(args.config, args.worker)


if __name__ == '__main__':
    main()
