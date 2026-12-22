"""One process per GPU (CUDA_VISIBLE_DEVICES set by jobs.launch). Dispatches on job kind."""
import argparse
import os
from pathlib import Path
import threading
import time

from internvl_benchmark.store import atomic_json, read_json


def _load(root):
    import torch
    from transformers import AutoTokenizer
    from internvl_analysis.checkpoint import load_merged
    from internvl_benchmark.cache import CacheReader
    execution = read_json(Path(root) / 'execution.json')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_merged(execution['model_dir'], 'cuda:0').eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(execution['model_dir'], trust_remote_code=True, use_fast=False,
                                              local_files_only=True)
    return model, tokenizer, CacheReader(execution['cache_receipt'])


def run(root, rank, job_id):
    root = Path(root)
    job = read_json(root / 'job.json')
    if job['id'] != job_id:
        raise RuntimeError('Job id changed before worker start')
    status = dict(rank=rank, job=job_id, state='loading', stage='loading model', processed=0, total=1,
                  heartbeat=time.time(), pid=os.getpid())
    guard = threading.Lock()
    stop = threading.Event()

    def update(**value):
        with guard:
            status.update(value, heartbeat=time.time())
            atomic_json(root / f'status{rank}.json', status)

    def beat():
        while not stop.wait(10):
            update()

    def check():
        for peer in range(len(job['work'])):
            path = root / f'status{peer}.json'
            if peer != rank and path.exists() and read_json(path).get('state') == 'failed':
                raise RuntimeError(f'GPU {peer} failed; stopping')

    update()
    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        from .runtime import read_run
        read_run(root)  # refuses to run with changed code/inputs
        model, tokenizer, cache = _load(root)
        update(state='running')
        work = job['work'][rank]
        if job['kind'] == 'benchmark':
            from internvl_benchmark.store import read_jsonl
            from .bench import execute_config, preflight
            update(stage='preflight')
            atomic_json(root / 'attempts' / job_id / f'preflight{rank}.json',
                        preflight(model, read_jsonl(root / 'inputs.jsonl'), cache))
            for name in work:
                execute_config(root, name, model, tokenizer, cache, update=update, check=check)
        elif job['kind'] == 'tpe':
            from .tpe import run as run_tpe
            run_tpe(root, model, tokenizer, cache, rank, update=update, check=check)
        elif job['kind'] in ('teacher_ref', 'teacher'):
            from .teacher import run_teacher
            run_teacher(root, job['kind'], work, model, cache, update=update, check=check)
        elif job['kind'] == 'train':
            from .teacher import run_train
            run_train(root, model, cache, update=update, check=check)
        else:
            raise ValueError(f"Unknown job kind {job['kind']}")
        update(state='done', stage='done')
    except BaseException as exc:
        update(state='failed', stage='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        stop.set()
        thread.join(timeout=12)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--rank', type=int, required=True)
    p.add_argument('--job', required=True)
    a = p.parse_args()
    run(a.root, a.rank, a.job)


if __name__ == '__main__':
    main()
