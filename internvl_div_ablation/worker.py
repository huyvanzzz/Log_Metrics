"""GPU worker: loads InternVL2.5-2B (merged LoRA) ONCE, then runs its assigned configs sequentially."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import threading
import time

import numpy as np

from internvl_benchmark.store import atomic_json, read_json, read_jsonl


def run_worker(root_dir: str, rank: int, config_names: list[str], attempt: str):
    root = Path(root_dir).resolve()
    status_path = root / f'status_rank{rank}.json'
    lock = threading.Lock()
    current = dict(
        state='starting', stage='loading_model', configs=list(config_names), config='',
        rank=int(rank), attempt=str(attempt), pid=os.getpid(), processed=0, heartbeat=time.time(),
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

    try:
        import torch
        from transformers import AutoTokenizer

        from internvl_analysis.checkpoint import load_merged
        from internvl_benchmark.cache import CacheReader
        from internvl_map_qcts.worker import execute_config
        from internvl_topk_benchmark.preflight import numerical_preflight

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
            execution['model_dir'], trust_remote_code=True, use_fast=False, local_files_only=True,
        )
        reader = CacheReader(execution['cache_receipt'])
        rows = read_jsonl(root / 'inputs.jsonl')

        selections = {}
        for cname in config_names:
            sel = np.load(root / 'configs' / cname / 'selection.npy', mmap_mode='r')
            if sel.shape != (len(rows), k):
                raise ValueError(f'{cname}: selection shape {sel.shape} != ({len(rows)}, {k})')
            selections[cname] = sel

        if run.get('run_preflight', True):
            for cname in config_names:
                pf_path = root / f'preflight_rank{rank}_{cname}.json'
                if pf_path.is_file():
                    continue
                write_status(stage=f'preflight:{cname}', config=cname)
                report = numerical_preflight(
                    model, tokenizer, rows, reader, selections[cname], batch_size,
                    progress=lambda detail, c=cname: write_status(stage=f'preflight:{c}:{detail}'),
                )
                atomic_json(pf_path, report)

        write_status(state='ready', stage='waiting_go')
        go_file = root / 'go.json'
        while not go_file.exists():
            time.sleep(0.5)

        offset = 0
        for cname in config_names:
            write_status(state='running', stage='generation', config=cname, processed=offset)
            done = execute_config(
                root,
                config_name=cname,
                batch_size=batch_size,
                k=k,
                rows=rows,
                selection=selections[cname],
                model=model,
                tokenizer=tokenizer,
                reader=reader,
                attempt=attempt,
                rank=rank,
                progress=lambda o=offset, c=cname, **kw: write_status(
                    state='running', stage='generation', config=c, processed=o + int(kw.get('processed', 0)),
                ),
            )
            offset += int(done)
            if hasattr(torch.cuda, 'empty_cache'):
                torch.cuda.empty_cache()
        write_status(state='done', stage='done', processed=offset)
    except BaseException as exc:
        write_status(state='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        stop_event.set()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--configs', required=True, help='Comma-separated config names, run in order')
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    configs = [c.strip() for c in args.configs.split(',') if c.strip()]
    if not configs:
        raise SystemExit('No configs given')
    run_worker(args.root, args.rank, configs, args.attempt)


if __name__ == '__main__':
    main()
