"""One persistent merged FP16 model per GPU across probing and benchmark."""
import argparse
import os
from pathlib import Path
import threading
import time
from filelock import FileLock
from internvl_benchmark.store import atomic_json, read_json, read_jsonl


def check_attempt(root, rank, attempt):
    from .runtime import pid_alive
    root = Path(root)
    active = read_json(root/'active.json')
    if active['id'] != attempt: raise RuntimeError('Attempt superseded')
    abort = root/'attempts'/attempt/'abort.json'
    if abort.exists(): raise RuntimeError(f'Attempt aborted: {read_json(abort)["error"]}')
    for peer in active.get('participants', (0, 1)):
        if peer == rank: continue
        status_path, pid_path = root/f'status{peer}.json', root/f'worker{peer}.json'
        if not status_path.exists(): continue
        state = read_json(status_path)
        if state.get('attempt') != attempt: raise RuntimeError('Peer status belongs to another attempt')
        if state.get('state') == 'failed': raise RuntimeError(f'GPU {peer} failed: {state.get("error")}')
        if state.get('state') != 'done':
            if time.time()-state.get('heartbeat', 0) > 180: raise RuntimeError(f'GPU {peer} heartbeat stale')
            if pid_path.exists():
                record = read_json(pid_path)
                if record.get('attempt') == attempt and not pid_alive(record['pid']):
                    raise RuntimeError(f'GPU {peer} exited abruptly; inspect its log')


def probing_barrier(root, run, rank, attempt, *, check=lambda: None, timeout=3600, poll_interval=1):
    from .runtime import probing_stage_complete
    started = time.monotonic()
    while True:
        check()
        if all(probing_stage_complete(root, run, peer) for peer in (0, 1)): return
        if time.monotonic()-started > timeout: raise RuntimeError('Probing barrier timed out')
        time.sleep(poll_interval)


def preflight_barrier(root, run, rank, attempt, phase, participants, *, check=lambda: None, timeout=3600, poll_interval=1):
    root = Path(root)
    folder = root/'attempts'/attempt
    atomic_json(folder/f'{phase}_ready{rank}.json', dict(fingerprint=run['fingerprint'], rank=rank))
    started = time.monotonic()
    while True:
        check()
        ready = True
        for peer in participants:
            path = folder/f'{phase}_ready{peer}.json'
            if not path.exists(): ready = False; continue
            if read_json(path).get('fingerprint') != run['fingerprint']: raise ValueError('Preflight barrier identity differs')
        if ready: return
        if time.monotonic()-started > timeout: raise RuntimeError(f'{phase} preflight barrier timed out')
        time.sleep(poll_interval)


def run_worker(root, rank, attempt):
    from .state import read_run, config_complete
    from .probing import execute_probing
    from .runtime import probing_stage_complete
    root = Path(root)
    if rank not in (0, 1): raise ValueError('Rank must be 0 or 1')
    run = read_run(root, check_execution=True)
    request = read_json(root/'attempts'/attempt/'schedule.json')
    if request['fingerprint'] != run['fingerprint']: raise ValueError('Schedule fingerprint differs')
    if rank not in request.get('participants', (0, 1)): raise ValueError('Rank not scheduled')
    assigned = request['assignments'][rank]
    if assigned != ('top_k', 'base')[rank]: raise ValueError('GPU assignment differs')
    status = dict(rank=rank, attempt=attempt, pid=os.getpid(), state='loading', stage='loading_model',
                  processed=0, probing_processed=0, benchmark_processed=0, heartbeat=time.time())
    with FileLock(str(root/f'worker{rank}.lock'), timeout=0):
        stop = threading.Event(); guard = threading.Lock()
        def update(**values):
            with guard:
                status.update(values, heartbeat=time.time())
                if 'processed' in values:
                    if str(status.get('stage', '')).startswith('benchmark'): status['benchmark_processed'] = values['processed']
                    elif status.get('stage') != 'done': status['probing_processed'] = values['processed']
                atomic_json(root/f'status{rank}.json', status)
        def heartbeat():
            while not stop.wait(5): update()
        update(); thread = threading.Thread(target=heartbeat, daemon=True); thread.start()
        def check(): check_attempt(root, rank, attempt)
        try:
            import torch
            if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
            torch.cuda.set_device(0); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
            from internvl_analysis.checkpoint import load_merged
            from internvl_benchmark.cache import CacheReader
            from transformers import AutoTokenizer
            execution = read_json(root/'execution.json')
            model = load_merged(execution['model_dir'], 'cuda:0'); model.eval().requires_grad_(False)
            if hasattr(model, 'gradient_checkpointing_disable'): model.gradient_checkpointing_disable()
            tokenizer = AutoTokenizer.from_pretrained(execution['model_dir'], trust_remote_code=True, use_fast=False, local_files_only=True)
            cache = CacheReader(execution['cache_receipt'])
            rows, probes = read_jsonl(root/'inputs.jsonl'), read_jsonl(root/'probing'/'inputs.jsonl')
            from .preflight import numerical_preflight
            if not probing_stage_complete(root, run, rank):
                check(); update(state='running', stage='probing_preflight', processed=0)
                report = numerical_preflight(model, tokenizer, probes, cache, None, run['policy']['batch_size'],
                    name='base', stage='probing', progress=lambda detail: update(stage='probing_preflight', detail=detail))
                atomic_json(root/'attempts'/attempt/f'probing_preflight{rank}.json', report)
                update(stage='probing_preflight_barrier')
                preflight_barrier(root, run, rank, attempt, 'probing', request.get('probing_participants', (0, 1)), check=check)
                execute_probing(root, run, rank, probes, model, tokenizer, cache, check=check, progress=update)
            shard_count = (len(probes)+1)//2 if rank == 0 else len(probes)//2
            update(state='running', stage='probing_barrier', probing_processed=shard_count, batch_start=None)
            probing_barrier(root, run, rank, attempt, check=check)
            # Barrier observes durable receipts, so neither GPU benchmarks early.
            if not config_complete(root, run, assigned):
                import numpy as np
                selections = np.load(root/'benchmark'/'top_k'/'selection.npy', mmap_mode='r', allow_pickle=False) if assigned == 'top_k' else None
                check(); update(stage='benchmark_preflight', processed=0)
                report = numerical_preflight(model, tokenizer, rows, cache, selections, run['policy']['batch_size'],
                    name=assigned, stage='benchmark', progress=lambda detail: update(stage='benchmark_preflight', detail=detail))
                atomic_json(root/'attempts'/attempt/f'benchmark_preflight{rank}.json', report)
                update(stage='benchmark_preflight_barrier')
                preflight_barrier(root, run, rank, attempt, 'benchmark', request.get('benchmark_participants', (0, 1)), check=check)
                from .benchmark import execute_benchmark
                execute_benchmark(root, run, assigned, rows, model, tokenizer, cache, attempt=attempt, check=check, progress=update)
            check(); update(state='done', stage='done', config=assigned, processed=len(rows), benchmark_processed=len(rows), batch_start=None)
        except BaseException as exc:
            update(state='failed', stage='failed', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            stop.set(); thread.join(timeout=6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True); parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args(); run_worker(args.output, args.rank, args.attempt)


if __name__ == '__main__': main()
