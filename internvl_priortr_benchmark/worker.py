"""One model per GPU. Either whole layers (multi_layer) or disjoint batch halves of one layer (sharded_single_layer)."""
import argparse
import contextlib
import os
from pathlib import Path
import threading
import time

import numpy as np
from filelock import FileLock

from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from .config import config_name
from .data import read_selection
from .state import BatchStore, read_run


def check_attempt(root, rank, attempt, num_workers=2):
    """Respect controller aborts and abrupt peer exits at every batch boundary."""
    root = Path(root)
    abort = root / 'attempts' / attempt / 'abort.json'
    if abort.exists():
        raise RuntimeError(f'Benchmark attempt aborted: {read_json(abort)["error"]}')
    from .runtime import pid_alive
    for peer in range(num_workers):
        if peer == rank:
            continue
        state_path = root / f'status{peer}.json'
        pid_path = root / f'worker{peer}.json'
        if not state_path.exists():
            continue
        state = read_json(state_path)
        if state.get('attempt') != attempt:
            continue
        if state.get('state') == 'failed':
            raise RuntimeError(f'GPU {peer} failed: {state.get("error")}')
        if state.get('state') != 'done' and pid_path.exists():
            record = read_json(pid_path)
            if record.get('attempt') == attempt and not pid_alive(record['pid']):
                raise RuntimeError(f'GPU {peer} exited abruptly; inspect its worker log')


def execute_task(root, run, task, rows, model, tokenizer, cache, attempt, *, rank=0, generate_fn=None,
                 progress=lambda **k: None, check=lambda: None):
    """Generate every batch listed in task['batch_starts'] for task['layer']; commit each batch atomically."""
    if generate_fn is None:
        from internvl_topk_benchmark.generation import generate_batch as generate_fn
    root = Path(root)
    layer = task['layer']
    starts = list(task['batch_starts'])
    finalize = bool(task.get('finalize_in_worker', True))
    store = BatchStore(root, run, layer)
    exp = run['experiment']
    folder = store.folder
    selection = read_selection(folder, len(rows), exp['k'])
    torch = None
    device = None
    if model is not None:
        import torch
        device = next(model.parameters()).device
    on_cuda = device is not None and device.type == 'cuda'

    def sync():
        if on_cuda:
            torch.cuda.synchronize(device)

    # A whole-layer owner holds an exclusive lock; shard halves write disjoint per-batch files without one.
    guard = FileLock(str(folder / 'config.lock'), timeout=0) if finalize else contextlib.nullcontext()
    processed = 0
    with guard:
        sync()
        if on_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        started_task = time.monotonic()
        for start in starts:
            check()
            old = store.load(start)
            if old is not None:
                processed += len(old['rows'])
                progress(layer=layer, processed=processed, stage='generation', resumed=True)
                continue
            sync()
            began = time.monotonic()
            progress(layer=layer, processed=processed, stage='generation', batch_start=time.time())
            batch = [dict(r, selection=selection[start + i].tolist()) for i, r in enumerate(rows[start:start + exp['batch_size']])]
            features = [cache[r['feature_index']] for r in batch]
            if any(np.asarray(a).shape != (6, 256, 2048) or np.asarray(a).dtype != np.float16 or not np.isfinite(a).all() for a in features):
                raise ValueError('Invalid projected cache batch')
            generated = generate_fn(model, tokenizer, batch, features)
            if len(generated) != len(batch):
                raise ValueError('Generation count differs')
            records = [dict(value, sample_id=r['sample_id'], eval_id=r['eval_id'], question=r['question'], reference=r['answer'])
                       for r, value in zip(batch, generated)]
            store.commit(start, records, dict(attempt=attempt, rank=rank, seconds=time.monotonic() - began))
            sync()
            atomic_json(folder / 'attempts' / f'{attempt}-{start:06d}.json',
                        dict(start=start, end=start + len(batch), seconds=time.monotonic() - began))
            processed += len(batch)
            progress(layer=layer, processed=processed, stage='generation', batch_start=None)
            del features, batch, generated
        seconds = time.monotonic() - started_task
        if finalize:
            result = store.complete_rows()
            atomic_jsonl(folder / 'predictions.jsonl', result)
            atomic_json(folder / 'complete.json', dict(fingerprint=store.fingerprint, count=len(result),
                                                         predictions_sha256=digest(folder / 'predictions.jsonl')))
        peak = int(torch.cuda.max_memory_allocated(device)) if on_cuda else 0
    progress(layer=layer, processed=processed, stage='config_done', peak_vram_bytes=peak)
    return dict(layer=layer, processed=processed, seconds=seconds, peak_vram_bytes=peak, batch_count=len(starts))


def run_worker(root, rank, attempt):
    root = Path(root)
    run = read_run(root)
    schedule = read_json(root / 'attempts' / attempt / 'schedule.json')
    tasks = schedule['tasks'][rank]
    workers = len(schedule['tasks'])
    status = dict(rank=rank, attempt=attempt, state='loading', stage='loading_model', processed=0, done_questions=0,
                  completed_layers=[], heartbeat=time.time(), pid=os.getpid())
    lock = FileLock(str(root / f'worker{rank}.lock'), timeout=0)
    with lock:
        stop = threading.Event()
        guard = threading.Lock()

        def update(**value):
            with guard:
                status.update(value, heartbeat=time.time())
                atomic_json(root / f'status{rank}.json', status)

        def heartbeat():
            while not stop.wait(5):
                update()

        update()
        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()

        def check():
            check_attempt(root, rank, attempt, workers)

        try:
            from .runtime import assert_execution, pid_alive
            assert_execution(run)
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA required')
            torch.cuda.set_device(0)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            execution = read_json(root / 'execution.json')
            if execution.get('is_merged', True):
                from internvl_analysis.checkpoint import load_merged
                model = load_merged(execution['model_dir'], 'cuda:0')
            else:
                from internvl_benchmark.adapter import build_adapter, load_llm
                model = build_adapter(load_llm(execution['model_dir'], 'cuda:0')).requires_grad_(False)
            model.eval().requires_grad_(False)
            if hasattr(model, 'gradient_checkpointing_disable'):
                model.gradient_checkpointing_disable()
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(execution['model_dir'], trust_remote_code=True, use_fast=False, local_files_only=True)
            from internvl_benchmark.cache import CacheReader
            reader = CacheReader(execution['cache_receipt'])
            rows = read_jsonl(root / 'inputs.jsonl')
            k = run['experiment']['k']
            from internvl_topk_benchmark.preflight import numerical_preflight
            selections = read_selection(root / 'configs' / config_name(tasks[0]['layer'], k), len(rows), k)
            report = numerical_preflight(model, tokenizer, rows, reader, selections, run['experiment']['batch_size'],
                                         progress=lambda detail: update(stage='preflight', detail=detail))
            atomic_json(root / 'attempts' / attempt / f'preflight{rank}.json', report)
            update(state='ready', stage='preflight_passed')
            while not (root / 'attempts' / attempt / 'go.json').exists():
                check()
                if time.time() - schedule['created_at'] > 3600:
                    raise RuntimeError('Preflight barrier timed out')
                for peer in range(workers):
                    record = root / f'worker{peer}.json'
                    if record.exists() and not pid_alive(read_json(record)['pid']):
                        raise RuntimeError(f'GPU {peer} exited before barrier')
                time.sleep(1)
            update(state='running')
            env = dict(torch=torch.__version__, transformers=__import__('transformers').__version__,
                       gpu=torch.cuda.get_device_name(), dtype='float16', backend='native-adapted-sdpa',
                       schedule_fingerprint=identity(schedule))
            atomic_json(root / 'attempts' / attempt / f'environment{rank}.json', env)
            done_before = 0
            for task in tasks:
                check()
                base = done_before

                def progress(**value):
                    update(done_questions=base + value.get('processed', 0), **value)

                result = execute_task(root, run, task, rows, model, tokenizer, reader, attempt, rank=rank,
                                      progress=progress, check=check)
                done_before += result['processed']
                atomic_json(root / 'attempts' / attempt / f'timing{rank}_{task["layer"]}.json',
                            dict(layer=task['layer'], rank=rank, mode=schedule['mode'], batch_count=result['batch_count'],
                                 question_count=result['processed'], seconds=result['seconds'],
                                 peak_vram_bytes=result['peak_vram_bytes']))
                update(completed_layers=[*status['completed_layers'], task['layer']], done_questions=done_before)
            update(state='done', stage='done')
        except BaseException as exc:
            update(state='failed', stage='failed', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            stop.set()
            thread.join(timeout=6)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True)
    p.add_argument('--rank', type=int, required=True)
    p.add_argument('--attempt', required=True)
    a = p.parse_args()
    run_worker(a.output, a.rank, a.attempt)


if __name__ == '__main__':
    main()
