"""One model per GPU. A worker runs its assigned (config, batch_starts) tasks one after another."""
import argparse
import os
from pathlib import Path
import threading
import time
from filelock import FileLock
from internvl_benchmark.store import atomic_json, read_json, read_jsonl
from internvl_online_pruning.worker import prefetch_batches
from .config import method_config
from .state import BatchStore, read_run


def check_attempt(root, rank, attempt):
    """Respect controller aborts and abrupt peer exits at every batch boundary."""
    root = Path(root)
    abort = root / 'attempts' / attempt / 'abort.json'
    if abort.exists():
        raise RuntimeError(f'Benchmark attempt aborted: {read_json(abort)["error"]}')
    from .runtime import pid_alive
    for peer in (0, 1):
        state_path, pid_path = root / f'status{peer}.json', root / f'worker{peer}.json'
        if peer == rank or not state_path.exists():
            continue
        state = read_json(state_path)
        if state.get('attempt') != attempt:
            continue
        if state.get('state') == 'failed':
            raise RuntimeError(f'GPU {peer} failed: {state.get("error")}')
        if state.get('state') != 'done' and pid_path.exists():
            record = read_json(pid_path)
            if record.get('attempt') == attempt and not pid_alive(record['pid']):
                if read_json(state_path).get('state') != 'done':
                    raise RuntimeError(f'GPU {peer} exited abruptly; inspect its worker log')


def execute_config(root, run, task, rows, model, tokenizer, cache, attempt, *, session=None, generate_fn=None,
                   progress=lambda **k: None, check=lambda: None):
    """Generate and commit the task's missing batches; finalize the config when the task owns it."""
    from .engine import generate_batch
    generate_fn = generate_fn or generate_batch
    config, size = task['config'], run['experiment']['batch_size']
    method, store = method_config(config), BatchStore(root, run, config)
    pending = [start for start in task['batch_starts'] if store.load(start) is None]
    done = 0
    progress(config=config, stage='generation', remaining=sum(len(store.expected(s)) for s in pending), new_processed=0)
    for start, features in prefetch_batches(rows, cache, pending, size):
        check()
        batch = rows[start:start + size]
        progress(config=config, stage='generation', batch_start=time.time(), batch_offset=start)
        generated = generate_fn(model, tokenizer, batch, features, method, session=session, max_new_tokens=512)
        if len(generated) != len(batch):
            raise ValueError('Generation count differs')
        records = [dict(value, sample_id=r['sample_id'], eval_id=r['eval_id'], question=r['question'],
                        reference=r['answer']) for r, value in zip(batch, generated)]
        store.commit(start, records, dict(attempt=attempt))
        done += len(batch)
        progress(config=config, stage='generation', new_processed=done, batch_start=None)
        del features, batch, generated
    if task['finalize_in_worker']:
        store.finalize()
        progress(config=config, stage='config_done')


def run_worker(root, rank, attempt):
    root = Path(root)
    run, request = read_run(root), read_json(root / 'attempts' / attempt / 'schedule.json')
    tasks = request['assignments'][str(rank)]
    status = dict(rank=rank, attempt=attempt, state='loading', stage='loading_model', completed=[],
                  heartbeat=time.time(), pid=os.getpid())
    with FileLock(str(root / f'worker{rank}.lock'), timeout=0):
        stop, guard = threading.Event(), threading.Lock()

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
        try:
            from .runtime import assert_execution
            assert_execution(run)
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA required')
            torch.cuda.set_device(0)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            from .artifacts import assert_execution_receipt
            execution = assert_execution_receipt(root, run)
            from internvl_benchmark.adapter import load_llm
            from internvl_benchmark.cache import CacheReader
            from transformers import AutoTokenizer
            model = load_llm(execution['model_dir'], 'cuda:0')
            model.eval().requires_grad_(False)
            if hasattr(model, 'gradient_checkpointing_disable'):
                model.gradient_checkpointing_disable()
            tokenizer = AutoTokenizer.from_pretrained(execution['model_dir'], trust_remote_code=True,
                                                      use_fast=False, local_files_only=True)
            reader, rows = CacheReader(execution['cache_receipt']), read_jsonl(root / 'inputs.jsonl')
            from internvl_benchmark.store import identity
            atomic_json(root / 'attempts' / attempt / f'environment{rank}.json', dict(
                torch=torch.__version__, transformers=__import__('transformers').__version__,
                gpu=torch.cuda.get_device_name(), dtype='float16', backend='native-adapted-sdpa',
                schedule_fingerprint=identity(request)))
            from .engine import BaselinePruningSession
            from .preflight import numerical_preflight
            size, longest = run['experiment']['batch_size'], max(len(r['input_ids']) for r in rows)
            for task in tasks:
                check_attempt(root, rank, attempt)
                config, store = task['config'], BatchStore(root, run, task['config'])
                if all(store.load(s) is not None for s in task['batch_starts']):
                    if task['finalize_in_worker']:
                        store.finalize()
                    update(completed=[*status['completed'], config])
                    continue
                method = method_config(config)
                session = BaselinePruningSession(model, method, batch_capacity=size, max_prompt_length=longest,
                                                 max_new_tokens=512)
                try:
                    update(state='preflight', stage='preflight', config=config)
                    report = numerical_preflight(model, tokenizer, rows, reader, method, size, session,
                                                 progress=lambda detail: update(stage='preflight', detail=detail))
                    atomic_json(root / 'attempts' / attempt / f'preflight_{config}_{rank}.json', report)
                    update(state='running', stage='generation')
                    execute_config(root, run, task, rows, model, tokenizer, reader, attempt, session=session,
                                   check=lambda: check_attempt(root, rank, attempt), progress=update)
                finally:
                    session.close()
                update(completed=[*status['completed'], config])
            update(state='done', stage='done')
        except BaseException as exc:
            update(state='failed', stage='failed', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            stop.set()
            thread.join(timeout=6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    run_worker(args.output, args.rank, args.attempt)


if __name__ == '__main__':
    main()
