"""One model per GPU; select CDPruner top-k and generate per config sequentially."""
import argparse
import os
from pathlib import Path
import threading
import time
import numpy as np
from filelock import FileLock
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, read_json, read_jsonl
from .config import config_name, layer_tag
from .data import read_selection, save_cdpruner_selection
from .state import BatchStore, read_run


def check_attempt(root, rank, attempt):
    """Respect controller aborts and abrupt peer exits at every batch boundary."""
    root = Path(root)
    abort = root / 'attempts' / attempt / 'abort.json'
    if abort.exists():
        raise RuntimeError(f'Benchmark attempt aborted: {read_json(abort)["error"]}')
    from .runtime import pid_alive

    for peer in (0, 1):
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


def execute_config(
    root,
    run,
    layer,
    rows,
    model,
    tokenizer,
    cache,
    attempt,
    *,
    generate_fn=None,
    progress=lambda **k: None,
    check=lambda: None,
):
    from .generation import generate_batch

    generate_fn = generate_fn or generate_batch
    root = Path(root)
    store = BatchStore(root, run, layer)
    exp = run['experiment']
    folder = store.folder
    selection = read_selection(folder, len(rows), exp['k'])
    import torch

    device = next(model.parameters()).device if model is not None else torch.device('cpu')

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    with FileLock(str(folder / 'config.lock'), timeout=0):
        sync()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        for start in range(0, len(rows), exp['batch_size']):
            check()
            old = store.load(start)
            if old is not None:
                progress(layer=layer, processed=start + len(old['rows']), stage='generation', resumed=True)
                continue
            sync()
            started = time.monotonic()
            progress(layer=layer, processed=start, stage='generation', batch_start=time.time(), batch_offset=start)
            batch = [dict(r, selection=selection[i].tolist()) for i, r in enumerate(rows[start:start + exp['batch_size']], start)]
            features = [cache[r['feature_index']] for r in batch]
            if any(
                np.asarray(a).shape != (6, 256, 2048) or np.asarray(a).dtype != np.float16 or not np.isfinite(a).all()
                for a in features
            ):
                raise ValueError('Invalid projected cache batch')
            generated = generate_fn(model, tokenizer, batch, features)
            if len(generated) != len(batch):
                raise ValueError('Generation count differs')
            records = [
                dict(value, sample_id=r['sample_id'], eval_id=r['eval_id'], question=r['question'], reference=r['answer'])
                for r, value in zip(batch, generated)
            ]
            store.commit(start, records, dict(attempt=attempt, seconds=time.monotonic() - started))
            sync()
            atomic_json(
                folder / 'attempts' / f'{attempt}-{start:06d}.json',
                dict(start=start, end=start + len(batch), seconds=time.monotonic() - started),
            )
            progress(layer=layer, processed=start + len(batch), stage='generation', batch_start=None)
            del features, batch, generated
        result = store.complete_rows()
        atomic_jsonl(folder / 'predictions.jsonl', result)
        atomic_json(
            folder / 'complete.json',
            dict(fingerprint=store.fingerprint, count=len(result), predictions_sha256=digest(folder / 'predictions.jsonl')),
        )
        progress(
            layer=layer,
            processed=len(rows),
            stage='config_done',
            peak_vram_bytes=int(torch.cuda.max_memory_allocated(device)) if device.type == 'cuda' else 0,
        )


def run_worker(root, rank, attempt):
    root = Path(root)
    run = read_run(root)
    request = read_json(root / 'attempts' / attempt / 'schedule.json')
    assigned = request['assignments'][rank]
    status = dict(
        rank=rank,
        attempt=attempt,
        state='loading',
        stage='loading_model',
        processed=0,
        completed_layers=[],
        heartbeat=time.time(),
        pid=os.getpid(),
    )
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
            check_attempt(root, rank, attempt)

        try:
            from .runtime import assert_execution

            assert_execution(run)
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError('CUDA required')
            torch.cuda.set_device(0)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            execution = read_json(root / 'execution.json')
            from internvl_analysis.checkpoint import load_merged
            from internvl_benchmark.cache import CacheReader
            from transformers import AutoTokenizer

            model = load_merged(execution['model_dir'], 'cuda:0')
            model.eval().requires_grad_(False)
            if hasattr(model, 'gradient_checkpointing_disable'):
                model.gradient_checkpointing_disable()
            tokenizer = AutoTokenizer.from_pretrained(
                execution['model_dir'], trust_remote_code=True, use_fast=False, local_files_only=True
            )
            reader = CacheReader(execution['cache_receipt'])
            rows = read_jsonl(root / 'inputs.jsonl')
            exp = run['experiment']

            from .preflight import numerical_preflight

            report = numerical_preflight(
                model,
                tokenizer,
                rows,
                reader,
                exp['k'],
                exp['batch_size'],
                assigned[0],
                relevance_sign=exp.get('relevance_sign', -1),
                progress=lambda detail: update(stage='preflight', detail=detail),
            )
            atomic_json(root / 'attempts' / attempt / f'preflight{rank}.json', report)
            update(state='ready', stage='preflight_passed')

            while not (root / 'attempts' / attempt / 'go.json').exists():
                check()
                if time.time() - request['created_at'] > 3600:
                    raise RuntimeError('Preflight barrier timed out')
                from .runtime import pid_alive

                for peer in range(len(request['assignments'])):
                    record = root / f'worker{peer}.json'
                    if record.exists() and not pid_alive(read_json(record)['pid']):
                        raise RuntimeError(f'GPU {peer} exited before barrier')
                time.sleep(1)

            update(state='running')
            from internvl_benchmark.store import identity

            env = dict(
                torch=torch.__version__,
                transformers=__import__('transformers').__version__,
                gpu=torch.cuda.get_device_name(),
                dtype='float16',
                backend='native-adapted-sdpa',
                schedule_fingerprint=identity(request),
            )
            atomic_json(root / 'attempts' / attempt / f'environment{rank}.json', env)

            for layer in assigned:
                check()
                update(layer=layer, processed=0, stage='selecting')
                sel_meta = save_cdpruner_selection(root, run, layer, rows, model, reader, progress=update)
                check()
                started = time.monotonic()
                execute_config(root, run, layer, rows, model, tokenizer, reader, attempt, check=check, progress=update)
                gen_seconds = time.monotonic() - started
                atomic_json(
                    root / 'attempts' / attempt / f'timing{rank}_{layer_tag(layer)}.json',
                    dict(
                        layer=layer,
                        selection_seconds=sel_meta.get('selection_seconds'),
                        seconds=gen_seconds,
                        peak_vram_bytes=status.get('peak_vram_bytes'),
                    ),
                )
                update(completed_layers=[*status['completed_layers'], layer])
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
