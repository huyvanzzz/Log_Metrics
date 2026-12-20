"""2-GPU benchmark worker: GPU0 = e_adaprune, GPU1 = prunesid_sim, every official test row, continuous per-row K.

Same flow as internvl_router.bench_worker.execute_loaded; differences: K arrays are continuous (exact-K batches via
`plan_batches_continuous`), selections come from `row_selection_any_k`, and the run reader is this package's."""
import argparse
from pathlib import Path
import time
import numpy as np
from filelock import FileLock
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, read_json, read_jsonl
from internvl_router.bench_worker import BenchmarkProgress
from internvl_router.selection import selection_matrix
from internvl_router.stage import ready_barrier, worker_session
from internvl_router.state import BenchmarkStore
from .config import METHODS
from .selection import (k_statistics, load_continuous_selection, plan_batches_continuous, row_selection_any_k,
                        verify_continuous_selection)


def configuration_plan(root, run, name):
    rows = read_jsonl(Path(root) / 'inputs.jsonl')
    order, ks = load_continuous_selection(root, name)
    plan = plan_batches_continuous(ks, [len(r['input_ids']) for r in rows], run['policy']['bench_batch'])
    return rows, order, ks, plan


def execute_continuous_benchmark(root, run, name, rows, model, tokenizer, cache, plan, order, ks, *, attempt='',
                                 generate_fn=None, progress=lambda **kw: None, check=lambda: None):
    """Commit every planned exact-K batch atomically; resumable; returns predictions in original eval order."""
    import torch
    root = Path(root)
    if len(rows) != run['policy']['test_count'] or len(order) != len(rows) or len(ks) != len(rows):
        raise ValueError('Benchmark requires every test row and one K per row')
    store = BenchmarkStore(root, run, name, plan)
    if generate_fn is None:
        from internvl_sum24.benchmark import generate_batch
        generate_fn = lambda *a, **kw: generate_batch(*a, name='top_k', **kw)
    device = next(model.parameters()).device if model is not None else torch.device('cpu')

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    with FileLock(str(store.folder / 'config.lock'), timeout=0):
        sync()
        started_config = time.monotonic()
        reused = generated = 0
        generation_seconds = 0.0
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        done = 0
        for batch_id, members in enumerate(plan):
            check()
            old = store.load(batch_id)
            if old is not None:
                reused += len(old['rows'])
                done += len(old['rows'])
                progress(stage='benchmark', processed=done, resumed=True)
                continue
            batch = []
            for i in members:
                row = dict(rows[i])
                row['selection'] = row_selection_any_k(order[i], int(ks[i])).tolist()
                batch.append(row)
            features = [cache[row['feature_index']] for row in batch]
            if any(np.asarray(a).shape != (6, 256, 2048) or np.asarray(a).dtype != np.float16 or not np.isfinite(a).all() for a in features):
                raise ValueError('Invalid projected cache batch')
            sync()
            started = time.monotonic()
            progress(stage='benchmark', processed=done, batch_start=time.time(), k=int(ks[members[0]]))
            output = generate_fn(model, tokenizer, batch, features)
            sync()
            if len(output) != len(batch):
                raise ValueError('Generation count differs')
            elapsed = time.monotonic() - started
            generation_seconds += elapsed
            records = [dict(value, sample_id=row['sample_id'], eval_id=row['eval_id'], question=row['question'],
                            reference=row['answer'], k=int(ks[i]), prompt_length=len(row['input_ids']))
                       for i, row, value in zip(members, batch, output)]
            store.commit(batch_id, records, dict(attempt=attempt, seconds=elapsed, k=int(ks[members[0]])))
            generated += len(batch)
            done += len(batch)
            progress(stage='benchmark', processed=done, batch_start=None)
        result = store.complete_rows()
        atomic_jsonl(store.folder / 'predictions.jsonl', result)
        atomic_json(store.folder / 'complete.json', dict(fingerprint=store.fingerprint, count=len(result),
                                                           predictions_sha256=digest(store.folder / 'predictions.jsonl')))
        sync()
        peak = int(torch.cuda.max_memory_allocated(device)) if device.type == 'cuda' else 0
        timing = dict(fingerprint=store.fingerprint, attempt=attempt, seconds=time.monotonic() - started_config,
                      generation_seconds=generation_seconds, peak_vram_bytes=peak, resumed=bool(reused),
                      continuous=not bool(reused), generated_rows=generated, reused_rows=reused, **k_statistics(ks))
        # A reconnect/report pass must not replace a real timing by journal-read time.
        if generated or not (store.folder / 'timing.json').exists():
            atomic_json(store.folder / 'timing.json', timing)
            atomic_json(store.folder / 'attempts' / f'{attempt or "manual"}.json', timing)
        progress(stage='benchmark_done', processed=len(rows), batch_start=None, peak_vram_bytes=peak)
    return result


def execute_loaded(root, run, schedule, rank, attempt, model, tokenizer, cache, update, check, *, preflight_fn=None, benchmark_fn=None):
    if preflight_fn is None:
        from internvl_sum24.preflight import numerical_preflight as preflight_fn
    benchmark_fn = benchmark_fn or execute_continuous_benchmark
    root = Path(root)
    name = METHODS[rank]
    verify_continuous_selection(root)
    rows, order, ks, plan = configuration_plan(root, run, name)
    update(stage='preflight', processed=0)
    # Stress at the largest budget this configuration uses: the heaviest batch it will ever see.
    k_max = int(ks.max())
    report = preflight_fn(model, tokenizer, rows, cache, selection_matrix(order, k_max), run['policy']['bench_batch'],
                          name='top_k', stage='benchmark', progress=lambda detail: update(detail=detail))
    folder = root / 'stages' / 'benchmark' / 'attempts' / attempt
    atomic_json(folder / f'preflight{rank}.json', dict(report, config=name, k_max=k_max))
    update(stage='preflight_barrier')
    ready_barrier(root, 'benchmark', rank, attempt, run['fingerprint'], schedule, check)
    store = BenchmarkStore(root, run, name, plan)
    initial = store.committed_rows()
    device = model.get_input_embeddings().weight.device
    if device.type == 'cuda':
        import torch
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    update(stage='benchmark', production_started=time.time(), processed=initial, initial_processed=initial)
    benchmark_fn(root, run, name, rows, model, tokenizer, cache, plan, order, ks, attempt=attempt, check=check,
                 progress=BenchmarkProgress(update, initial, len(rows)))
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    timing_file = root / 'benchmark' / name / 'timing.json'
    timing = read_json(timing_file)
    if timing.get('attempt') == attempt:
        timing.update(seconds=time.monotonic() - started)
        atomic_json(timing_file, timing)
        atomic_json(root / 'benchmark' / name / 'attempts' / f'{attempt}.json', timing)
    update(state='done', stage='done', processed=len(rows), production_ended=time.time(), batch_start=None)


def run_worker(path, rank, attempt):
    def body(run, schedule, update, check):
        import torch
        from transformers import AutoTokenizer
        from internvl_analysis.checkpoint import load_merged
        from internvl_benchmark.cache import CacheReader
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required')
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        execution = read_json(Path(path) / 'execution.json')
        model = load_merged(execution['model_dir'], 'cuda:0')
        model.eval().requires_grad_(False)
        if hasattr(model, 'gradient_checkpointing_disable'):
            model.gradient_checkpointing_disable()
        tokenizer = AutoTokenizer.from_pretrained(execution['model_dir'], trust_remote_code=True, use_fast=False, local_files_only=True)
        cache = CacheReader(execution['cache_receipt'])
        execute_loaded(path, run, schedule, rank, attempt, model, tokenizer, cache, update, check)

    from .state import read_adaptive_run
    worker_session(path, 'benchmark', rank, attempt, body,
                   run_reader=lambda root: read_adaptive_run(root, check_execution=True, stage='benchmark'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--rank', type=int, choices=(0, 1), required=True)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    run_worker(args.output, args.rank, args.attempt)
