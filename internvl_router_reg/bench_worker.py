"""Benchmark worker: one regression router (soft-BCE or MSE) per GPU, every official test row.

Same flow as internvl_router.bench_worker.execute_loaded; only the configuration names and the run reader differ."""
import argparse
from pathlib import Path
import time
from internvl_benchmark.store import atomic_json, read_json
from internvl_router.bench_worker import BenchmarkProgress, configuration_plan
from internvl_router.selection import selection_matrix, verify_selection
from internvl_router.stage import ready_barrier, worker_session
from internvl_router.state import BenchmarkStore
from .config import LOSSES
from .state import read_reg_run


def execute_loaded(root, run, schedule, rank, attempt, model, tokenizer, cache, update, check, *, preflight_fn=None, benchmark_fn=None):
    from internvl_router.benchmark import execute_benchmark
    if preflight_fn is None:
        from internvl_sum24.preflight import numerical_preflight as preflight_fn
    benchmark_fn = benchmark_fn or execute_benchmark
    root = Path(root)
    loss = LOSSES[rank]
    verify_selection(root)
    rows, order, ks, plan = configuration_plan(root, run, loss)
    update(stage='preflight', processed=0)
    # Stress at the largest budget this configuration uses: the heaviest batch it will ever see.
    k_max = int(ks.max())
    report = preflight_fn(model, tokenizer, rows, cache, selection_matrix(order, k_max), run['policy']['bench_batch'],
                          name='top_k', stage='benchmark', progress=lambda detail: update(detail=detail))
    folder = root / 'stages' / 'benchmark' / 'attempts' / attempt
    atomic_json(folder / f'preflight{rank}.json', dict(report, config=loss, k_max=k_max))
    update(stage='preflight_barrier')
    ready_barrier(root, 'benchmark', rank, attempt, run['fingerprint'], schedule, check)
    store = BenchmarkStore(root, run, loss, plan)
    initial = store.committed_rows()
    device = model.get_input_embeddings().weight.device
    if device.type == 'cuda':
        import torch
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    update(stage='benchmark', production_started=time.time(), processed=initial, initial_processed=initial)
    benchmark_fn(root, run, loss, rows, model, tokenizer, cache, plan, order, ks, attempt=attempt, check=check,
                 progress=BenchmarkProgress(update, initial, len(rows)))
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    timing_file = root / 'benchmark' / loss / 'timing.json'
    timing = read_json(timing_file)
    if timing.get('attempt') == attempt:
        timing.update(seconds=time.monotonic() - started)
        atomic_json(timing_file, timing)
        atomic_json(root / 'benchmark' / loss / 'attempts' / f'{attempt}.json', timing)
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

    worker_session(path, 'benchmark', rank, attempt, body,
                   run_reader=lambda root: read_reg_run(root, check_execution=True, stage='benchmark'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--rank', type=int, choices=(0, 1), required=True)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    run_worker(args.output, args.rank, args.attempt)
