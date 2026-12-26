"""GPU subprocess worker for MVPruner Layer-16 (200->60 & 100->28) online benchmark."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import threading
import time

from internvl_benchmark.store import atomic_json, atomic_jsonl, read_json, read_jsonl
from .config import method_config


def _batch_file(batches_dir: Path, start: int) -> Path:
    return batches_dir / f'batch_{int(start):06d}.jsonl'


def _timing_file(batches_dir: Path, start: int) -> Path:
    return batches_dir / f'batch_{int(start):06d}.timing.json'


def execute_mvpruner_config(
    root: Path,
    *,
    config_name: str,
    batch_size: int,
    rows: list[dict],
    model,
    tokenizer,
    reader,
    session,
    attempt: str,
    rank: int,
    batch_starts: list[int] | None = None,
    generate_fn=None,
    progress=lambda **kw: None,
) -> int:
    import torch
    from internvl_baseline_bench.engine import generate_batch
    from internvl_online_pruning.worker import prefetch_batches

    gen_fn = generate_batch if generate_fn is None else generate_fn
    method = method_config(config_name)
    batches_dir = Path(root) / 'configs' / config_name / 'batches'
    batches_dir.mkdir(parents=True, exist_ok=True)

    starts = (
        list(range(0, len(rows), int(batch_size)))
        if batch_starts is None
        else [int(s) for s in batch_starts]
    )
    pending = []
    processed = 0
    for start in starts:
        bfile = _batch_file(batches_dir, start)
        tfile = _timing_file(batches_dir, start)
        if bfile.exists() and tfile.exists():
            processed += len(read_jsonl(bfile))
            progress(stage='generation', processed=processed)
        else:
            pending.append(start)

    device = next(model.parameters()).device
    on_cuda = device.type == 'cuda'

    def sync():
        if on_cuda:
            torch.cuda.synchronize(device)

    for start, features in prefetch_batches(rows, reader, pending, int(batch_size)):
        batch = rows[start:start + int(batch_size)]
        sync()
        t0 = time.monotonic()
        generated = gen_fn(model, tokenizer, batch, features, method, session=session, max_new_tokens=512)
        sync()
        elapsed = time.monotonic() - t0

        if len(generated) != len(batch):
            raise ValueError('generate_batch returned unexpected batch length')
        records = [
            dict(
                value,
                sample_id=r['sample_id'],
                eval_id=r['eval_id'],
                question=r['question'],
                reference=r['answer'],
            )
            for r, value in zip(batch, generated)
        ]
        atomic_jsonl(_batch_file(batches_dir, start), records)
        atomic_json(
            _timing_file(batches_dir, start),
            dict(
                start=int(start),
                count=len(records),
                elapsed_s=float(elapsed),
                rank=int(rank),
                attempt=str(attempt),
            ),
        )
        processed += len(records)
        progress(stage='generation', processed=processed)
        del features, batch, generated

    return processed


def run_worker(root_dir: str, rank: int, config_name: str, attempt: str):
    root = Path(root_dir).resolve()
    status_path = root / f'status_rank{rank}.json'
    lock = threading.Lock()
    current = dict(
        state='starting',
        stage='loading_model',
        config=config_name,
        rank=int(rank),
        attempt=str(attempt),
        pid=os.getpid(),
        processed=0,
        heartbeat=time.time(),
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

    session = None
    try:
        import torch
        from transformers import AutoTokenizer

        from internvl_baseline_bench.engine import BaselinePruningSession
        from internvl_baseline_bench.preflight import numerical_preflight
        from internvl_benchmark.adapter import load_llm
        from internvl_benchmark.cache import CacheReader

        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required for GPU worker')
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        run = read_json(root / 'run.json')
        execution = read_json(root / 'execution.json')
        batch_size = int(run['batch_size'])
        method = method_config(config_name)

        write_status(stage='loading_model')
        model = load_llm(execution['model_dir'], 'cuda:0')
        model.eval().requires_grad_(False)
        if hasattr(model, 'gradient_checkpointing_disable'):
            model.gradient_checkpointing_disable()
        tokenizer = AutoTokenizer.from_pretrained(
            execution['model_dir'],
            trust_remote_code=True,
            use_fast=False,
            local_files_only=True,
        )
        reader = CacheReader(execution['cache_receipt'])
        rows = read_jsonl(root / 'test_inputs.jsonl')
        longest = max(len(r['input_ids']) for r in rows)

        session = BaselinePruningSession(
            model,
            method,
            batch_capacity=batch_size,
            max_prompt_length=longest,
            max_new_tokens=512,
        )

        if run.get('run_preflight', True):
            write_status(stage='preflight')
            pf_report = numerical_preflight(
                model,
                tokenizer,
                rows,
                reader,
                method,
                batch_size,
                session,
                progress=lambda detail: write_status(stage=f'preflight:{detail}'),
            )
            atomic_json(root / f'preflight_rank{rank}_{config_name}.json', pf_report)

        write_status(state='ready', stage='waiting_go')
        go_file = root / 'go.json'
        while not go_file.exists():
            time.sleep(0.5)

        write_status(state='running', stage='generation')
        shard_starts = None
        sched_path = root / 'shard_schedule.json'
        if sched_path.exists():
            sched = read_json(sched_path)
            if sched.get('config') == config_name and rank < len(sched.get('shards', [])):
                shard_starts = [int(s) for s in sched['shards'][rank]]

        execute_mvpruner_config(
            root,
            config_name=config_name,
            batch_size=batch_size,
            rows=rows,
            model=model,
            tokenizer=tokenizer,
            reader=reader,
            session=session,
            attempt=attempt,
            rank=rank,
            batch_starts=shard_starts,
            progress=lambda **kw: write_status(state='running', **kw),
        )
        write_status(state='done', stage='done')
    except BaseException as exc:
        write_status(state='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if session is not None:
            session.close()
        stop_event.set()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    run_worker(args.root, args.rank, args.config, args.attempt)


if __name__ == '__main__':
    main()
