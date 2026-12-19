"""Load-balanced multi-config GPU worker for DriveLM Official Val inference."""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import threading
import time

import numpy as np

from internvl_benchmark.store import atomic_json, atomic_jsonl, read_json, read_jsonl
from .data import VISUAL


def _batch_file(batches_dir: Path, start: int) -> Path:
    return batches_dir / f'batch_{int(start):06d}.jsonl'


def _timing_file(batches_dir: Path, start: int) -> Path:
    return batches_dir / f'batch_{int(start):06d}.timing.json'


def generate_val_batch(
    model,
    tokenizer,
    rows: list[dict],
    projected: list[np.ndarray],
    *,
    topk: bool,
) -> list[dict]:
    """Natural-EOS native generation matching internvl_topk_benchmark.generation.generate_batch."""
    import torch
    from transformers import GenerationConfig
    from internvl_benchmark.adapter import fuse_and_compact
    from internvl_topk_benchmark.config import GENERATION

    with torch.inference_mode():
        fused = fuse_and_compact(model, rows, projected, topk=bool(topk))
        width = fused['input_ids'].shape[1]
        result = model.generate(
            **fused,
            generation_config=GenerationConfig(**GENERATION),
        )[:, width:].cpu().tolist()

    eos_id = GENERATION['eos_token_id']
    records: list[dict] = []
    for ids in result:
        stopped = eos_id in ids
        if stopped:
            ids = ids[:ids.index(eos_id) + 1]
        records.append(
            dict(
                prediction=tokenizer.decode(ids, skip_special_tokens=True),
                generated_ids=ids,
                generated_length=len(ids),
                stop_reason='eos' if stopped else 'length',
            )
        )
    return records


def execute_val_config(
    root,
    *,
    config_name: str,
    batch_size: int,
    rows: list[dict],
    selection: np.ndarray | None,
    model,
    tokenizer,
    projected_arr,
    attempt: str,
    rank: int = 0,
    batch_starts: list[int] | None = None,
    generate_fn=None,
    progress=lambda **kw: None,
) -> int:
    """Execute one config (Full_1536 with selection=None or Top-K with selection) with atomic resume."""
    if generate_fn is None:
        generate_fn = generate_val_batch

    topk = selection is not None
    if topk and len(selection) != len(rows):
        raise ValueError(
            f'{config_name}: selection length {len(selection)} != rows length {len(rows)}'
        )

    root = Path(root)
    batches_dir = root / 'configs' / config_name / 'batches'
    batches_dir.mkdir(parents=True, exist_ok=True)

    torch = None
    device = None
    if model is not None:
        import torch
        device = next(model.parameters()).device
    on_cuda = device is not None and device.type == 'cuda'

    def sync():
        if on_cuda:
            torch.cuda.synchronize(device)

    processed = 0
    k_val = int(selection.shape[1]) if topk else VISUAL
    starts = (
        list(range(0, len(rows), int(batch_size)))
        if batch_starts is None
        else [int(s) for s in batch_starts]
    )
    for start in starts:
        bfile = _batch_file(batches_dir, start)
        tfile = _timing_file(batches_dir, start)
        if bfile.exists() and tfile.exists():
            old = read_jsonl(bfile)
            processed += len(old)
            progress(stage='generation', current_config=config_name, processed=processed)
            continue

        batch_rows = rows[start:start + int(batch_size)]
        if topk:
            batch = [
                dict(r, selection=selection[start + i].tolist())
                for i, r in enumerate(batch_rows)
            ]
        else:
            batch = [dict(r) for r in batch_rows]
        projected = [projected_arr[int(r['feature_index'])] for r in batch]

        sync()
        t0 = time.monotonic()
        generated = generate_fn(model, tokenizer, batch, projected, topk=topk)
        sync()
        elapsed = time.monotonic() - t0

        if len(generated) != len(batch):
            raise ValueError(
                f'{config_name}: generate_fn returned {len(generated)} items, expected {len(batch)}'
            )

        records = [
            {
                'id': str(r['id']),
                'eval_id': int(r.get('eval_id', r.get('row_index', start + i))),
                'question': str(r['raw_question']),
                'answer': str(value['prediction']),
                'generated_length': int(value.get('generated_length', 0)),
                'stop_reason': str(value.get('stop_reason', '')),
            }
            for i, (r, value) in enumerate(zip(batch, generated))
        ]
        atomic_jsonl(bfile, records)
        atomic_json(
            tfile,
            {
                'start': int(start),
                'count': len(records),
                'elapsed_s': float(elapsed),
                'rank': int(rank),
                'attempt': str(attempt),
                'topk': bool(topk),
                'k': int(k_val),
            },
        )
        processed += len(records)
        progress(stage='generation', current_config=config_name, processed=processed)

    return processed


def _config_batch_size(run: dict, config_name: str) -> int:
    by_cfg = run.get('config_batch_sizes') or {}
    if config_name in by_cfg:
        return int(by_cfg[config_name])
    if config_name == 'Full_1536':
        return int(run.get('batch_size_full', 4))
    return int(run.get('batch_size_topk', 8))


def run_worker(root_dir: str, rank: int, config_names: list[str], attempt: str) -> None:
    """Load model/tokenizer once on GPU `rank` and run assigned configs sequentially."""
    if not config_names:
        raise ValueError('config_names must be non-empty')

    root = Path(root_dir).resolve()
    status_path = root / f'status_rank{rank}.json'
    lock = threading.Lock()
    current = {
        'state': 'starting',
        'stage': 'loading_model',
        'configs': list(config_names),
        'current_config': config_names[0],
        'rank': int(rank),
        'attempt': str(attempt),
        'pid': os.getpid(),
        'processed': 0,
        'heartbeat': time.time(),
    }

    def write_status(**updates):
        with lock:
            current.update(updates)
            current['heartbeat'] = time.time()
            atomic_json(status_path, dict(current))

    stop_event = threading.Event()

    def hb():
        while not stop_event.wait(10):
            write_status()

    hb_thread = threading.Thread(target=hb, daemon=True)
    hb_thread.start()

    model = None
    projected_arr = None
    try:
        import torch
        from transformers import AutoTokenizer
        from internvl_analysis.checkpoint import load_merged

        write_status(stage='loading_model')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required for GPU worker')
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        run = read_json(root / 'run.json')
        execution = read_json(root / 'execution.json')
        k = int(run['k'])

        model = load_merged(execution['model_dir'], 'cuda:0')
        model.eval().requires_grad_(False)
        if hasattr(model, 'gradient_checkpointing_disable'):
            model.gradient_checkpointing_disable()
        tokenizer = AutoTokenizer.from_pretrained(
            execution['model_dir'],
            trust_remote_code=True,
            use_fast=False,
            local_files_only=True,
        )
        projected_path = execution.get('projected_path') or str(
            Path(execution['cache_dir']) / 'projected.npy'
        )
        projected_arr = np.load(str(projected_path), mmap_mode='r')
        rows = read_jsonl(root / 'inputs.jsonl')

        write_status(state='ready', stage='waiting_go')
        go_file = root / 'go.json'
        while not go_file.exists():
            time.sleep(0.5)

        base_processed = 0
        for cname in config_names:
            batch_size = _config_batch_size(run, cname)
            selection = None
            if cname != 'Full_1536':
                sel_path = root / 'configs' / cname / 'selection.npy'
                selection = np.load(str(sel_path), mmap_mode='r')
                if selection.shape != (len(rows), k):
                    raise ValueError(
                        f'{cname}: selection shape mismatch {selection.shape} vs ({len(rows)}, {k})'
                    )

            write_status(
                state='running',
                stage='generation',
                current_config=cname,
                processed=base_processed,
            )

            def _on_progress(base=base_processed, cfg=cname, **kw):
                cfg_done = int(kw.get('processed', 0))
                write_status(
                    state='running',
                    stage=kw.get('stage', 'generation'),
                    current_config=cfg,
                    processed=base + cfg_done,
                )

            done_cfg = execute_val_config(
                root,
                config_name=cname,
                batch_size=batch_size,
                rows=rows,
                selection=selection,
                model=model,
                tokenizer=tokenizer,
                projected_arr=projected_arr,
                attempt=attempt,
                rank=rank,
                batch_starts=(
                    [int(s) for s in sched['shards'][rank]]
                    if (
                        (root / 'shard_schedule.json').exists()
                        and (sched := read_json(root / 'shard_schedule.json')).get('config') == cname
                        and rank < len(sched.get('shards', []))
                    )
                    else None
                ),
                progress=_on_progress,
            )
            base_processed += done_cfg
            write_status(
                state='running',
                stage='generation',
                current_config=cname,
                processed=base_processed,
            )
            if selection is not None:
                del selection

        write_status(state='done', stage='done', processed=base_processed)
    except BaseException as exc:
        write_status(state='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        stop_event.set()
        if projected_arr is not None:
            del projected_arr
        if model is not None:
            del model
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description='DriveLM Official Val multi-config GPU worker.')
    parser.add_argument('--root', required=True)
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--configs', required=True, help='Comma-separated list of config names')
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args(argv)
    config_names = [c.strip() for c in args.configs.split(',') if c.strip()]
    run_worker(args.root, args.rank, config_names, args.attempt)


if __name__ == '__main__':
    main()
