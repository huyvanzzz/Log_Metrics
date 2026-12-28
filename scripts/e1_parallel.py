"""Kaggle E1 generation. Two isolated CUDA processes share an atomic batch journal."""
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from filelock import FileLock


def schedule(batches, lengths, ks, store):
    """Longest padded prefill first. Only batch execution order changes."""
    if sorted(i for group in batches for i in group) != list(range(len(ks))):
        raise ValueError("Missing or duplicate official indices")
    costs = {}
    for index, group in enumerate(batches):
        if not group or len({ks[i] for i in group}) != 1:
            raise ValueError("Expected a nonempty single-K batch")
        if store.load(index) is None:
            width = max(lengths[i] for i in group) - 1536 + int(ks[group[0]])
            costs[index] = width * len(group)
    return sorted(costs, key=costs.get, reverse=True)


def claim(queue, pending):
    # The cursor only lives for this launch. After interruption the journal is authoritative.
    with FileLock(str(queue/'cursor.lock')):
        cursor = queue/'cursor'
        offset = int(cursor.read_text())
        if offset >= len(pending):
            return None
        cursor.write_text(str(offset + 1))
        return pending[offset]


def consume(queue, rank, store, batches, rows, order, ks, model, tokenizer, cache):
    from internvl_benchmark.store import read_json
    from internvl_router.selection import row_selection
    from internvl_sum24.benchmark import generate_batch

    job = read_json(queue/'plan.json')
    if job['fingerprint'] != store.fingerprint:
        raise ValueError("Worker selection changed")
    count = 0
    started = time.monotonic()
    while (index := claim(queue, job['pending'])) is not None:
        members = batches[index]
        batch = [dict(rows[i], selection=row_selection(order[i], int(ks[i])).tolist()) for i in members]
        features = [cache[r['feature_index']] for r in batch]
        if any(a.shape != (6, 256, 2048) or a.dtype != np.float16 or not np.isfinite(a).all()
               for a in features):
            raise ValueError("Invalid projected cache batch")
        start = time.monotonic()
        answers = generate_batch(model, tokenizer, batch, features, name='top_k')
        records = [dict(answer, sample_id=r['sample_id'], eval_id=r['eval_id'], question=r['question'],
                        reference=r['answer'], k=int(ks[i]), prompt_length=len(r['input_ids']))
                   for r, i, answer in zip(batch, members, answers, strict=True)]
        store.commit(index, records, dict(gpu=rank, seconds=time.monotonic()-start, k=int(ks[members[0]])))
        count += len(batch)
        if count % 128 < len(batch):
            print(f'GPU {rank}: {count} QA', flush=True)
    print(f'GPU {rank}: {count} QA in {time.monotonic()-started:.1f}s', flush=True)


def launch(work, output, source, queue, devices, name='E1'):
    jobs = []
    try:
        for rank, device in enumerate(devices):
            path = output/f'{name}_gpu{rank}.log'
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, PYTHONPATH=str(source), PYTHONUNBUFFERED='1')
            with path.open('a', encoding='utf8') as log:
                proc = subprocess.Popen([sys.executable, '-m', 'internvl_router_crb.parallel',
                                         str(work), str(output), str(queue), str(rank), name],
                                        cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT)
            jobs.append((proc, path))
        while True:
            statuses = [p.poll() for p, _ in jobs]
            for status, (_, path) in zip(statuses, jobs):
                if status not in (None, 0):
                    raise RuntimeError(f'{path}: {path.read_text(errors="replace")[-3500:]}')
            if all(s == 0 for s in statuses):
                break
            time.sleep(3)
        for _, path in jobs:
            print(path.read_text(errors='replace').splitlines()[-1])
    finally:
        for p, _ in jobs:
            if p.poll() is None:
                p.terminate()
                p.wait()


def parallel_generate(work, output, source, max_gpus=2, name='E1'):
    import torch
    from tempfile import TemporaryDirectory
    from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, read_json
    from internvl_router.bench_worker import configuration_plan
    from internvl_router.selection import verify_selection
    from internvl_router.state import BenchmarkStore

    root = output/name
    with FileLock(str(output/f'{name}.lock'), timeout=0):
        verify_selection(root)
        run = read_json(root/'config.json')
        rows, _, ks, batches = configuration_plan(root, run, name)
        if len(rows) != 16817 or len(ks) != len(rows) or digest(root/'inputs.jsonl') != run['policy']['inputs']:
            raise ValueError("Official inputs mismatch")
        store = BenchmarkStore(root, run, name, batches)
        folder = store.folder
        if (folder/'complete.json').exists():
            store.finalized_rows()
            print(f'{name}: verified existing generation', folder)
            return
        pending = schedule(batches, [len(r['input_ids']) for r in rows], ks, store)
        remaining = sum(len(batches[i]) for i in pending)
        if pending:
            count = min(2, max_gpus, torch.cuda.device_count(), len(pending))
            if count < 1:
                raise RuntimeError('Enable a GPU')
            visible = os.environ.get('CUDA_VISIBLE_DEVICES')
            devices = visible.split(',')[:count] if visible else list(map(str, range(count)))
            print(f'{name}: GPU devices', devices, 'QA pending', remaining, 'resuming', len(rows)-remaining, flush=True)
            with TemporaryDirectory(dir=work) as directory:
                queue = Path(directory)
                atomic_json(queue/'plan.json', dict(pending=pending, fingerprint=store.fingerprint))
                (queue/'cursor').write_text('0')
                launch(work, output, source, queue, devices, name=name)
        records = store.complete_rows()
        if ([r['eval_id'] for r in records] != list(range(16817)) or
                [r['sample_id'] for r in records] != [f'test-{i}' for i in range(16817)] or
                not np.array_equal([r['k'] for r in records], ks)):
            raise ValueError("Official coverage/order/K mismatch")
        atomic_jsonl(folder/'predictions.jsonl', records)
        atomic_json(folder/'complete.json', dict(fingerprint=store.fingerprint, count=len(records),
                    predictions_sha256=digest(folder/'predictions.jsonl')))
        store.finalized_rows()
        print(f'{name}: verified 16,817 predictions', folder)


if __name__ == '__main__':
    from functools import partial
    from .benchmark import generate
    work, output, queue, rank, *rest = sys.argv[1:]
    name = rest[0] if rest else 'E1'
    generate(Path(work), Path(output), name, batch_worker=partial(consume, Path(queue), int(rank)),
             rank=int(rank))

