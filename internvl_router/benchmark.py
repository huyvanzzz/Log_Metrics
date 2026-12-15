"""Full-test natural greedy generation with a per-row K. Rows are batched by K to avoid padding to the largest K."""
from pathlib import Path
import time
import numpy as np
from filelock import FileLock
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest
from .selection import row_selection
from .state import BenchmarkStore


def execute_benchmark(root, run, name, rows, model, tokenizer, cache, plan, order, ks, *, attempt='',
                      generate_fn=None, progress=lambda **kw: None, check=lambda: None):
    """Commit every planned batch atomically; resumable; returns predictions in original eval order."""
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
                row['selection'] = row_selection(order[i], int(ks[i])).tolist()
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
            records = [dict(value, sample_id=row['sample_id'], eval_id=row['eval_id'], question=row['question'],
                            reference=row['answer'], k=int(ks[i]), prompt_length=len(row['input_ids']))
                       for i, row, value in zip(members, batch, output)]
            store.commit(batch_id, records, dict(attempt=attempt, seconds=time.monotonic() - started, k=int(ks[members[0]])))
            generated += len(batch)
            done += len(batch)
            progress(stage='benchmark', processed=done, batch_start=None)
        result = store.complete_rows()
        atomic_jsonl(store.folder / 'predictions.jsonl', result)
        atomic_json(store.folder / 'complete.json', dict(fingerprint=store.fingerprint, count=len(result),
                                                           predictions_sha256=digest(store.folder / 'predictions.jsonl')))
        sync()
        peak = int(torch.cuda.max_memory_allocated(device)) if device.type == 'cuda' else 0
        timing = dict(fingerprint=store.fingerprint, attempt=attempt, seconds=time.monotonic() - started_config, peak_vram_bytes=peak,
                      resumed=bool(reused), continuous=not bool(reused), generated_rows=generated, reused_rows=reused)
        # A reconnect/report pass must not replace a real timing by journal-read time.
        if generated or not (store.folder / 'timing.json').exists():
            atomic_json(store.folder / 'timing.json', timing)
            atomic_json(store.folder / 'attempts' / f'{attempt or "manual"}.json', timing)
        progress(stage='benchmark_done', processed=len(rows), batch_start=None, peak_vram_bytes=peak)
    return result
