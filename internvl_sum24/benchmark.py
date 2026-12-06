"""Full-test natural greedy generation and durable batch receipts."""
from pathlib import Path
import time
import numpy as np
from filelock import FileLock
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest
from internvl_topk_benchmark.config import GENERATION


def generate_batch(model, tokenizer, rows, projected, *, name):
    import torch
    from transformers import GenerationConfig
    from internvl_benchmark.adapter import fuse_and_compact
    if name not in ('top_k', 'base'):
        raise ValueError('Unknown benchmark configuration')
    with torch.inference_mode():
        fused = fuse_and_compact(model, rows, projected, topk=name == 'top_k')
        width = fused['input_ids'].shape[1]
        generated = model.generate(**fused, generation_config=GenerationConfig(**GENERATION))[:, width:].cpu().tolist()
    records = []
    for ids in generated:
        stopped = GENERATION['eos_token_id'] in ids
        if stopped:
            ids = ids[:ids.index(GENERATION['eos_token_id']) + 1]
        records.append(dict(prediction=tokenizer.decode(ids, skip_special_tokens=True), generated_ids=ids,
                            generated_length=len(ids), stop_reason='eos' if stopped else 'length'))
    return records


def execute_benchmark(root, run, name, rows, model, tokenizer, cache, *, attempt='',
                      generate_fn=None, progress=lambda **kw: None, check=lambda: None):
    from .state import benchmark_store
    import torch
    root = Path(root)
    store = benchmark_store(root, run, name)
    if len(rows) != run['policy']['test_count']:
        raise ValueError('Benchmark requires every test row')
    batch_size = run['policy']['batch_size']
    selection = None
    if name == 'top_k':
        selection = np.load(root/'benchmark'/'top_k'/'selection.npy', mmap_mode='r', allow_pickle=False)
        if selection.shape != (len(rows), run['policy']['k']) or selection.dtype != np.uint16:
            raise ValueError('Selection geometry differs')
        if (selection >= 1536).any() or (np.diff(selection.astype(np.int32), axis=1) <= 0).any():
            raise ValueError('Selection order or range differs')
    elif name != 'base':
        raise ValueError('Unknown benchmark configuration')
    generate_fn = generate_fn or generate_batch
    device = next(model.parameters()).device if model is not None else torch.device('cpu')
    def sync():
        if device.type == 'cuda': torch.cuda.synchronize(device)
    with FileLock(str(store.folder/'config.lock'), timeout=0):
        sync(); config_started = time.monotonic(); reused_rows = 0; generated_rows = 0
        if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
        for start in range(0, len(rows), batch_size):
            check()
            old = store.load(start)
            if old is not None:
                reused_rows += len(old['rows'])
                progress(stage='benchmark', config=name, processed=start+len(old['rows']), resumed=True)
                continue
            batch = [dict(row) for row in rows[start:start+batch_size]]
            if selection is not None:
                for offset, row in enumerate(batch): row['selection'] = selection[start+offset].tolist()
            features = [cache[row['feature_index']] for row in batch]
            if any(np.asarray(a).shape != (6, 256, 2048) or np.asarray(a).dtype != np.float16
                   or not np.isfinite(a).all() for a in features):
                raise ValueError('Invalid projected cache batch')
            sync(); started = time.monotonic()
            progress(stage='benchmark', config=name, processed=start, batch_start=time.time(), batch_offset=start)
            generated = generate_fn(model, tokenizer, batch, features, name=name)
            sync()
            if len(generated) != len(batch): raise ValueError('Generation count differs')
            records = [dict(value, sample_id=row['sample_id'], eval_id=row['eval_id'], question=row['question'],
                            reference=row['answer']) for row, value in zip(batch, generated)]
            store.commit(start, records, dict(attempt=attempt, seconds=time.monotonic()-started))
            generated_rows += len(batch)
            progress(stage='benchmark', config=name, processed=start+len(batch), batch_start=None)
        result = store.complete_rows()
        atomic_jsonl(store.folder/'predictions.jsonl', result)
        atomic_json(store.folder/'complete.json', dict(fingerprint=store.fingerprint, count=len(result),
                    predictions_sha256=digest(store.folder/'predictions.jsonl')))
        sync()
        peak = int(torch.cuda.max_memory_allocated(device)) if device.type == 'cuda' else 0
        timing = dict(fingerprint=store.fingerprint, attempt=attempt, seconds=time.monotonic()-config_started,
                      peak_vram_bytes=peak, resumed=bool(reused_rows), continuous=not bool(reused_rows),
                      generated_rows=generated_rows, reused_rows=reused_rows)
        # A report-only/reconnect pass must not replace a real timing by journal-read time.
        if generated_rows or not (store.folder/'timing.json').exists():
            atomic_json(store.folder/'timing.json', timing)
            atomic_json(store.folder/'attempts'/f'{attempt or "manual"}.json', timing)
        progress(stage='benchmark_done', config=name, processed=len(rows), batch_start=None,
                 peak_vram_bytes=peak)
    return result
