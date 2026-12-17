"""Worker: one GPU, one stage ('verify' on GPU0, 'export' on both). Launched by `internvl_router.stage.launch`."""
import argparse
import statistics
import time
from pathlib import Path
import numpy as np
from internvl_analysis.storage import PromptShard, shard_indices
from internvl_benchmark.store import atomic_json, read_json, read_jsonl
from internvl_router.stage import worker_session
from .config import BATCH_SIZE, LAYER, SHARDS, VISUAL_TOKENS
from .export import batch_attention, batches, read_features
from .inputs import load_tokenizer, tokenize_row
from .state import read_attn_run


def shard_config(root, run):
    return dict(count=run['counts']['labels'], shards=SHARDS, layers=[LAYER], visual_tokens=VISUAL_TOKENS, output=str(Path(root) / 'export_work'),
                fingerprint=run['fingerprint'])


def run_verify(root, run, model, reader, update, check, *, operations=None):
    """The official-test rows chosen at prepare, measured with the export's code path. Writes verify/attention.npy and timing.json."""
    folder = Path(root) / 'verify'
    folder.mkdir(exist_ok=True)
    rows = read_jsonl(Path(root) / 'verify_rows.jsonl')
    out = np.zeros((len(rows), VISUAL_TOKENS), np.float32)
    seconds = []
    for start, stop in batches(len(rows), run['policy']['batch_size']):
        check()
        began = time.monotonic()
        out[start:stop] = batch_attention(model, rows[start:stop], read_features(reader, rows[start:stop], strict=operations is None),
                                          layer=run['policy']['layer'], operations=operations)
        if operations is None:
            import torch
            torch.cuda.synchronize()
        seconds.append(time.monotonic() - began)
        update(stage='verify', processed=stop)
    np.save(folder / 'attention.npy', out)
    timing = dict(rows=len(rows), batches=len(seconds), batch_size=run['policy']['batch_size'], total_seconds=sum(seconds),
                  median_batch_seconds=statistics.median(seconds), first_batch_seconds=seconds[0],
                  rows_per_second_median=run['policy']['batch_size'] / max(statistics.median(seconds), 1e-9))
    atomic_json(folder / 'timing.json', timing)
    return timing


def run_export(root, run, rank, model, reader, tokenizer, render, update, check, *, operations=None):
    """This rank's half of the labelled rows, in fixed batches, each committed with a checksum receipt (resumable)."""
    rows = read_jsonl(Path(root) / 'rows.jsonl')
    config = shard_config(root, run)
    indices = shard_indices(config['count'], rank, SHARDS)
    shard = PromptShard(config, rank)
    size = run['policy']['batch_size']
    update(stage='export', processed=len(shard.done))
    for start, stop in batches(len(indices), size):
        check()
        done = [i in shard.done for i in range(start, stop)]
        if all(done):
            continue
        if any(done):
            raise ValueError('Partial fixed batch commit')
        batch = [tokenize_row(rows[i], tokenizer, render) for i in indices[start:stop]]
        values = batch_attention(model, batch, read_features(reader, batch, strict=operations is None), layer=run['policy']['layer'],
                                 operations=operations)
        shard.commit(start, values[:, None, :])
        update(stage='export', processed=stop)
    return len(indices)


def run_worker(root, stage, rank, attempt):
    def body(run, schedule, update, check):
        import torch
        from internvl_analysis.checkpoint import load_merged
        from internvl_benchmark.cache import CacheReader
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required')
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        execution = read_json(Path(root) / 'execution.json')
        reader = CacheReader(execution['cache_receipt'])
        update(stage='load_model')
        model = load_merged(execution['model_dir'], 'cuda:0').requires_grad_(False)
        check()
        with torch.inference_mode():
            if stage == 'verify':
                run_verify(root, run, model, reader, update, check)
            else:
                tokenizer, render = load_tokenizer(execution['model_dir'])
                run_export(root, run, rank, model, reader, tokenizer, render, update, check)
        update(state='done', stage='done')

    worker_session(root, stage, rank, attempt, body, run_reader=lambda r: read_attn_run(r, check_execution=True))


def main(stage):
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--rank', type=int, choices=(0, 1), required=True)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    run_worker(args.output, stage, args.rank, args.attempt)
