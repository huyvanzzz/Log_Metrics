"""Official generation uses the pinned benchmark's K buckets, scoring and batch journal."""
import os
import numpy as np
from internvl_benchmark.store import atomic_json, digest, identity, read_json
from internvl_router.selection import build_selection, selection_matrix
from internvl_router.bench_worker import configuration_plan
from internvl_router.state import BenchmarkStore
from internvl_router.benchmark import execute_benchmark
from internvl_router_reg.policy import flops_summary
from .metrics import router_cost, update_cost


def plan(work, output, reader, name, classes, batch, checkpoint):
    root = output/name
    if not (root/'inputs.jsonl').exists():
        # A hard link is optional on Kaggle's two mounts.
        import shutil
        try:
            os.link(work/'inputs.jsonl', root/'inputs.jsonl')
        except OSError:
            shutil.copyfile(work/'inputs.jsonl', root/'inputs.jsonl')
    if digest(root/'inputs.jsonl') != digest(work/'inputs.jsonl'):
        raise ValueError('Different official inputs in the output folder')
    policy = dict(bench_batch=batch, test_count=16817, checkpoint=checkpoint, version=read_json(work/'version.json'),
                  inputs=digest(root/'inputs.jsonl'), variant=name, classes_sha=identity(classes.tolist()))
    fingerprint = identity(policy)
    run = dict(policy=policy, identities=dict(benchmark={name: fingerprint}), fingerprint=fingerprint)
    build_selection(root, reader, {name: classes}, loss_names=[name], fingerprint=fingerprint)
    atomic_json(root/'config.json', run)


def generate(work, output, name, *, batch_worker=None, rank=0):
    import torch
    from transformers import AutoTokenizer
    from internvl_analysis.checkpoint import load_merged
    from internvl_benchmark.cache import CacheReader
    from internvl_router.selection import verify_selection
    from internvl_sum24.preflight import numerical_preflight
    root = output/name
    verify_selection(root)
    run = read_json(root/'config.json')
    rows, order, ks, batches = configuration_plan(root, run, name)
    store = BenchmarkStore(root, run, name, batches)
    if (store.folder/'complete.json').exists():
        store.finalized_rows()
        return
    spec = read_json(work/'execution.json')
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_merged(spec['model_dir'], 'cuda:0')
    model.eval().requires_grad_(False)
    if hasattr(model, 'gradient_checkpointing_disable'):
        model.gradient_checkpointing_disable()
    tokenizer = AutoTokenizer.from_pretrained(spec['model_dir'], trust_remote_code=True,
                                              use_fast=False, local_files_only=True)
    cache = CacheReader(spec['cache'])
    report = numerical_preflight(model, tokenizer, rows, cache, selection_matrix(order, int(ks.max())),
                                 run['policy']['bench_batch'], name='top_k', stage='benchmark')
    report_name = 'preflight.json' if batch_worker is None else f'preflight_gpu{rank}.json'
    atomic_json(root/report_name, report)
    if batch_worker is not None:
        return batch_worker(store, batches, rows, order, ks, model, tokenizer, cache)

    def progress(**state):
        count = state.get('processed', 0)
        if count % 128 == 0 or count == len(rows):
            print(name, count, '/', len(rows), flush=True)

    execute_benchmark(root, run, name, rows, model, tokenizer, cache, batches, order, ks, progress=progress)


def score(work, output, name):
    from internvl_router.data import load_dataset
    from internvl_benchmark.scoring import score_rows
    root = output/name
    run = read_json(root/'config.json')
    _, _, ks, batches = configuration_plan(root, run, name)
    records = BenchmarkStore(root, run, name, batches).finalized_rows()
    if len(records) != 16817 or not np.array_equal([r['k'] for r in records], ks):
        raise ValueError('Official test coverage or K mismatch')
    a = load_dataset(work)['arrays']
    length = np.diff(a['q_offsets'])
    cost = flops_summary(a['prompt_length'], ks, length, cells=16)
    update_cost(cost, router_cost(name, length).mean())
    result = dict(variant=name, count=len(records), mean_k=float(ks.mean()), router_gflops=cost['router']/1e9,
                  total_tflops=cost['total']/1e12, ratio_to_base=cost['ratio_to_base'],
                  **score_rows(records, expected_count=16817)['metrics'])
    atomic_json(root/'scores.json', result)
    return result
