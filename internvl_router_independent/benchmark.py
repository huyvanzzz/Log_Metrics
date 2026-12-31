"""Reuse original Layer-17 selection, generation and official scoring."""
from pathlib import Path
import time
import numpy as np

from internvl_benchmark.store import atomic_json, digest, read_json
from internvl_router_crb.benchmark import plan, generate as _generate
from .config import config_for
from .metrics import router_cost


def generate(work, output, name):
    import torch
    path = Path(output)/name/'generation_profile.json'
    device = torch.device('cuda:0')
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    _generate(Path(work), Path(output), name)
    torch.cuda.synchronize(device)
    # Preserve the first successful pass; reconnect/journal reads must not replace it.
    if not path.exists():
        atomic_json(path, dict(wall_seconds=time.perf_counter()-started,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                    scope='cache-assisted generation including model setup and preflight; not raw-image end-to-end'))


def score(work, output, name):
    from internvl_router.bench_worker import configuration_plan
    from internvl_router.state import BenchmarkStore
    from internvl_router.data import load_dataset
    from internvl_benchmark.scoring import score_rows
    from internvl_router_reg.policy import flops_summary
    work, output = Path(work), Path(output)
    root = output/name
    run = read_json(root/'config.json')
    _, _, ks, batches = configuration_plan(root, run, name)
    records = BenchmarkStore(root, run, name, batches).finalized_rows()
    if len(records) != 16817 or not np.array_equal([r['k'] for r in records], ks):
        raise ValueError('Official test coverage or selected budget mismatch')
    a = load_dataset(work)['arrays']
    flops = flops_summary(a['prompt_length'], ks, np.diff(a['q_offsets']), cells=16)
    flops['router'] = float(router_cost(config_for(name), np.diff(a['q_offsets'])).mean())
    flops['total'] = flops['router'] + flops['llm']
    policy = read_json(root/'lambda.json')
    result = dict(variant=name, count=len(records), mean_k=float(ks.mean()), lam=policy['lam'],
                  calibration_source='validation', budget_drift=policy['budget_drift'],
                  router_gflops=flops['router']/1e9, total_tflops=flops['total']/1e12,
                  ratio_to_base=flops['total']/flops['base_llm'],
                  **score_rows(records, expected_count=16817)['metrics'])
    atomic_json(root/'scores.json', result)
    return result
