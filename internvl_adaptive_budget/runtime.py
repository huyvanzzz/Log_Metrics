"""Notebook-facing controller API: signal check (CPU), prepare, benchmark (2 GPUs), report and bundle."""
import csv
from pathlib import Path
import time
import numpy as np
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json
from .config import (BISECTION_ITERS, K_MAX, K_MIN, LAYER, METHODS, RANK, SCHEMA, TARGET_MEAN_K, TEST_COUNT, VISUAL_TOKENS)
from .state import execution_identity, read_adaptive_run, write_adaptive_run

BENCH_MODULE = 'internvl_adaptive_budget.bench_worker'
CALIBRATION_TOLERANCE = 1.0
SELECTION_ID = 'continuous_k_layer17_stable_global_prefix_v1'


def _root(path):
    path = Path(path)
    return (path.parent if path.name == 'run.json' else path).resolve()


def validate_budget_options(target_mean_k, k_min, k_max):
    if isinstance(k_min, bool) or not isinstance(k_min, int) or k_min < 1:
        raise ValueError('K_MIN must be an integer >= 1')
    if isinstance(k_max, bool) or not isinstance(k_max, int) or k_max > VISUAL_TOKENS or k_max < k_min:
        raise ValueError(f'K_MAX must be an integer in [K_MIN, {VISUAL_TOKENS}]')
    if not isinstance(target_mean_k, (int, float)) or isinstance(target_mean_k, bool) or not k_min <= target_mean_k <= k_max:
        raise ValueError('TARGET_MEAN_K must lie within [K_MIN, K_MAX]')
    return float(target_mean_k)


# --------------------------------------------------------------------------- CPU signal check
def summary_rows(report, *, scope='all_frames', target='mean_d'):
    """Compact (feature, groups, rows, spearman, pearson) rows for display, strongest |Spearman| first."""
    block = report['all_frames'] if scope == 'all_frames' else report['nms_subset']['features']
    rows = []
    for feature, by_target in block.items():
        stats = by_target.get(target)
        if stats:
            rows.append(dict(feature=feature, **{k: stats[k] for k in ('groups', 'rows', 'spearman', 'pearson', 'pearson_group_mean')}))
    return sorted(rows, key=lambda r: 0.0 if r['spearman'] != r['spearman'] else -abs(r['spearman']))


def run_signal_check(output, *, router_nll, projected_cache_input='', nms_frame_count=300, seed=0, target_mean_k=TARGET_MEAN_K,
                     k_min=K_MIN, k_max=K_MAX):
    """Image-only budget features of every router frame vs the measured per-sample degradation, within exact questions.

    Needs the all-splits projected cache (it holds the router frames) and router/router_nll.json; no GPU, no model."""
    from tqdm.auto import tqdm
    from internvl_analysis.runtime import find_cache
    from internvl_benchmark.cache import CacheReader
    from internvl_lora.cache import validate_cache
    from internvl_router.labels import read_table
    from .signal import build_signal_report, write_signal_report
    target_mean_k = validate_budget_options(target_mean_k, k_min, k_max)
    table = read_table(router_nll)
    receipt = validate_cache(find_cache(projected_cache_input))
    missing = {r['frame_key'] for r in table['records']} - set(receipt['index'])
    if missing:
        raise ValueError(f'{len(missing)} router frames are not in the projected cache')
    reader = CacheReader(receipt)
    with tqdm(total=len({r['frame_key'] for r in table['records']}), desc='Frame features', unit='frame') as bar:
        report = build_signal_report(table['records'], receipt['index'], lambda row: np.asarray(reader[row]).astype(np.float32),
                                     nms_frame_count=nms_frame_count, seed=seed, target_mean_k=target_mean_k, k_min=k_min,
                                     k_max=k_max, progress=lambda done, total: bar.update(done - bar.n))
    report['source'] = dict(router_nll_sha256=table['sha256'], cache_fingerprint=receipt['manifest'].get('fingerprint'),
                            feature_note='post-projector frame [1536, 2048] FP32, whole 6-camera frame as one matrix, not centred')
    return dict(report=report, paths=write_signal_report(Path(output) / 'signal', report))


# --------------------------------------------------------------------------- benchmark preparation
def compute_budgets(get_frame, n_frames, frame_weights, *, target_mean_k, k_min, k_max):
    """Label-free per-frame K for each method, calibrated so the sample-weighted Mean K equals the target."""
    from .calibrate import calibrate_e_adaprune_tau, calibrate_prunesid_scale
    from .methods import frame_prunesid_sim_mean, frame_svd_energy
    started = time.perf_counter()
    energies = [frame_svd_energy(get_frame(i))[0] for i in range(n_frames)]
    e_cal = calibrate_e_adaprune_tau(energies, frame_weights, target_mean_k=target_mean_k, k_min=k_min, k_max=k_max,
                                     iters=BISECTION_ITERS)
    e_seconds = time.perf_counter() - started
    started = time.perf_counter()
    sims = [frame_prunesid_sim_mean(get_frame(i)) for i in range(n_frames)]
    p_cal = calibrate_prunesid_scale(sims, frame_weights, target_mean_k=target_mean_k, k_min=k_min, k_max=k_max,
                                     iters=BISECTION_ITERS)
    p_seconds = time.perf_counter() - started
    return dict(e_adaprune=dict(cal=e_cal, seconds=e_seconds), prunesid_sim=dict(cal=p_cal, seconds=p_seconds))


def _default_deps():
    from internvl_analysis.inputs import prepare_test_inputs
    from internvl_benchmark.cache import CacheReader
    from internvl_analysis.cache import cache_identity
    from internvl_router_reg.layer import LayerReader, prepare_layer_prompt
    from internvl_router.prepare import _checked_caches, _signatures, align_export_rows
    from internvl_topk_benchmark.runtime import _model_for_export
    return dict(prepare_layer=lambda source, output: prepare_layer_prompt(source, output, mode='auto'), layer_reader=LayerReader,
                check_caches=_checked_caches, model_for_export=_model_for_export, test_inputs=prepare_test_inputs,
                align=align_export_rows, open_cache=CacheReader, cache_identity=cache_identity, signatures=_signatures)


def prepare_benchmark(output, *, prompt_attention_input, projected_cache_input='', merged_model_input='', base_input='',
                      prepared_input='', test_cache_input='', target_mean_k=TARGET_MEAN_K, k_min=K_MIN, k_max=K_MAX,
                      bench_batch=8, accept_cache_difference=False, source_identity=None, expected_count=TEST_COUNT, _deps=None):
    """Validate the artifacts once, compute per-frame budgets (image-only, label-free), write selection + run + inputs."""
    from internvl_router.config import validate_bench_batch
    from internvl_router_reg.layer import QUERY
    deps = dict(_default_deps() if _deps is None else _deps)
    target_mean_k = validate_budget_options(target_mean_k, k_min, k_max)
    bench_batch = validate_bench_batch(bench_batch)
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    options = dict(target_mean_k=target_mean_k, k_min=k_min, k_max=k_max, bench_batch=bench_batch, test_count=expected_count)
    requests = dict(prompt_attention_input=str(prompt_attention_input), projected_cache_input=str(projected_cache_input),
                    merged_model_input=str(merged_model_input), base_input=str(base_input), prepared_input=str(prepared_input),
                    test_cache_input=str(test_cache_input), accept_cache_difference=bool(accept_cache_difference))
    if (root / 'run.json').exists() and (root / 'execution.json').exists():
        old, execution = read_adaptive_run(root), read_json(root / 'execution.json')
        if (old['policy'].get('options') == options and execution.get('requests') == requests
                and execution.get('signatures') == deps['signatures'](execution)):
            return root / 'run.json'

    # 1. Layer-17 last-query ranking: the same ranking the router labels were measured with.
    deps['prepare_layer'](prompt_attention_input, root / 'prompt')
    reader = deps['layer_reader'](root / 'prompt')
    measurement = reader.metadata['measurement']
    # 2. Cache identity (receipt-backed), model, tokenized official test rows.
    cache, cache_note = deps['check_caches'](root, projected_cache_input, test_cache_input, measurement, accept_cache_difference)
    artifact, artifacts = deps['model_for_export'](reader, root, merged_model_input, base_input, prepared_input)
    test_rows = deps['test_inputs'](artifacts, cache)
    deps['align'](test_rows, reader.samples, same_cache=cache_note['mounted'] == cache_note['export'])
    if len(test_rows) != expected_count:
        raise ValueError('Benchmark requires every official test row')

    # 3. Per-frame budgets from the projected frames (image only), expanded to one K per row.
    keys = list(dict.fromkeys(r['feature_key'] for r in test_rows))
    first = {}
    for r in test_rows:
        first.setdefault(r['feature_key'], r['feature_index'])
    position = {k: i for i, k in enumerate(keys)}
    row_frame = np.array([position[r['feature_key']] for r in test_rows], dtype=np.int64)
    weights = np.bincount(row_frame, minlength=len(keys)).astype(np.float64)
    cache_reader = deps['open_cache'](cache)
    budgets = compute_budgets(lambda i: np.asarray(cache_reader[first[keys[i]]]).astype(np.float32), len(keys), weights,
                              target_mean_k=target_mean_k, k_min=k_min, k_max=k_max)
    ks, calibration = {}, {}
    for name in METHODS:
        cal = budgets[name]['cal']
        realised = float(np.dot(cal['ks_per_frame'], weights) / weights.sum())
        if not cal['bracketed'] or abs(realised - target_mean_k) > CALIBRATION_TOLERANCE:
            raise ValueError(f'{name}: TARGET_MEAN_K {target_mean_k} is not reachable (realised {realised:.2f}); no label-free calibration')
        ks[name] = cal['ks_per_frame'][row_frame].astype(np.int16)
        calibration[name] = {k: v for k, v in cal.items() if k != 'ks_per_frame'}

    # 4. Selection (stable layer-17 order + one continuous K per row), inputs, run identity.
    from .selection import build_continuous_selection
    run_policy = dict(options=options, bench_batch=bench_batch, test_count=expected_count, methods=list(METHODS), k_range=[k_min, k_max], calibration=calibration,
                      calibration_rule='label-free bisection on the sample-weighted Mean K of the official-test frames',
                      feature='post-projector frame [1536, 2048] FP32 (whole 6-camera frame as one matrix, not centred)',
                      ranking=dict(layer=LAYER, query=QUERY, method=SELECTION_ID), positions='original RoPE positions',
                      e_adaprune='k = min{k: cumulative sigma^2 energy >= tau}, clamped to [K_MIN, K_MAX], tau calibrated',
                      prunesid_sim='k = clip(round(alpha * (1 - sim_mean)), K_MIN, K_MAX), alpha calibrated; PruneSID Sec. 3.4 Eq. 7 '
                                   '(N proportional to 1 - sim_mean), constant and clamp are ours')
    atomic_jsonl(root / 'inputs.jsonl', test_rows)
    execution_ids = {'benchmark': execution_identity('benchmark')}
    shared = dict(policy=run_policy, prompt=reader.manifest['fingerprint'], source=measurement, execution=execution_ids['benchmark'])
    run = write_adaptive_run(root, dict(
        schema=SCHEMA, policy=run_policy,
        source=dict(measurement=measurement, prompt=reader.manifest['fingerprint'], cache=deps['cache_identity'](cache)),
        execution=execution_ids, identities=dict(benchmark={n: identity(dict(shared, config=n)) for n in METHODS}),
        files={'inputs.jsonl': digest(root / 'inputs.jsonl')}))
    started = time.perf_counter()
    build_continuous_selection(root, reader, ks, fingerprint=run['fingerprint'], expected_count=expected_count)
    atomic_json(root / 'selection' / 'selection_timing.json',
                dict(selection_seconds={n: budgets[n]['seconds'] for n in METHODS}, methods=list(METHODS),
                     frames=len(keys), ranking_seconds=time.perf_counter() - started,
                     note='per-frame score + calibration (CPU); ranking_seconds = stable layer-17 order written once'))
    execution = dict(model_dir=artifact['path'], cache_receipt=cache, requests=requests, test_file=artifacts['prepared_file'])
    execution['signatures'] = deps['signatures'](execution)
    atomic_json(root / 'execution.json', execution)
    atomic_json(root / 'provenance.json', dict(source=source_identity or {}, prompt_manifest=reader.manifest, created=time.time()))
    return root / 'run.json'


# --------------------------------------------------------------------------- benchmark control
def _pending(root, run):
    from internvl_router.state import config_complete
    from .bench_worker import configuration_plan
    pending = []
    for name in METHODS:
        _, _, _, plan = configuration_plan(root, run, name)
        if not config_complete(root, run, name, plan):
            pending.append(RANK[name])
    return pending


def launch_benchmark(path):
    from internvl_router import stage
    from .selection import verify_continuous_selection
    root = _root(path)
    run = read_adaptive_run(root, check_execution=True, stage='benchmark')
    verify_continuous_selection(root)
    pending = _pending(root, run)
    if not pending:
        return dict(id=None, participants=[])
    return stage.launch(root, 'benchmark', run, module=BENCH_MODULE, participants=pending)


def wait_benchmark(path):
    from internvl_router import stage
    root = _root(path)
    run = read_adaptive_run(root)
    active = root / 'stages' / 'benchmark' / 'active.json'
    if not active.exists():
        return
    schedule = read_json(active)
    stage.wait(root, 'benchmark', run, totals={r: run['policy']['test_count'] for r in schedule['participants']},
               labels={r: METHODS[r] for r in schedule['participants']}, complete=lambda: not _pending(root, run))


# --------------------------------------------------------------------------- scoring, FLOPs, bundle
def prefill_flops_summary(prompt_length, ks):
    """Mean LLM prefill FLOPs of the pruned prompts vs the unpruned base (2 FLOPs per multiply-add; ViT/connector excluded)."""
    from internvl_router.flops import llm_prefill_flops, physical_tokens
    prompt_length = np.asarray(prompt_length)
    llm = llm_prefill_flops(physical_tokens(prompt_length, np.asarray(ks)))
    base = llm_prefill_flops(physical_tokens(prompt_length, np.full(prompt_length.shape, VISUAL_TOKENS)))
    return dict(llm=float(llm.mean()), base_llm=float(base.mean()), ratio_to_base=float(llm.mean() / base.mean()))


def _csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score_and_bundle(path, *, scorer=None):
    """Score every method, write metrics/FLOPs/timing/padding reports under report/, and make the results ZIP."""
    from internvl_router import stage
    from internvl_router.bundle import make_bundle
    from internvl_router.state import BenchmarkStore
    from internvl_sum24.reporting import inference_statistics
    from .bench_worker import configuration_plan
    from .selection import compute_online_padding_overhead, k_statistics
    root = _root(path)
    run = read_adaptive_run(root)
    stage.ensure_idle(root)
    if scorer is None:
        from internvl_benchmark.scoring import _identity, score_rows
        scorer, scorer_identity = score_rows, _identity()
    else:
        scorer_identity = dict(fixture_scorer=True)
    selection_timing = read_json(root / 'selection' / 'selection_timing.json')
    results, flops_report, timing_report = [], {}, {}
    for name in METHODS:
        rows, order, ks, plan = configuration_plan(root, run, name)
        store = BenchmarkStore(root, run, name, plan)
        records = store.finalized_rows()
        folder = store.folder
        policy = dict(predictions_sha256=digest(folder / 'predictions.jsonl'), scorer=scorer_identity)
        metrics_file = folder / 'metrics.json'
        if metrics_file.exists() and read_json(metrics_file).get('policy') == policy:
            value = read_json(metrics_file)
        else:
            started = time.monotonic()
            value = dict(policy=policy, overall=scorer(records, expected_count=len(records)), seconds=time.monotonic() - started)
            atomic_json(metrics_file, value)
        prompt = np.array([len(r['input_ids']) for r in rows])
        flops = prefill_flops_summary(prompt, ks)
        timing = read_json(folder / 'timing.json') if (folder / 'timing.json').exists() else None
        if timing and timing.get('fingerprint') != store.fingerprint:
            raise ValueError('Benchmark timing identity mismatch')
        stats = inference_statistics(records, [store.load(b) for b in range(len(plan))], timing)
        padding = compute_online_padding_overhead(ks, batch_size=8, seed=0)
        detail = dict(configuration=name, **k_statistics(ks), online_batch8_padded_mean_k=padding['online_batch8_padded_mean_k'],
                      online_padding_overhead_ratio=padding['overhead_ratio'],
                      selection_seconds=selection_timing['selection_seconds'][name],
                      generation_seconds=(timing or {}).get('generation_seconds'), prefill_tflops=flops['llm'] / 1e12,
                      prefill_tflops_ratio_to_base=flops['ratio_to_base'], flops=flops,
                      flops_note='prefill only; pruned LLM; ViT/connector excluded; 2 FLOPs per multiply-add', **stats,
                      **value['overall']['metrics'])
        results.append(detail)
        flops_report[name] = dict(flops, padding=padding)
        timing_report[name] = dict(selection_seconds=detail['selection_seconds'], generation_seconds=detail['generation_seconds'],
                                   inference_wall_seconds=stats['inference_wall_seconds'], peak_vram_bytes=stats['peak_vram_bytes'],
                                   questions_per_second=stats['questions_per_second'])
    report = root / 'report'
    report.mkdir(exist_ok=True)
    atomic_json(report / 'benchmark_scores.json', dict(identities=run['identities']['benchmark'], policy=run['policy'], results=results))
    atomic_json(report / 'flops_summary.json', flops_report)
    atomic_json(report / 'timing_summary.json', timing_report)
    keep = ('configuration', 'mean_k', 'min_k', 'max_k', 'std_k', 'unique_k_count', 'online_batch8_padded_mean_k', 'prefill_tflops',
            'prefill_tflops_ratio_to_base', 'selection_seconds', 'generation_seconds', 'peak_vram_bytes', 'BLEU-1', 'BLEU-2', 'BLEU-3',
            'BLEU-4', 'METEOR', 'ROUGE-L', 'CIDEr', 'questions_per_second', 'mean_generated_length')
    _csv(report / 'benchmark_summary.csv', [{k: r.get(k) for k in keep} for r in results])
    make_bundle(root)
    return results
