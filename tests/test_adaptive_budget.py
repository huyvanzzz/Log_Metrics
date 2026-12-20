from __future__ import annotations

import numpy as np
import pytest

from internvl_adaptive_budget.config import K_MAX, K_MIN, TARGET_MEAN_K
from internvl_adaptive_budget.methods import (
    e_adaprune_k,
    frame_prunesid_sim_mean,
    frame_svd_energy,
    prunesid_sim_k,
)


def test_frame_svd_energy_matches_exact_svd():
    rng = np.random.default_rng(42)
    z = rng.standard_normal((64, 96)).astype(np.float32)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    s[5:] *= 0.05
    z_lr = (u * s) @ vt

    cum_energy, entropy = frame_svd_energy(z_lr)
    assert cum_energy.shape == (64,)
    assert cum_energy.dtype == np.float64
    assert np.isclose(cum_energy[-1], 1.0, atol=1e-6)
    assert np.all(np.diff(cum_energy) >= -1e-12)
    assert entropy >= 0.0
    # Same spectrum as a direct SVD
    s2 = np.linalg.svd(z_lr.astype(np.float64), compute_uv=False) ** 2
    assert np.allclose(cum_energy, np.cumsum(s2) / s2.sum(), atol=1e-4)

    k = e_adaprune_k(cum_energy, tau=0.95, k_min=1, k_max=64)
    assert 1 <= k <= 5
    assert e_adaprune_k(cum_energy, tau=0.5, k_min=K_MIN, k_max=K_MAX) == K_MIN


def test_frame_prunesid_sim_mean_and_k():
    same = np.ones((32, 16), dtype=np.float32)
    sim_same = frame_prunesid_sim_mean(same)
    assert np.isclose(sim_same, 1.0, atol=1e-5)
    assert prunesid_sim_k(sim_same, scale=100.0, k_min=K_MIN, k_max=K_MAX) == K_MIN

    eye = np.eye(16, dtype=np.float32)
    sim_orth = frame_prunesid_sim_mean(eye)
    assert np.isclose(sim_orth, 0.0, atol=1e-6)
    assert prunesid_sim_k(sim_orth, scale=64.0, k_min=K_MIN, k_max=K_MAX) == 64


from internvl_adaptive_budget.calibrate import calibrate_e_adaprune_tau, calibrate_prunesid_scale


def _synthetic_frames():
    rng = np.random.default_rng(7)
    energies, sim_means = [], []
    for i in range(10):
        z = rng.standard_normal((128, 64)).astype(np.float32)
        u, s, vt = np.linalg.svd(z, full_matrices=False)
        s *= np.exp(-np.arange(len(s)) / (3.0 + i * 2.5))
        cum, _ = frame_svd_energy((u * s) @ vt)
        energies.append(cum)
        sim_means.append(0.1 + 0.07 * i)
    return energies, sim_means, np.array([10 + i for i in range(10)], dtype=np.float64)


def test_calibration_hits_target_mean_k():
    energies, sim_means, weights = _synthetic_frames()
    res_e = calibrate_e_adaprune_tau(energies, weights, target_mean_k=32.0, k_min=8, k_max=128)
    assert abs(res_e['mean_k'] - 32.0) <= 1.5
    assert res_e['ks_per_frame'].min() >= 8 and res_e['ks_per_frame'].max() <= 128
    res_p = calibrate_prunesid_scale(sim_means, weights, target_mean_k=32.0, k_min=8, k_max=128)
    assert abs(res_p['mean_k'] - 32.0) <= 1.0
    assert res_p['ks_per_frame'].min() >= 8 and res_p['ks_per_frame'].max() <= 128


def test_calibration_is_label_free_and_reports_unreachable_target():
    energies, sim_means, weights = _synthetic_frames()
    res = calibrate_prunesid_scale(sim_means, weights, target_mean_k=1000.0, k_min=8, k_max=128)
    assert res['bracketed'] is False and res['mean_k'] <= 128
    res2 = calibrate_e_adaprune_tau(energies, weights, target_mean_k=32.0, k_min=8, k_max=128)
    assert res2['bracketed'] is True and 0.0 <= res2['tau'] <= 1.0


from internvl_adaptive_budget.signal import (
    _rankdata, evaluate_frame_signals, frame_feature_table, within_question_correlations,
)
from internvl_adaptive_budget.methods import frame_prunesid_nms_count


def test_rankdata_average_ties():
    assert np.allclose(_rankdata(np.array([3.0, 1.0, 1.0, 2.0])), [4.0, 1.5, 1.5, 3.0])


def test_within_question_correlations_detects_positive_signal():
    q_keys = ['q1'] * 4 + ['q2'] * 4
    # q2 carries a large offset (+10) on the feature and +0.5 on the target; centring must remove both.
    feat = np.array([1.0, 2.0, 3.0, 4.0, 11.0, 12.0, 13.0, 14.0])
    target = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    res = within_question_correlations(feat, target, q_keys, min_group=2)
    assert res['groups'] == 2 and res['rows'] == 8
    assert res['pearson'] > 0.99 and res['spearman'] > 0.99


def test_pooled_pearson_is_scale_sensitive_but_group_mean_is_not():
    q_keys = ['q1'] * 4 + ['q2'] * 4
    feat = np.array([1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0])  # q2 has 10x the feature scale
    target = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    res = within_question_correlations(feat, target, q_keys)
    assert res['pearson'] < 0.9 and res['pearson_group_mean'] > 0.99 and res['spearman'] > 0.99


def test_within_question_correlations_removes_question_shortcut():
    # Feature mostly separates questions (q2 is +8) and has no within-question relation to the target.
    q_keys = ['q1'] * 3 + ['q2'] * 3
    feat = np.array([1.0, 2.0, 1.0, 9.0, 10.0, 9.0])
    target = np.array([0.1, 0.0, -0.1, 0.9, 0.8, 0.7])
    res = within_question_correlations(feat, target, q_keys)
    assert abs(res['pearson']) < 1e-9 and abs(res['spearman']) < 1e-9


def test_within_question_correlations_drops_singletons_and_constant_groups():
    q_keys = ['solo', 'a', 'a', 'a']
    res = within_question_correlations(np.array([5.0, 1.0, 2.0, 3.0]), np.array([0.0, 1.0, 2.0, 3.0]), q_keys)
    assert res['groups'] == 1 and res['rows'] == 3
    flat = within_question_correlations(np.ones(4), np.arange(4.0), ['a'] * 4)
    assert np.isnan(flat['pearson']) and np.isnan(flat['spearman'])


def test_evaluate_frame_signals_recovers_injected_dependence():
    rng = np.random.default_rng(3)
    n_frames, per_frame = 40, 6
    frame_signal = rng.standard_normal(n_frames)
    row_frame = np.repeat(np.arange(n_frames), per_frame)
    question = [f'q{i % per_frame}' for i in range(n_frames * per_frame)]
    # Larger frame_signal -> larger NLL penalty at small K -> larger degradation (monotone in K via -log)
    delta = np.tile(np.linspace(0.3, -0.2, 7), (n_frames * per_frame, 1))
    delta += 0.3 * frame_signal[row_frame][:, None] + 0.01 * rng.standard_normal(delta.shape)
    out = evaluate_frame_signals({'good': frame_signal, 'noise': rng.standard_normal(n_frames)},
                                 row_frame, question, delta)
    assert out['good']['mean_d']['spearman'] > 0.9
    assert abs(out['noise']['mean_d']['spearman']) < 0.35
    assert set(out['good']) >= {'d_8', 'd_512', 'mean_d', 'k_star_tau95'}


def test_frame_feature_table_and_nms_count_on_synthetic_frames():
    rng = np.random.default_rng(5)
    frames = [rng.standard_normal((48, 20)).astype(np.float32) * (1 + i) for i in range(4)]
    weights = np.array([3.0, 1.0, 2.0, 4.0])
    table = frame_feature_table(lambda i: frames[i], 4, weights, target_mean_k=12.0, k_min=2, k_max=20,
                                nms_frames=[0, 2], nms_groups=4)
    assert set(table['features']) >= {'e_adaprune_k_tau90', 'e_adaprune_k_tau95', 'e_adaprune_k_tau99',
                                      'e_adaprune_k_cal64', 'svd_entropy', 'prunesid_diversity', 'prunesid_nms_count'}
    assert abs(table['calibration']['e_adaprune']['mean_k'] - 12.0) <= 2.0
    nms = table['features']['prunesid_nms_count']
    assert np.isnan(nms[1]) and np.isnan(nms[3]) and nms[0] >= 1 and nms[2] >= 1
    assert 1 <= frame_prunesid_nms_count(frames[0], num_groups=4) <= 48


# ---------------------------------------------------------------- Task 4: continuous-K selection, store, worker
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, read_json
from internvl_router.state import BenchmarkStore, config_complete
from internvl_adaptive_budget import selection as sel

N = 23


class FakeReader:
    def __init__(self, values):
        self.array = values
        self.samples = [dict(sample_id=f'test-{i}', eval_id=i, row_index=i) for i in range(len(values))]
        self.manifest = dict(fingerprint='prompt-fp')


def _scores(seed=0, n=N):
    rng = np.random.default_rng(seed)
    values = rng.random((n, 1536)).astype(np.float32) / 1536 * 24
    values[:, 100:110] = values[:, 100:101]  # exact ties exercise the stable ranking
    return values


@pytest.mark.parametrize('k', [8, 19, 47, 63, 105, 512])
def test_row_selection_any_k_is_sorted_prefix_of_the_stable_ranking(k):
    values = _scores()
    from internvl_router.selection import stable_order
    order = stable_order(values)
    chosen = sel.row_selection_any_k(order[0], k)
    assert chosen.dtype == np.uint16 and len(chosen) == k and (np.diff(chosen.astype(np.int32)) > 0).all()
    assert set(chosen.tolist()) == set(order[0, :k].tolist())
    # Original RoPE positions: values are original token indices, never re-indexed 0..k-1
    assert chosen.max() >= k - 1 and chosen.max() < 1536


def test_row_selection_any_k_rejects_out_of_range():
    order = np.arange(1536, dtype=np.uint16)
    for bad in (0, -1, 1537, 8.5):
        with pytest.raises(ValueError):
            sel.row_selection_any_k(order, bad)


def test_plan_batches_continuous_groups_exact_k_and_covers_every_row_once():
    rng = np.random.default_rng(1)
    ks = rng.choice([9, 17, 63, 64, 200], size=N)
    lengths = rng.integers(1600, 1900, size=N)
    plan = sel.plan_batches_continuous(ks, lengths, 4)
    assert sorted(i for b in plan for i in b) == list(range(N))
    assert all(len({int(ks[i]) for i in b}) == 1 and 1 <= len(b) <= 4 for b in plan)
    assert plan == sel.plan_batches_continuous(ks, lengths, 4)
    firsts = [int(ks[b[0]]) for b in plan]
    assert firsts == sorted(firsts)
    group = [i for b in plan for i in b if ks[i] == firsts[0]]
    assert [lengths[i] for i in group] == sorted(lengths[i] for i in group)
    with pytest.raises(ValueError):
        sel.plan_batches_continuous(np.array([0]), np.array([1700]), 4)
    with pytest.raises(ValueError):
        sel.plan_batches_continuous(np.array([8]), np.array([1700, 1700]), 4)


def test_online_padding_overhead_is_reported_for_continuous_and_discrete_k():
    ks = np.array([8, 16, 64, 100, 512, 33, 70, 12] * 10)
    res = sel.compute_online_padding_overhead(ks, batch_size=8, seed=0)
    assert res['mean_k'] == pytest.approx(ks.mean())
    assert res['online_batch8_padded_mean_k'] >= res['mean_k']
    assert res['overhead_ratio'] == pytest.approx(res['online_batch8_padded_mean_k'] / res['mean_k'])
    assert res['discrete7_online_padded_mean_k'] >= res['discrete7_mean_k']
    assert res == sel.compute_online_padding_overhead(ks, batch_size=8, seed=0)
    uniform = sel.compute_online_padding_overhead(np.full(16, 64), batch_size=8, seed=0)
    assert uniform['overhead_ratio'] == pytest.approx(1.0)


def test_k_statistics_reports_requested_fields():
    stats = sel.k_statistics(np.array([8, 8, 64, 512]))
    assert stats == dict(mean_k=148.0, min_k=8, max_k=512, std_k=pytest.approx(np.std([8, 8, 64, 512])), unique_k_count=3)


def _ks():
    return {'e_adaprune': np.array([8, 19, 47, 63, 105, 512, 64] * 4)[:N], 'prunesid_sim': np.array([64] * N)}


def _build(tmp_path, ks=None):
    root = tmp_path / 'out'
    ks = ks or _ks()
    reader = FakeReader(_scores())
    receipt = sel.build_continuous_selection(root, reader, ks, fingerprint='run-fp', expected_count=N)
    return root, reader, receipt, ks


def test_build_continuous_selection_is_idempotent_checksummed_and_tamper_evident(tmp_path):
    root, reader, receipt, ks = _build(tmp_path)
    assert set(receipt['files']) == {'order.npy', 'k_e_adaprune.npy', 'k_prunesid_sim.npy'}
    assert receipt['stats']['e_adaprune']['unique_k_count'] == 7
    again = sel.build_continuous_selection(root, reader, ks, fingerprint='run-fp', expected_count=N)
    assert again == receipt
    with pytest.raises(ValueError, match='identity'):
        sel.build_continuous_selection(root, reader, ks, fingerprint='other', expected_count=N)
    order, loaded = sel.load_continuous_selection(root, 'e_adaprune')
    assert np.array_equal(loaded, ks['e_adaprune'])
    from internvl_router.selection import stable_order
    assert np.array_equal(order[3], stable_order(reader.array[3:4])[0])
    with pytest.raises(ValueError, match='cover'):
        sel.build_continuous_selection(tmp_path / 'short', reader, {'e_adaprune': np.full(N - 1, 64)}, fingerprint='x', expected_count=N)
    with pytest.raises(ValueError, match='range'):
        sel.build_continuous_selection(tmp_path / 'bad', reader, {'e_adaprune': np.full(N, 0)}, fingerprint='x', expected_count=N)
    np.save(root / 'selection' / 'k_e_adaprune.npy', np.full(N, 8, dtype=np.int16))
    with pytest.raises(ValueError, match='checksum'):
        sel.verify_continuous_selection(root)


def _run(ks, batch=4):
    return dict(policy=dict(test_count=N, bench_batch=batch), fingerprint='run-fp',
                identities=dict(benchmark={name: f'cfg-{name}' for name in ks}))


def _rows():
    return [dict(sample_id=f'test-{i}', eval_id=i, question=f'q{i}', answer=f'a{i}', input_ids=list(range(1600 + i % 7)),
                 image_positions=list(range(1536)), feature_index=i % 5) for i in range(N)]


class FakeCache:
    def __getitem__(self, i):
        return np.zeros((6, 256, 2048), dtype=np.float16)


def _fake_generate(calls):
    def generate(model, tokenizer, rows, projected):
        calls.append([(r['sample_id'], len(r['selection'])) for r in rows])
        for r in rows:
            assert r['selection'] == sorted(r['selection']) and len(set(r['selection'])) == len(r['selection'])
        return [dict(prediction=f"pred-{r['sample_id']}", generated_ids=[1, 2], generated_length=2, stop_reason='eos') for r in rows]
    return generate


def test_execute_continuous_benchmark_exact_k_batches_resume_and_eval_order(tmp_path):
    from internvl_adaptive_budget.bench_worker import execute_continuous_benchmark
    root, reader, _, ks = _build(tmp_path)
    run, rows = _run(ks), _rows()
    atomic_jsonl(root / 'inputs.jsonl', rows)
    order, k_arr = sel.load_continuous_selection(root, 'e_adaprune')
    plan = sel.plan_batches_continuous(k_arr, [len(r['input_ids']) for r in rows], 4)
    calls, state = [], {'n': 0}

    def flaky(model, tokenizer, batch, projected):
        state['n'] += 1
        if state['n'] == 3:
            raise RuntimeError('boom')
        return _fake_generate(calls)(model, tokenizer, batch, projected)

    with pytest.raises(RuntimeError, match='boom'):
        execute_continuous_benchmark(root, run, 'e_adaprune', rows, None, None, FakeCache(), plan, order, k_arr, generate_fn=flaky, attempt='a1')
    store = BenchmarkStore(root, run, 'e_adaprune', plan)  # the legacy store works on the continuous selection receipt unchanged
    assert store.committed_rows() == sum(len(p) for p in plan[:2]) and not (store.folder / 'complete.json').exists()
    calls.clear()
    progress = []
    result = execute_continuous_benchmark(root, run, 'e_adaprune', rows, None, None, FakeCache(), plan, order, k_arr,
                                          generate_fn=_fake_generate(calls), attempt='a2', progress=lambda **kw: progress.append(kw))
    assert len(calls) == len(plan) - 2
    assert [r['eval_id'] for r in result] == list(range(N))
    assert all(r['k'] == int(k_arr[r['eval_id']]) for r in result)
    for batch in calls:
        assert len({length for _, length in batch}) == 1
    assert config_complete(root, run, 'e_adaprune', plan) and store.finalized_rows() == result
    timing = read_json(store.folder / 'timing.json')
    assert timing['resumed'] and timing['generated_rows'] + timing['reused_rows'] == N
    assert timing['fingerprint'] == store.fingerprint and 'peak_vram_bytes' in timing
    assert progress[-1]['stage'] == 'benchmark_done' and progress[-1]['processed'] == N
    calls.clear()
    execute_continuous_benchmark(root, run, 'e_adaprune', rows, None, None, FakeCache(), plan, order, k_arr,
                                 generate_fn=_fake_generate(calls), attempt='a3')
    assert calls == [] and read_json(store.folder / 'timing.json') == timing


def test_execute_continuous_benchmark_rejects_wrong_row_count(tmp_path):
    from internvl_adaptive_budget.bench_worker import execute_continuous_benchmark
    root, reader, _, ks = _build(tmp_path)
    run, rows = _run(ks), _rows()
    atomic_jsonl(root / 'inputs.jsonl', rows)
    order, k_arr = sel.load_continuous_selection(root, 'e_adaprune')
    plan = sel.plan_batches_continuous(k_arr, [len(r['input_ids']) for r in rows], 4)
    with pytest.raises(ValueError, match='every test row'):
        execute_continuous_benchmark(root, run, 'e_adaprune', rows[:-1], None, None, FakeCache(), plan, order, k_arr,
                                     generate_fn=_fake_generate([]))


def test_worker_pipeline_runs_preflight_at_kmax_before_generating(tmp_path):
    from internvl_adaptive_budget.bench_worker import execute_loaded
    root, reader, _, ks = _build(tmp_path)
    run, rows = _run(ks), _rows()
    atomic_jsonl(root / 'inputs.jsonl', rows)
    schedule = dict(id='att', participants=[0], fingerprint='run-fp')
    atomic_json(root / 'stages' / 'benchmark' / 'active.json', schedule)
    atomic_json(root / 'stages' / 'benchmark' / 'status0.json', dict(attempt='att', state='running', heartbeat=1e18))
    events, seen = [], {}

    def preflight(model, tokenizer, rows_, cache, selections, batch_size, **kw):
        seen.update(shape=selections.shape, batch=batch_size, kw=kw, count=len(rows_))
        return dict(ok=True)

    class Model:
        def get_input_embeddings(self):
            class E:
                weight = type('W', (), {'device': type('D', (), {'type': 'cpu'})()})()
            return E()

    def benchmark_fn(root_, run_, name, rows_, model, tokenizer, cache, plan, order, k_arr, **kw):
        assert name == 'e_adaprune' and seen, 'preflight must run before generation'
        atomic_json(root_ / 'benchmark' / name / 'timing.json', dict(attempt='att', seconds=1.))
        atomic_json(root_ / 'benchmark' / name / 'attempts' / 'att.json', dict())
        kw['progress'](stage='benchmark_done', processed=len(rows_))

    execute_loaded(root, run, schedule, 0, 'att', Model(), None, FakeCache(), lambda **kw: events.append(kw), lambda: None,
                   preflight_fn=preflight, benchmark_fn=benchmark_fn)
    assert seen['shape'] == (N, 512) and seen['batch'] == 4 and seen['kw']['name'] == 'top_k' and seen['kw']['stage'] == 'benchmark'
    assert read_json(root / 'stages' / 'benchmark' / 'attempts' / 'att' / 'preflight0.json')['k_max'] == 512
    assert events[-1]['state'] == 'done'


# ---------------------------------------------------------------- run identity and signal report
from internvl_adaptive_budget.state import execution_identity, read_adaptive_run, write_adaptive_run


def _run_payload():
    return dict(schema='internvl-adaptive-budget-v1', policy=dict(test_count=N, bench_batch=4),
                execution={s: execution_identity(s) for s in ('benchmark',)},
                identities=dict(benchmark={'e_adaprune': 'cfg-a', 'prunesid_sim': 'cfg-b'}), files={})


def test_run_identity_roundtrip_detects_tamper_and_input_change(tmp_path):
    root = tmp_path / 'out'
    atomic_jsonl(root / 'inputs.jsonl', _rows())
    payload = _run_payload()
    payload['files'] = {'inputs.jsonl': digest(root / 'inputs.jsonl')}
    run = write_adaptive_run(root, payload)
    assert read_adaptive_run(root, check_execution=True, stage='benchmark') == run and run['fingerprint']
    assert write_adaptive_run(root, payload) == run  # idempotent
    with pytest.raises(ValueError, match='identity changed'):
        write_adaptive_run(root, dict(payload, policy=dict(test_count=N, bench_batch=8)))
    (root / 'inputs.jsonl').write_text('{}\n')
    with pytest.raises(ValueError, match='checksum'):
        read_adaptive_run(root)


def test_run_reader_rejects_foreign_schema_and_code_drift(tmp_path):
    root = tmp_path / 'out'
    payload = _run_payload()
    run = write_adaptive_run(root, payload)
    from internvl_benchmark.store import atomic_json as aj
    aj(root / 'run.json', dict(run, schema='internvl-router-v1'))
    with pytest.raises(ValueError, match='Not an adaptive-budget run'):
        read_adaptive_run(root)
    drifted = dict(payload)
    drifted['execution'] = {'benchmark': dict(execution_identity('benchmark'), versions={'torch': 'other'})}
    aj(root / 'run.json', dict(drifted, fingerprint=__import__('internvl_benchmark.store', fromlist=['identity']).identity(drifted)))
    with pytest.raises(ValueError, match='changed since prepare'):
        read_adaptive_run(root, check_execution=True, stage='benchmark')


def test_execution_identity_covers_this_package_and_the_reused_benchmark_sources():
    ident = execution_identity('benchmark')
    names = set(ident['sources'])
    assert {'internvl_adaptive_budget/selection.py', 'internvl_adaptive_budget/bench_worker.py',
            'internvl_sum24/benchmark.py', 'internvl_router/state.py'} <= names
    with pytest.raises(ValueError):
        execution_identity('train')


# ---------------------------------------------------------------- signal report (CPU notebook core) and runtime glue
from internvl_adaptive_budget.signal import build_signal_report, write_signal_report


def _synthetic_label_table(n_frames=12, per_frame=5, seed=11):
    rng = np.random.default_rng(seed)
    frames = [rng.standard_normal((40, 24)).astype(np.float32) * (0.5 + 0.2 * i) for i in range(n_frames)]
    records = []
    for f in range(n_frames):
        for j in range(per_frame):
            delta = np.linspace(0.4, -0.2, 7) + 0.05 * f + 0.01 * rng.standard_normal(7)
            records.append(dict(question=f'question {j % 3}', frame_key=f'frame{f}', nll=delta, ref=0.0))
    return frames, records


def test_build_signal_report_is_complete_and_contains_a_random_control():
    frames, records = _synthetic_label_table()
    index = {f'frame{i}': i for i in range(len(frames))}
    report = build_signal_report(records, index, lambda i: frames[i], nms_frame_count=4, seed=0, nms_groups=4,
                                 target_mean_k=12.0, k_min=2, k_max=20)
    assert report['schema'] == 'internvl-adaptive-budget-signal-v1'
    assert report['rows'] == 60 and report['frames'] == 12 and report['question_groups'] == 3
    feats = set(report['all_frames'])
    assert {'e_adaprune_k_tau90', 'e_adaprune_k_tau95', 'e_adaprune_k_tau99', 'e_adaprune_k_cal64', 'svd_entropy',
            'prunesid_diversity', 'prunesid_nms_count', 'random_control'} <= feats
    assert set(report['all_frames']['svd_entropy']) >= {'d_8', 'd_512', 'mean_d', 'k_star_tau95'}
    # nms is only computed on the sampled frames; the comparison scope scores every feature on those same rows
    assert report['nms_subset']['frames'] == 4 and set(report['nms_subset']['features']) == feats
    assert report['all_frames']['prunesid_nms_count']['mean_d']['rows'] <= 4 * 5
    assert len(report['calibration']['e_adaprune']) and 'scale' in report['calibration']['prunesid_sim']
    flat = report['table']
    assert {'feature', 'target', 'scope', 'groups', 'rows', 'pearson', 'spearman'} <= set(flat[0])


def test_build_signal_report_finds_the_injected_frame_signal_and_not_in_the_control():
    # delta grows with the frame's spectral concentration, so the true dependence is on the image only
    rng = np.random.default_rng(2)
    frames, records = [], []
    for f in range(30):
        rank = 2 + (f % 10)
        z = (rng.standard_normal((40, rank)) @ rng.standard_normal((rank, 24))).astype(np.float32)
        frames.append(z)
        for j in range(4):
            records.append(dict(question=f'q{j}', frame_key=f'frame{f}', nll=np.full(7, 0.3 * (10 - rank) / 8) + 0.01 * rng.standard_normal(7), ref=0.0))
    index = {f'frame{i}': i for i in range(len(frames))}
    report = build_signal_report(records, index, lambda i: frames[i], nms_frame_count=0, seed=0,
                                 target_mean_k=8.0, k_min=2, k_max=20)
    strong = report['all_frames']['e_adaprune_k_tau99']['mean_d']['spearman']
    assert strong < -0.8                                         # higher rank -> smaller degradation
    assert abs(report['all_frames']['random_control']['mean_d']['spearman']) < 0.3


def test_write_signal_report_writes_json_and_csv(tmp_path):
    frames, records = _synthetic_label_table(6, 4)
    index = {f'frame{i}': i for i in range(len(frames))}
    report = build_signal_report(records, index, lambda i: frames[i], nms_frame_count=0, seed=0, target_mean_k=12.0, k_min=2, k_max=20)
    paths = write_signal_report(tmp_path / 'sig', report)
    assert read_json(paths['json'])['rows'] == 24
    header = paths['csv'].read_text().splitlines()[0]
    assert header.startswith('scope,feature,target')


# ---------------------------------------------------------------- runtime glue (prepare, report) with injected fakes
from internvl_adaptive_budget import runtime as rt
from internvl_adaptive_budget.config import METHODS


def _fake_deps(n=N, frames=4):
    rng = np.random.default_rng(9)
    arrays = [(rng.standard_normal((6, 4, 24)) * (1 + 3 * f)).astype(np.float32) for f in range(frames)]
    rows = [dict(sample_id=f'test-{i}', eval_id=i, question=f'q{i}', answer=f'a{i}', input_ids=list(range(1600 + i % 7)),
                 image_positions=list(range(1536)), feature_index=i % frames, feature_key=f'fk{i % frames}') for i in range(n)]

    class Reader(FakeReader):
        metadata = dict(measurement=dict(model=dict(base='base-id', adapter='adapter-id'), cache='cache-id'))

    class Cache:
        def __getitem__(self, i):
            return arrays[i]

    def layer(source, output, **kw):
        return Path(output)

    from pathlib import Path
    return dict(
        prepare_layer=layer,
        layer_reader=lambda path: Reader(_scores(n=n)),
        check_caches=lambda root, proj, test, measurement, accept: (dict(path='cache', index={}), dict(mounted='c', export='c', byte_compared=True)),
        model_for_export=lambda reader, root, merged, base, prepared: (dict(path='model-dir'), dict(prepared_file='prepared.jsonl')),
        test_inputs=lambda artifacts, cache: [dict(r) for r in rows],
        align=lambda test_rows, samples, same_cache: None,
        open_cache=lambda receipt: Cache(),
        cache_identity=lambda receipt: 'cache-fp',
        signatures=lambda execution: {},
    )


def _prepare(tmp_path, **kw):
    options = dict(prompt_attention_input='x', projected_cache_input='y', target_mean_k=16.0, k_min=8, k_max=64, bench_batch=4,
                   expected_count=N, _deps=_fake_deps())
    options.update(kw)
    return rt.prepare_benchmark(tmp_path / 'out', **options)


def test_prepare_benchmark_writes_run_inputs_selection_and_calibrated_budgets(tmp_path):
    path = _prepare(tmp_path)
    root = tmp_path / 'out'
    run = read_adaptive_run(root)
    assert path == root / 'run.json' and set(run['identities']['benchmark']) == set(METHODS)
    assert run['policy']['options']['target_mean_k'] == 16.0 and run['policy']['ranking']['layer'] == 17
    assert len(read_jsonl_rows(root / 'inputs.jsonl')) == N
    for name in METHODS:
        order, ks = sel.load_continuous_selection(root, name)
        assert ks.min() >= 8 and ks.max() <= 64 and len(ks) == N
        assert abs(ks.mean() - 16.0) <= 2.0                              # sample-weighted Mean K hits the target without labels
        # one K per frame: every question on the same frame shares the budget (image-only)
        rows = read_jsonl_rows(root / 'inputs.jsonl')
        by_frame = {}
        for r, k in zip(rows, ks):
            by_frame.setdefault(r['feature_key'], set()).add(int(k))
        assert all(len(v) == 1 for v in by_frame.values())
    timing = read_json(root / 'selection' / 'selection_timing.json')
    assert set(timing['selection_seconds']) == set(METHODS) and all(v >= 0 for v in timing['selection_seconds'].values())
    assert run['policy']['calibration']['e_adaprune']['tau'] >= 0
    again = _prepare(tmp_path)                                           # idempotent
    assert again == path


def test_prepare_benchmark_refuses_a_changed_run_in_the_same_output(tmp_path):
    _prepare(tmp_path)
    with pytest.raises(ValueError, match='identity changed'):
        _prepare(tmp_path, target_mean_k=12.0)


def test_prepare_benchmark_validates_budget_bounds(tmp_path):
    with pytest.raises(ValueError, match='K_MIN'):
        _prepare(tmp_path, k_min=0)
    with pytest.raises(ValueError, match='TARGET_MEAN_K'):
        _prepare(tmp_path, target_mean_k=4.0)
    with pytest.raises(ValueError, match='K_MAX'):
        _prepare(tmp_path, k_max=2000)


def read_jsonl_rows(path):
    from internvl_benchmark.store import read_jsonl
    return read_jsonl(path)


def _complete_all_configs(tmp_path):
    from internvl_adaptive_budget.bench_worker import configuration_plan, execute_continuous_benchmark
    _prepare(tmp_path)
    root = tmp_path / 'out'
    run = read_adaptive_run(root)
    for name in METHODS:
        rows, order, ks, plan = configuration_plan(root, run, name)
        execute_continuous_benchmark(root, run, name, rows, None, None, FakeCache(), plan, order, ks,
                                     generate_fn=_fake_generate([]), attempt='a1')
    return root


def test_score_and_bundle_reports_metrics_flops_timing_and_bundle(tmp_path):
    root = _complete_all_configs(tmp_path)

    def scorer(records, expected_count):
        assert expected_count == len(records) == N
        return dict(metrics={m: 0.5 for m in ('BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4', 'METEOR', 'ROUGE-L', 'CIDEr')}, diagnostics={})

    result = rt.score_and_bundle(root, scorer=scorer)
    assert [r['configuration'] for r in result] == list(METHODS)
    for r in result:
        assert r['CIDEr'] == 0.5 and 0 < r['prefill_tflops_ratio_to_base'] < 1
        assert {'mean_k', 'min_k', 'max_k', 'std_k', 'unique_k_count', 'online_batch8_padded_mean_k', 'selection_seconds',
                'generation_seconds', 'peak_vram_bytes'} <= set(r)
        assert r['online_batch8_padded_mean_k'] >= r['mean_k']
    for name in ('benchmark_scores.json', 'benchmark_summary.csv', 'flops_summary.json', 'timing_summary.json'):
        assert (root / 'report' / name).exists()
    import zipfile
    names = set(zipfile.ZipFile(root / 'internvl_router_results.zip').namelist())
    assert 'report/benchmark_scores.json' in names and 'selection/order.npy' not in names


def test_flops_ratio_matches_llm_prefill_flops_for_known_k():
    from internvl_router.flops import llm_prefill_flops, physical_tokens
    prompt = np.array([1700, 1710])
    ratio = rt.prefill_flops_summary(prompt, np.array([64, 64]))['ratio_to_base']
    expected = llm_prefill_flops(physical_tokens(prompt, 64)).mean() / llm_prefill_flops(physical_tokens(prompt, 1536)).mean()
    assert ratio == pytest.approx(float(expected))


def test_summary_rows_sorted_by_absolute_spearman_and_nan_last():
    report = dict(all_frames={'a': {'mean_d': dict(groups=1, rows=2, spearman=0.1, pearson=0.1, pearson_group_mean=0.1)},
                              'b': {'mean_d': dict(groups=1, rows=2, spearman=-0.5, pearson=-0.5, pearson_group_mean=-0.5)},
                              'c': {'mean_d': dict(groups=0, rows=0, spearman=float('nan'), pearson=float('nan'), pearson_group_mean=float('nan'))}},
                  nms_subset=dict(features={}))
    assert [r['feature'] for r in rt.summary_rows(report)] == ['b', 'a', 'c']
    assert rt.summary_rows(report, scope='nms_subset') == []


def test_continuous_selection_equals_the_router_reg_layer17_reference_for_any_k():
    from internvl_router.selection import stable_order
    from internvl_router_reg.layer import topk_indices
    values = _scores(n=6)
    values = (values / values.sum(axis=1, keepdims=True) * 0.9).astype(np.float32)   # layer-17 probabilities
    order = stable_order(values)
    for k in (8, 19, 47, 64, 105, 512):
        got = np.stack([sel.row_selection_any_k(order[i], k) for i in range(len(values))])
        assert np.array_equal(got, topk_indices(values, k))


# ---------------------------------------------------------------- notebooks
import ast
import json
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SIGNAL_NB = REPO / 'notebooks' / 'kaggle_internvl_adaptive_budget_signal.ipynb'
BENCH_NB = REPO / 'notebooks' / 'kaggle_internvl_adaptive_budget_benchmark.ipynb'


def _code_cells(path):
    nb = json.loads(path.read_text(encoding='utf-8'))
    return nb, [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']


@pytest.mark.parametrize('path,cells', [(SIGNAL_NB, 4), (BENCH_NB, 6)])
def test_notebooks_are_valid_output_free_and_python_parses(path, cells):
    nb, code = _code_cells(path)
    assert nb['nbformat'] == 4 and nb['cells'][0]['cell_type'] == 'markdown' and len(code) == cells
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            assert cell['execution_count'] is None and cell['outputs'] == []
    for text in code:
        ast.parse(text)
    joined = '\n'.join(code)
    assert "SOURCE_BRANCH = 'internvl2-5-2b-benchmark'" in joined and 'internvl_adaptive_budget' in joined
    assert 'internvl_adaptive_budget_outputs' in joined and 'internvl_router_reg_outputs' not in joined


def test_signal_notebook_is_cpu_only_and_uses_locked_parameters():
    _, code = _code_cells(SIGNAL_NB)
    joined = '\n'.join(code)
    assert 'run_signal_check' in joined and 'TARGET_MEAN_K, K_MIN, K_MAX = 64.0, 8, 512' in joined
    assert 'torch' not in joined and 'cuda' not in joined.lower() and 'CUDA_PACKAGES' not in joined
    assert 'requirements_signal.txt' in joined and 'router_nll.json' in joined and 'NMS_FRAME_COUNT = 300' in joined


def test_benchmark_notebook_is_two_gpu_continuous_k_with_locked_parameters():
    _, code = _code_cells(BENCH_NB)
    joined = '\n'.join(code)
    for token in ('TARGET_MEAN_K = 64.0', 'K_MIN, K_MAX = 8, 512', 'BENCH_BATCH = 8', 'prepare_benchmark(', 'launch_benchmark', 'wait_benchmark',
                  'score_and_bundle', 'PROMPT_ATTENTION_INPUT', 'PROJECTED_CACHE_INPUT', 'torch.cuda.device_count() < 2',
                  "'internvl_router_reg', 'internvl_adaptive_budget')", 'internvl_adaptive_budget/requirements.txt', 'openjdk',
                  'CUDA_PACKAGES', 'accept_cache_difference=ACCEPT_CACHE_DIFFERENCE'):
        assert token in joined, token
    assert 'GPU0 e_adaprune, GPU1 prunesid_sim' in joined
    assert 'internvl_router_reg/requirements.txt' not in joined


def _synthetic_all_splits_cache(folder, keys):
    from internvl_benchmark.cache import CAMERAS, PREPROCESS, _hash
    from internvl_lora.cache import SCHEMA, _digest, _fingerprint
    folder.mkdir(parents=True)
    arr = (np.random.default_rng(0).standard_normal((len(keys), 6, 4, 24)) * 2).astype(np.float16)
    np.save(folder / 'projected.npy', arr)
    (folder / 'index.json').write_text(json.dumps({k: i for i, k in enumerate(keys)}))
    manifest = dict(schema=SCHEMA, model_identity=dict(model_id='synthetic'), shape=list(arr.shape), sources={}, complete=True,
                    camera_order=list(CAMERAS), preprocessing=PREPROCESS, frame_sha256=[_digest(arr[i]) for i in range(len(keys))],
                    payload_sha256=_hash(folder / 'projected.npy'), index_sha256=_hash(folder / 'index.json'), profiles=[])
    manifest['fingerprint'] = _fingerprint(manifest)
    (folder / 'manifest.json').write_text(json.dumps(manifest))


def test_signal_notebook_cells_run_on_the_real_label_table_and_a_synthetic_cache(tmp_path, monkeypatch):
    """Cells 2-4 executed verbatim (cell 1 needs Kaggle's git/pip). Frames are noise, so no signal is asserted, only the plumbing."""
    from internvl_router.labels import read_table
    keys = list(dict.fromkeys(r['frame_key'] for r in read_table(REPO / 'router' / 'router_nll.json')['records']))
    _synthetic_all_splits_cache(tmp_path / 'cache', keys)
    shown = []
    pandas = types.ModuleType('pandas')
    pandas.DataFrame = lambda rows: ('frame', rows)
    display_mod = types.ModuleType('IPython.display')
    display_mod.display = lambda *a: shown.append(a)
    display_mod.FileLink = lambda path: ('link', path)
    ipython = types.ModuleType('IPython')
    ipython.display = display_mod
    monkeypatch.setitem(sys.modules, 'pandas', pandas)
    monkeypatch.setitem(sys.modules, 'IPython', ipython)
    monkeypatch.setitem(sys.modules, 'IPython.display', display_mod)
    _, code = _code_cells(SIGNAL_NB)
    scope = dict(SOURCE=REPO, OUTPUT_ROOT=tmp_path / 'out')
    exec(code[1], scope)
    scope['PROJECTED_CACHE_INPUT'] = str(tmp_path / 'cache')
    scope['NMS_FRAME_COUNT'] = 30
    exec(code[2], scope)
    exec(code[3], scope)
    report = scope['REPORT']
    assert report['rows'] == 34138 and report['frames'] == len(keys) and report['question_groups'] == 300
    assert (tmp_path / 'out' / 'signal' / 'signal_report.json').exists() and (tmp_path / 'out' / 'signal' / 'signal_report.csv').exists()
    assert len(shown) >= 5
