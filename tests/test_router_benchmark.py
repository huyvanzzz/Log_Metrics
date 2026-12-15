import json
import zipfile
import numpy as np
import pytest
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from internvl_router import bundle, selection
from internvl_router.benchmark import execute_benchmark
from internvl_router.bench_worker import BenchmarkProgress, execute_loaded
from internvl_router.config import K_VALUES
from internvl_router.state import BenchmarkStore, config_complete
from internvl_sum24.data import topk_indices

N = 23


class FakeReader:
    """Stands in for SumReader: scores, sample ids and a manifest."""

    def __init__(self, values):
        self.array = values
        self.samples = [dict(sample_id=f'test-{i}', eval_id=i, row_index=i) for i in range(len(values))]
        self.manifest = dict(fingerprint='prompt-fp')


def scores(seed=0, n=N):
    rng = np.random.default_rng(seed)
    values = rng.random((n, 1536)).astype(np.float32) / 1536 * 24
    values[:, 100:110] = values[:, 100:101]               # exact ties exercise the stable order
    return values


def test_stable_order_prefix_equals_topk_indices_for_every_budget():
    values = scores()
    order = selection.stable_order(values)
    assert order.dtype == np.uint16 and order.shape == (N, 1536)
    for k in K_VALUES:
        expected = topk_indices(values, k)
        assert np.array_equal(selection.selection_matrix(order, k), expected)
        assert np.array_equal(np.stack([selection.row_selection(order[i], k) for i in range(N)]), expected)
    selection.validate_selection_rows(selection.selection_matrix(order, 64))
    with pytest.raises(ValueError):
        selection.row_selection(order[0], 100)
    with pytest.raises(ValueError):
        selection.validate_selection_rows(np.array([[3, 3]]))


def test_plan_batches_are_single_k_complete_and_deterministic():
    rng = np.random.default_rng(1)
    ks = rng.choice(K_VALUES, size=N)
    lengths = rng.integers(1600, 1900, size=N)
    plan = selection.plan_batches(ks, lengths, 4)
    assert sorted(i for b in plan for i in b) == list(range(N))
    assert all(len({int(ks[i]) for i in b}) == 1 and len(b) <= 4 for b in plan)
    assert plan == selection.plan_batches(ks, lengths, 4)
    flat_k = [int(ks[b[0]]) for b in plan]
    assert flat_k == sorted(flat_k)                                    # ascending K groups
    group = [i for b in plan for i in b if ks[i] == flat_k[0]]
    assert [lengths[i] for i in group] == sorted(lengths[i] for i in group)
    with pytest.raises(ValueError):
        selection.plan_batches(np.array([7]), np.array([1700]), 4)


def build_root(tmp_path, ks_by_loss):
    root = tmp_path / 'out'
    reader = FakeReader(scores())
    classes = {name: np.searchsorted(K_VALUES, ks) for name, ks in ks_by_loss.items()}
    receipt = selection.build_selection(root, reader, classes, loss_names=tuple(ks_by_loss), fingerprint='run-fp', expected_count=N)
    return root, reader, receipt


def test_build_selection_is_idempotent_checksummed_and_tamper_evident(tmp_path):
    ks = {'corn': np.array([8, 16, 512] * 8)[:N], 'bce': np.array([64] * N)}
    root, reader, receipt = build_root(tmp_path, ks)
    assert receipt['histogram']['bce'][3] == N and set(receipt['files']) == {'order.npy', 'k_corn.npy', 'k_bce.npy'}
    again = selection.build_selection(root, reader, {n: np.searchsorted(K_VALUES, k) for n, k in ks.items()}, loss_names=('corn', 'bce'),
                                      fingerprint='run-fp', expected_count=N)
    assert again == receipt
    with pytest.raises(ValueError, match='identity'):
        selection.build_selection(root, reader, {n: np.searchsorted(K_VALUES, k) for n, k in ks.items()}, loss_names=('corn', 'bce'),
                                  fingerprint='other', expected_count=N)
    order, loaded = selection.load_selection(root, 'corn')
    assert np.array_equal(loaded, ks['corn']) and np.array_equal(order[3], selection.stable_order(reader.array[3:4])[0])
    with pytest.raises(ValueError, match='Router K'):
        selection.build_selection(tmp_path / 'short', reader, {'corn': np.zeros(N - 1, int)}, loss_names=('corn',), fingerprint='x', expected_count=N)
    np.save(root / 'selection' / 'k_corn.npy', np.full(N, 8, dtype=np.int16))
    with pytest.raises(ValueError, match='checksum'):
        selection.verify_selection(root)


def make_run(ks_by_loss, batch=4):
    return dict(policy=dict(test_count=N, bench_batch=batch), fingerprint='run-fp',
                identities=dict(benchmark={name: f'cfg-{name}' for name in ks_by_loss}))


def make_rows():
    return [dict(sample_id=f'test-{i}', eval_id=i, question=f'q{i}', answer=f'a{i}', input_ids=list(range(1600 + i % 7)),
                 image_positions=list(range(1536)), feature_index=i % 5) for i in range(N)]


class FakeCache:
    def __getitem__(self, i):
        return np.zeros((6, 256, 2048), dtype=np.float16)


def fake_generate(calls):
    def generate(model, tokenizer, rows, projected):
        calls.append([(r['sample_id'], len(r['selection'])) for r in rows])
        for r in rows:
            assert r['selection'] == sorted(r['selection']) and len(set(r['selection'])) == len(r['selection'])
        return [dict(prediction=f"pred-{r['sample_id']}", generated_ids=[1, 2], generated_length=2, stop_reason='eos') for r in rows]
    return generate


def test_execute_benchmark_batches_by_k_resumes_and_restores_eval_order(tmp_path):
    ks = {'corn': np.array([8, 16, 32, 8, 512, 16, 8] * 4)[:N], 'bce': np.array([64] * N)}
    root, reader, _ = build_root(tmp_path, ks)
    run, rows = make_run(ks), make_rows()
    atomic_jsonl(root / 'inputs.jsonl', rows)
    order, k_arr = selection.load_selection(root, 'corn')
    plan = selection.plan_batches(k_arr, [len(r['input_ids']) for r in rows], 4)
    calls = []
    # Fail halfway: committed batches must survive and not be regenerated.
    state = {'n': 0}

    def flaky(model, tokenizer, batch, projected):
        state['n'] += 1
        if state['n'] == 3:
            raise RuntimeError('boom')
        return fake_generate(calls)(model, tokenizer, batch, projected)

    with pytest.raises(RuntimeError, match='boom'):
        execute_benchmark(root, run, 'corn', rows, None, None, FakeCache(), plan, order, k_arr, generate_fn=flaky, attempt='a1')
    store = BenchmarkStore(root, run, 'corn', plan)
    assert store.committed_rows() == sum(len(p) for p in plan[:2]) and not (store.folder / 'complete.json').exists()
    calls.clear()
    progress = []
    result = execute_benchmark(root, run, 'corn', rows, None, None, FakeCache(), plan, order, k_arr, generate_fn=fake_generate(calls),
                               attempt='a2', progress=lambda **kw: progress.append(kw))
    assert len(calls) == len(plan) - 2                                  # first two batches were reused
    assert [r['eval_id'] for r in result] == list(range(N))             # original order restored
    assert all(r['k'] == int(k_arr[r['eval_id']]) and r['prediction'] == f"pred-{r['sample_id']}" for r in result)
    for batch in calls:                                                 # every physical batch has one K, no padding to the max K
        assert len({length for _, length in batch}) == 1
    assert config_complete(root, run, 'corn', plan) and store.finalized_rows() == result
    timing = read_json(store.folder / 'timing.json')
    assert timing['resumed'] and timing['reused_rows'] == store.committed_rows() - timing['generated_rows'] and not timing['continuous']
    assert progress[-1]['stage'] == 'benchmark_done' and progress[-1]['processed'] == N
    # report-only pass keeps the real timing and regenerates nothing
    calls.clear()
    execute_benchmark(root, run, 'corn', rows, None, None, FakeCache(), plan, order, k_arr, generate_fn=fake_generate(calls), attempt='a3')
    assert calls == [] and read_json(store.folder / 'timing.json') == timing


def test_store_rejects_foreign_or_corrupt_journals(tmp_path):
    ks = {'corn': np.array([8] * N)}
    root, _, _ = build_root(tmp_path, ks)
    run, rows = make_run(ks), make_rows()
    atomic_jsonl(root / 'inputs.jsonl', rows)
    plan = selection.plan_batches(ks['corn'], [len(r['input_ids']) for r in rows], 4)
    store = BenchmarkStore(root, run, 'corn', plan)
    good = [dict(sample_id=rows[i]['sample_id'], eval_id=i, reference=rows[i]['answer']) for i in plan[0]]
    with pytest.raises(ValueError, match='membership'):
        store.commit(0, good[::-1], dict())
    with pytest.raises(ValueError, match='Reference'):
        store.commit(0, [dict(r, reference='wrong') for r in good], dict())
    store.commit(0, good, dict(seconds=1))
    with pytest.raises(ValueError, match='already'):
        store.commit(0, good, dict(seconds=1))
    path = store.folder / 'batches' / '000000.json'
    value = json.loads(path.read_text())
    value['payload']['rows'][0]['reference'] = 'tampered'
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='checksum'):
        store.load(0)
    with pytest.raises(ValueError):
        store.complete_rows()
    # a different selection (K arrays) changes the journal identity
    other = BenchmarkStore(root, run, 'corn', plan)
    np.save(root / 'selection' / 'k_corn.npy', np.full(N, 16, dtype=np.int16))
    receipt = read_json(root / 'selection' / 'selection.json')
    receipt['files']['k_corn.npy'] = digest(root / 'selection' / 'k_corn.npy')
    atomic_json(root / 'selection' / 'selection.json', receipt)
    assert BenchmarkStore(root, run, 'corn', plan).fingerprint != other.fingerprint


def test_progress_translator_counts_only_new_rows():
    events = []
    progress = BenchmarkProgress(lambda **kw: events.append(kw), initial=8, total=20)
    progress(stage='benchmark', processed=8, batch_start=1.0)
    progress(stage='benchmark', processed=12, batch_start=None)
    progress(stage='benchmark', processed=12, batch_start=2.0)
    progress(stage='benchmark', processed=16, batch_start=None)
    assert [e['processed'] for e in events] == [8, 12, 12, 16] and events[-1]['new_committed'] == 8
    progress(stage='benchmark_done', processed=20, batch_start=None)
    assert events[-1]['processed'] == 16 and events[-1]['new_committed'] == 8


def test_worker_pipeline_runs_preflight_at_kmax_before_generating(tmp_path):
    ks = {'corn': np.array([8, 32] * 12)[:N], 'bce': np.array([8] * N)}
    root, _, _ = build_root(tmp_path, ks)
    run, rows = make_run(ks), make_rows()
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
        assert name == 'corn' and seen, 'preflight must run before generation'
        atomic_json(root_ / 'benchmark' / name / 'timing.json', dict(attempt='att', seconds=1.))
        atomic_json(root_ / 'benchmark' / name / 'attempts' / 'att.json', dict())
        kw['progress'](stage='benchmark_done', processed=len(rows_))

    execute_loaded(root, run, schedule, 0, 'att', Model(), None, FakeCache(), lambda **kw: events.append(kw), lambda: None,
                   preflight_fn=preflight, benchmark_fn=benchmark_fn)
    assert seen['shape'] == (N, 32) and seen['batch'] == 4 and seen['kw']['name'] == 'top_k' and seen['kw']['stage'] == 'benchmark'
    assert read_json(root / 'stages' / 'benchmark' / 'attempts' / 'att' / 'preflight0.json')['k_max'] == 32
    assert events[-1]['state'] == 'done'


def test_bundle_keeps_results_and_checkpoints_but_not_heavy_artifacts(tmp_path):
    root = tmp_path / 'out'
    keep = ['run.json', 'prepare_report.json', 'train/corn/checkpoints/best.pt', 'train/corn/checkpoints/latest.pt', 'train/bce/offline.json',
            'selection/k_corn.npy', 'selection/selection.json', 'benchmark/corn/predictions.jsonl', 'report/benchmark_scores.json']
    skip = ['prepared/pooled.npy', 'prepared/embedding.npy', 'selection/order.npy', 'prompt/attention.npy', 'shared_models/model.safetensors',
            'sources/x', 'stages/train/worker0.lock', 'train/corn/x.tmp']
    for name in keep + skip:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b'data')
    archive = bundle.make_bundle(root)
    names = set(zipfile.ZipFile(archive).namelist())
    assert names == set(keep)
    sidecar = read_json(root / (bundle.NAME + '.sha256.json'))
    assert sidecar['files'] == len(keep) and sidecar['sha256'] == digest(archive)
    again = bundle.make_bundle(root)                       # the previous ZIP and sidecar never nest inside the new one
    assert set(zipfile.ZipFile(again).namelist()) == set(keep)
