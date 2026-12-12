"""CPU-only tests for the isolated internvl_priortr_benchmark package."""
import ast
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from internvl_benchmark.store import atomic_json, digest, read_json
from internvl_priortr_benchmark import data, reporting, runtime, worker
from internvl_priortr_benchmark.config import SCORE_METRIC, VISUAL, build_schedule, config_name, validate_options
from internvl_priortr_benchmark.state import BatchStore, initialize, read_run

K = 4
LAYER_COUNT = 24


# ---------------------------------------------------------------- fixtures
def make_export(folder, count=6, seed=3, tamper=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    scores = rng.normal(0, 1, size=(count, LAYER_COUNT, VISUAL)).astype(np.float16)  # signed on purpose
    np.save(folder / 'priortr_s.npy', scores)
    sha = digest(folder / 'priortr_s.npy')
    manifest = dict(schema='internvl-priortr-scores-v1', fingerprint='fp-test', count=count,
                    shape=[count, LAYER_COUNT, VISUAL], dtype='float16', eps=1e-10,
                    files={'priortr_s': 'priortr_s.npy'}, sha256={'export/priortr_s.npy': ('0' * 64 if tamper else sha)},
                    sample_ids=[f's-{i}' for i in range(count)],
                    metadata=dict(measurement=dict(model=dict(base={'model_id': 'b'}, adapter=None)), source_provenance={}))
    atomic_json(folder / 'manifest.json', manifest)
    return scores


def make_rows(count):
    return [dict(sample_id=f's-{i}', eval_id=i, question=f'q{i}', answer=f'a{i}', feature_index=0,
                 input_ids=[1, 2, 3], image_positions=[0]) for i in range(count)]


def fake_generate(calls):
    def generate(model, tokenizer, batch, features):
        calls.append([r['eval_id'] for r in batch])
        assert all(len(r['selection']) == K for r in batch)
        return [dict(prediction=f'a{r["eval_id"]}', generated_ids=[5, 6], generated_length=2, stop_reason='eos') for r in batch]
    return generate


def fake_scorer(rows, expected_count):
    assert len(rows) == expected_count
    return dict(metrics=dict(BLEU4=0.5, ROUGE_L=0.6, CIDEr=0.7, METEOR=0.4))


def build_run(tmp_path, count=6, batch=2, layers=(2,)):
    export_dir = tmp_path / 'scores'
    make_export(export_dir, count)
    export = data.open_score_export(export_dir, expected_count=count)
    out = tmp_path / 'out'
    rows = make_rows(count)
    exp = dict(count=count, k=K, batch_size=batch, execution={'x': 1})
    run = initialize(out, exp, rows, list(layers), 'measure')
    for layer in layers:
        data.save_selection(out, export, layer, K)
    atomic_json(out / 'requested.json', dict(layers=list(layers), mode='measure'))
    return out, run, rows, export


@pytest.fixture(autouse=True)
def idle(monkeypatch):
    monkeypatch.setattr(runtime, 'ensure_idle', lambda root: None)


# ---------------------------------------------------------------- config / schedule
def test_validate_options():
    assert validate_options([2, 5], 64, 8) == ([2, 5], 64, 8)
    for bad in ([], [24], [-1], [1, 1], [True], ['2']):
        with pytest.raises(ValueError):
            validate_options(bad, 64, 8)
    for bad_k in (0, 1537, 64.0, True):
        with pytest.raises(ValueError):
            validate_options([1], bad_k, 8)
    with pytest.raises(ValueError):
        validate_options([1], 64, 0)
    assert config_name(2, 64) == 'layer_02_top_0064'


def test_schedule_single_layer_is_sharded_by_batches():
    count, batch = 16817, 8
    plan = build_schedule([2], count, batch)
    assert plan['mode'] == 'sharded_single_layer' and len(plan['tasks']) == 2
    a, b = plan['tasks'][0][0], plan['tasks'][1][0]
    assert a['layer'] == b['layer'] == 2 and not a['finalize_in_worker'] and not b['finalize_in_worker']
    assert set(a['batch_starts']).isdisjoint(b['batch_starts'])
    assert a['batch_starts'] + b['batch_starts'] == list(range(0, count, batch))
    assert abs(len(a['batch_starts']) - len(b['batch_starts'])) <= 1


def test_schedule_multi_layer_and_edges():
    plan = build_schedule([2, 6, 12, 16], 40, 8)
    assert plan['mode'] == 'multi_layer'
    assert [t['layer'] for t in plan['tasks'][0]] == [2, 6] and [t['layer'] for t in plan['tasks'][1]] == [12, 16]
    assert all(t['finalize_in_worker'] and t['batch_starts'] == list(range(0, 40, 8)) for g in plan['tasks'] for t in g)
    odd = build_schedule([1, 2, 3], 16, 8)
    assert [len(g) for g in odd['tasks']] == [2, 1]
    assert build_schedule([], 16, 8) == dict(mode='empty', tasks=[])
    tiny = build_schedule([5], 4, 8)  # a single batch cannot be split
    assert tiny['mode'] == 'multi_layer' and len(tiny['tasks']) == 1 and tiny['tasks'][0][0]['finalize_in_worker']


# ---------------------------------------------------------------- Top-K selection
def test_topk_signed_selects_largest_values_in_source_order():
    rng = np.random.default_rng(0)
    values = rng.normal(0, 1, size=(5, VISUAL)).astype(np.float16)
    out = data.topk_indices_signed(values, 64)
    assert out.dtype == np.uint16 and out.shape == (5, 64)
    for row, picked in zip(values.astype(np.float32), out):
        assert (np.diff(picked.astype(np.int32)) > 0).all()
        expected = np.sort(np.argsort(-row, kind='stable')[:64])
        np.testing.assert_array_equal(picked, expected)
        assert row[picked].min() >= np.sort(row)[-64]  # negative values are never preferred over larger ones


def test_topk_signed_stable_ties_and_rejects_nonfinite():
    flat = np.zeros((1, VISUAL), dtype=np.float16)
    np.testing.assert_array_equal(data.topk_indices_signed(flat, 5)[0], np.arange(5))
    bad = flat.copy()
    bad[0, 3] = np.nan
    with pytest.raises(ValueError):
        data.topk_indices_signed(bad, 5)
    with pytest.raises(ValueError):
        data.topk_indices_signed(flat, 0)
    with pytest.raises(ValueError):
        data.topk_indices_signed(flat[:, :10], 5)


# ---------------------------------------------------------------- export discovery / validation
def test_open_export_directory_and_nested_export_dir(tmp_path):
    scores = make_export(tmp_path / 'a' / 'export', 6)
    export = data.open_score_export(data.find_score_export(str(tmp_path / 'a')), expected_count=6)
    assert export.array.shape == (6, LAYER_COUNT, VISUAL) and (np.asarray(export.array) < 0).any()
    np.testing.assert_array_equal(np.asarray(export.array), scores)
    direct = data.open_score_export(tmp_path / 'a' / 'export', expected_count=6)
    assert direct.score_sha256 == export.score_sha256


def test_open_export_from_zip_and_rejects_tampering(tmp_path):
    src = tmp_path / 'src' / 'export'
    make_export(src, 6)
    archive = tmp_path / 'priortr_exports.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.write(src / 'priortr_s.npy', 'export/priortr_s.npy')
        z.write(src / 'manifest.json', 'export/manifest.json')
    folder = data.find_score_export(str(archive), extract_root=tmp_path / 'cache')
    assert data.open_score_export(folder, expected_count=6).array.shape[0] == 6
    assert data.find_score_export(str(archive), extract_root=tmp_path / 'cache') == folder  # idempotent
    make_export(tmp_path / 'bad', 6, tamper=True)
    with pytest.raises(ValueError, match='checksum'):
        data.open_score_export(tmp_path / 'bad', expected_count=6)
    with pytest.raises(ValueError):
        data.open_score_export(tmp_path / 'a_missing_dir', expected_count=6)


def test_open_export_rejects_wrong_count_and_nonfinite(tmp_path):
    make_export(tmp_path / 'e', 6)
    with pytest.raises(ValueError):
        data.open_score_export(tmp_path / 'e', expected_count=7)
    scores = np.load(tmp_path / 'e' / 'priortr_s.npy')
    scores[0, 0, 0] = np.inf
    np.save(tmp_path / 'e' / 'priortr_s.npy', scores)
    manifest = read_json(tmp_path / 'e' / 'manifest.json')
    manifest['sha256']['export/priortr_s.npy'] = digest(tmp_path / 'e' / 'priortr_s.npy')
    atomic_json(tmp_path / 'e' / 'manifest.json', manifest)
    with pytest.raises(ValueError, match='Nonfinite'):
        data.open_score_export(tmp_path / 'e', expected_count=6)


def test_align_rows(tmp_path):
    make_export(tmp_path / 'e', 3)
    manifest = read_json(tmp_path / 'e' / 'manifest.json')
    data.align_rows(make_rows(3), manifest)
    rows = make_rows(3)
    rows[1]['sample_id'] = 'other'
    with pytest.raises(ValueError):
        data.align_rows(rows, manifest)
    with pytest.raises(ValueError):
        data.align_rows(make_rows(2), manifest)


def test_selection_is_saved_verified_and_reused(tmp_path):
    out, run, rows, export = build_run(tmp_path)
    folder = out / 'configs' / config_name(2, K)
    selection = data.read_selection(folder, 6, K)
    expected = data.topk_indices_signed(np.asarray(export.array[:, 2, :]), K)
    np.testing.assert_array_equal(selection, expected)
    first = read_json(folder / 'selection.json')
    assert data.save_selection(out, export, 2, K) == first  # reuse
    with open(folder / 'selection.npy', 'r+b') as stream:
        stream.seek(-1, 2)
        stream.write(b'\xff')
    with pytest.raises(ValueError):
        data.read_selection(folder, 6, K)


# ---------------------------------------------------------------- model provenance matching
def test_adapter_spec_and_identity_matching():
    base = {'model_id': 'OpenGVLab/InternVL2_5-2B', 'revision': 'r'}
    adapter = {'repo': 'u/lora', 'revision': 'c' * 40, 'hashes': {'adapter_config.json': 'x'}}
    merged = dict(base=base, adapter=adapter, merge=runtime.MERGE_POLICY, merge_code={'a': 'b'})
    with_lora = dict(base=base, adapter=merged)
    assert runtime._adapter_spec(with_lora) == adapter
    assert runtime._adapter_spec(dict(base=base, adapter=None)) is None
    assert runtime._adapter_spec(dict(base=base, adapter=adapter)) == adapter
    assert runtime._identity_matches(merged, with_lora, adapter)
    assert not runtime._identity_matches(dict(merged, merge='other'), with_lora, adapter)
    assert not runtime._identity_matches(dict(merged, adapter=dict(adapter, revision='d' * 40)), with_lora, adapter)


# ---------------------------------------------------------------- end-to-end with fake generation
def cache_stub(count):
    frame = np.zeros((6, 256, 2048), dtype=np.float16)
    return {0: frame}


def run_task(out, run, rows, task, rank, attempt, calls, check=lambda: None):
    return worker.execute_task(out, run, task, rows, None, None, cache_stub(len(rows)), attempt, rank=rank,
                               generate_fn=fake_generate(calls), check=check)


def write_timing(out, attempt, rank, layer, mode, seconds):
    atomic_json(out / 'attempts' / attempt / f'timing{rank}_{layer}.json',
                dict(layer=layer, rank=rank, mode=mode, seconds=seconds, peak_vram_bytes=10 * (rank + 1)))


def test_sharded_single_layer_end_to_end_with_resume(tmp_path):
    out, run, rows, _ = build_run(tmp_path, count=6, batch=2, layers=(2,))
    plan = build_schedule([2], 6, 2)
    assert plan['mode'] == 'sharded_single_layer'
    t0, t1 = plan['tasks'][0][0], plan['tasks'][1][0]
    calls0, calls1 = [], []
    # GPU0 is interrupted after its first batch, then resumed: committed work must not be redone.
    seen = {'n': 0}

    def crash_after_first():
        seen['n'] += 1
        if seen['n'] == 2:
            raise RuntimeError('simulated interruption')

    with pytest.raises(RuntimeError, match='simulated'):
        run_task(out, run, rows, t0, 0, 'attemptA', calls0, check=crash_after_first)
    assert calls0 == [[0, 1]]
    assert not runtime._batches_complete(out, run, 2)
    run_task(out, run, rows, t0, 0, 'attemptA', calls0)
    assert calls0 == [[0, 1], [2, 3]]  # first batch skipped on resume
    run_task(out, run, rows, t1, 1, 'attemptA', calls1)
    assert calls1 == [[4, 5]]
    store = BatchStore(out, run, 2)
    assert not (store.folder / 'complete.json').exists()  # shard workers never finalize
    assert runtime._batches_complete(out, run, 2)
    assert runtime.resolve_mode(out, 'auto', [2], K, 2) == 'report'
    write_timing(out, 'attemptA', 0, 2, 'sharded_single_layer', 5.0)
    write_timing(out, 'attemptA', 1, 2, 'sharded_single_layer', 7.0)

    path = out / 'run.json'
    assert reporting.finalize_results(path, layers=[2]) == [dict(layer=2, count=6)]
    predictions = [json.loads(l) for l in (store.folder / 'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [p['eval_id'] for p in predictions] == list(range(6))
    summary = reporting.score_results(path, layers=[2], scorer=fake_scorer)
    item = summary['results'][0]
    assert item['execution_mode'] == 'two_gpu_sharded' and item['inference_wall_seconds'] == 7.0
    assert item['score_metric'] == SCORE_METRIC and item['questions'] == 6 and item['BLEU4'] == 0.5
    assert item['peak_vram_bytes'] == 20
    archive = reporting.bundle_results(path)
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
    assert f'configs/{config_name(2, K)}/predictions.jsonl' in names and 'run.json' in names
    assert not any('/batches/' in n or n.endswith('.npy') and 'selection' not in n for n in names)


def test_multi_layer_end_to_end(tmp_path):
    out, run, rows, _ = build_run(tmp_path, count=6, batch=2, layers=(2, 9))
    plan = build_schedule([2, 9], 6, 2)
    assert plan['mode'] == 'multi_layer'
    calls = []
    for rank, group in enumerate(plan['tasks']):
        for task in group:
            run_task(out, run, rows, task, rank, 'attemptB', calls)
            write_timing(out, 'attemptB', rank, task['layer'], 'multi_layer', 3.0 + rank)
    for layer in (2, 9):
        assert (out / 'configs' / config_name(layer, K) / 'complete.json').exists()  # owners finalize themselves
    path = out / 'run.json'
    summary = reporting.score_results(path, layers=[2, 9], scorer=fake_scorer)
    modes = {r['layer']: (r['execution_mode'], r['inference_wall_seconds']) for r in summary['results']}
    assert modes == {2: ('single_gpu_per_layer', 3.0), 9: ('single_gpu_per_layer', 4.0)}
    assert reporting.bundle_results(path).is_file()
    csv_text = (out / read_json(out / 'latest_report.json')['directory'] / 'summary.csv').read_text(encoding='utf-8')
    assert 'execution_mode' in csv_text.splitlines()[0]


def test_resumed_attempts_are_not_reported_as_continuous(tmp_path):
    out, run, rows, _ = build_run(tmp_path, count=4, batch=2, layers=(2,))
    task = dict(layer=2, batch_starts=[0], finalize_in_worker=False)
    run_task(out, run, rows, task, 0, 'first', [])
    run_task(out, run, rows, dict(task, batch_starts=[2]), 0, 'second', [])
    write_timing(out, 'first', 0, 2, 'sharded_single_layer', 1.0)
    write_timing(out, 'second', 0, 2, 'sharded_single_layer', 1.0)
    reporting.finalize_results(out / 'run.json', layers=[2])
    item = reporting.score_results(out / 'run.json', layers=[2], scorer=fake_scorer)['results'][0]
    assert item['execution_mode'] == 'resumed_or_mixed' and item['inference_wall_seconds'] is None
    assert item['continuous_attempt'] is False


# ---------------------------------------------------------------- notebook
def test_notebook_is_valid_and_wired_to_new_package():
    path = Path('notebooks/kaggle_internvl_priortr_topk_benchmark.ipynb')
    nb = json.loads(path.read_text(encoding='utf-8'))
    code = [c for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(code) == 8
    for cell in code:
        ast.parse(''.join(cell['source']))
    text = '\n'.join(''.join(c['source']) for c in code)
    assert "'internvl_priortr_benchmark')" in text and 'internvl_priortr_benchmark/requirements.txt' in text
    for needed in ('prepare_run', 'launch_workers', 'wait_workers', 'finalize_results', 'score_results', 'bundle_results',
                   'SCORE_INPUT', 'TOP_K = 64', 'LAYER_IDS = []'):
        assert needed in text
    assert 'internvl_topk_benchmark.runtime import' not in text  # no accidental use of the old controller
