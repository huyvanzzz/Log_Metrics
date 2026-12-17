"""CPU tests of the labelled-row attention export: fake tokenizer/model, no GPU, no downloads."""
import numpy as np
import pytest
from internvl_analysis.inputs import tokenize_rows
from internvl_benchmark.cache import CAMERAS, frame_key
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity
from internvl_router_attn import config, export, inputs, runtime, state, verify, worker

VISUAL = config.VISUAL_TOKENS


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=True, truncation=False):
        return dict(input_ids=[int(t) for t in text.split()])

    def decode(self, ids):
        return ' '.join(map(str, ids))


def render(question):
    return ' '.join(['1'] * 5 + ['92546'] * VISUAL + [question, '7'])


def paths(n):
    return {camera: f'nuscenes/samples/{camera}/scene-{n:03d}__{camera}__{1000 + n}.jpg' for camera in CAMERAS}


def records(count=10):
    out = []
    for i in range(count):
        p = paths(i % 4)
        out.append(dict(index=i, question=str(20 + i % 3), answer='a', camera_paths=p, frame_key=frame_key(p)))
    return out


def cache_index():
    return {frame_key(paths(n)): n for n in range(4)}


def lengths(recs):
    return {r['question']: 5 + VISUAL + 2 for r in recs}


def test_label_rows_follow_the_table_and_check_every_link():
    recs = records()
    rows = inputs.label_rows(recs, cache_index(), lengths(recs))
    assert [r['sample_id'] for r in rows][:3] == ['router-00000', 'router-00001', 'router-00002']
    assert [r['eval_id'] for r in rows] == list(range(10))
    assert all(r['feature_index'] == i % 4 and r['prompt_length'] == 5 + VISUAL + 2 for i, r in enumerate(rows))
    with pytest.raises(ValueError, match='not in the projected cache'):
        inputs.label_rows(recs, {}, lengths(recs))
    with pytest.raises(ValueError, match='index'):
        inputs.label_rows([dict(recs[0], index=3)], cache_index(), lengths(recs))
    with pytest.raises(ValueError, match='frame key'):
        inputs.label_rows([dict(recs[0], frame_key='0' * 64)], cache_index(), lengths(recs))
    bad = dict(recs[0], camera_paths={k: v for k, v in recs[0]['camera_paths'].items() if k != 'Back'})
    with pytest.raises(ValueError, match='cameras'):
        inputs.label_rows([bad], cache_index(), lengths(recs))


def test_tokenize_row_gives_exactly_what_the_analysis_tokenization_gives():
    recs = records(6)
    rows = inputs.label_rows(recs, cache_index(), lengths(recs))
    tokenizer = FakeTokenizer()
    reference = tokenize_rows([dict(r) for r in rows], tokenizer, render, cache_index())
    ours = [inputs.tokenize_row(r, tokenizer, render) for r in rows]
    for a, b in zip(reference, ours):
        assert a == b
    assert ours[0]['query_position'] == len(ours[0]['input_ids']) - 1 and len(ours[0]['image_positions']) == VISUAL


def test_tokenize_row_refuses_a_different_prompt_than_the_preparation_or_a_bad_prompt():
    recs = records(2)
    rows = inputs.label_rows(recs, cache_index(), lengths(recs))
    with pytest.raises(ValueError, match='prompt length'):
        inputs.tokenize_row(dict(rows[0], prompt_length=5), FakeTokenizer(), render)
    with pytest.raises(ValueError, match='positions'):
        inputs.tokenize_row(rows[0], FakeTokenizer(), lambda q: '1 2 3 92546')
    with pytest.raises(ValueError, match='positions'):                      # the query would be an image token
        inputs.tokenize_row(dict(rows[0], prompt_length=None), FakeTokenizer(), lambda q: ' '.join(['92546'] * VISUAL))


def test_verify_indices_are_spread_distinct_and_in_range():
    chosen = inputs.verify_indices(256, 16817)
    assert len(chosen) == 256 and chosen[0] == 0 and chosen[-1] == 16816 and chosen == sorted(set(chosen))
    assert inputs.verify_indices(5, 5) == [0, 1, 2, 3, 4]
    for bad in (0, 6):
        with pytest.raises(ValueError):
            inputs.verify_indices(bad, 5)


def test_compare_and_thresholds():
    rng = np.random.default_rng(0)
    expected = rng.dirichlet(np.ones(VISUAL) * 0.3, 12).astype(np.float32) * 0.5
    same = verify.compare(expected, expected)
    assert same['max_abs'] == 0 and same['mean_top_k_overlap'] == 1.0 and same['exact_top_k_rows'] == 12 and verify.passed(same)
    noisy = verify.compare(expected * (1 + 1e-3 * rng.normal(size=expected.shape)), expected)
    assert noisy['mean_relative_l1'] < 0.01 and noisy['mean_top_k_overlap'] > 0.9
    other = verify.compare(rng.dirichlet(np.ones(VISUAL) * 0.3, 12) * 0.5, expected)
    assert other['mean_top_k_overlap'] < 0.5 and not verify.passed(other)
    assert not verify.passed(same, min_overlap=1.01)
    with pytest.raises(ValueError, match='Shapes'):
        verify.compare(expected[:3], expected)
    with pytest.raises(ValueError, match='Non-finite'):
        verify.compare(np.full_like(expected, np.nan), expected)


def fake_operations(calls=None):
    """fuse: left-padded ids; prompt: a deterministic attention vector per sample, so the order of rows can be checked."""
    def fuse(model, rows, features):
        width = max(len(r['input_ids']) for r in rows)
        if calls is not None:
            calls.append([r['sample_id'] for r in rows])
        return dict(input_ids=np.zeros((len(rows), width), np.int64), rows=[r['eval_id'] for r in rows],
                    lengths=[len(r['input_ids']) for r in rows], first=[r['image_positions'][0] for r in rows])

    def prompt(model, fused, layer_ids):
        assert layer_ids == [config.LAYER]
        positions = fused['image_positions']
        assert len(positions) == len(fused['rows'])
        for row_positions, length, first in zip(positions, fused['lengths'], fused['first']):   # absolute positions in the padded batch
            width = fused['input_ids'].shape[1]
            assert row_positions[0] == width - length + first and row_positions[-1] == width - length + first + VISUAL - 1
        return np.stack([attention_of(i)[None] for i in fused['rows']])
    return dict(fuse=fuse, prompt=prompt)


def attention_of(eval_id):
    values = np.random.default_rng(eval_id).random(VISUAL).astype(np.float32)
    return values / values.sum() * 0.5


def test_batch_attention_locates_image_tokens_after_padding_and_checks_shape():
    recs = records(4)
    rows = [inputs.tokenize_row(r, FakeTokenizer(), render) for r in inputs.label_rows(recs, cache_index(), lengths(recs))]
    rows[1] = dict(rows[1], input_ids=[0, 0, 0] + rows[1]['input_ids'], image_positions=[p + 3 for p in rows[1]['image_positions']])
    out = export.batch_attention(None, rows, [None] * 4, operations=fake_operations())
    assert out.shape == (4, VISUAL) and out.dtype == np.float32
    assert np.array_equal(out[2], attention_of(2))
    with pytest.raises(ValueError, match='shape'):
        export.batch_attention(None, rows, [None] * 4, operations=dict(fake_operations(), prompt=lambda m, f, layer_ids: np.zeros((4, 2, VISUAL))))


def test_batches_and_read_features():
    assert export.batches(5, 2) == [(0, 2), (2, 4), (4, 5)] and export.batches(0, 2) == []
    reader = {0: np.ones((6, 256, 2048), np.float16), 1: np.full((2,), np.nan, np.float16), 2: np.ones((3,), np.float32)}
    assert len(export.read_features(reader, [dict(feature_index=0)])) == 1
    with pytest.raises(ValueError, match='Nonfinite'):
        export.read_features(reader, [dict(feature_index=1)], strict=False)
    with pytest.raises(ValueError, match='geometry'):
        export.read_features(reader, [dict(feature_index=2)])
    assert len(export.read_features(reader, [dict(feature_index=2)], strict=False)) == 1


def make_run(tmp_path, count=37, batch_size=4, verify_rows=5):
    """A prepared-looking run without the model/cache machinery (the controller's prepare needs a GPU-era environment)."""
    recs = records(count)
    rows = inputs.label_rows(recs, cache_index(), lengths(recs))
    atomic_jsonl(tmp_path / 'rows.jsonl', rows)
    tokenizer = FakeTokenizer()
    vrows = [inputs.tokenize_row(r, tokenizer, render) for r in rows[:verify_rows]]
    atomic_jsonl(tmp_path / 'verify_rows.jsonl', vrows)
    np.save(tmp_path / 'verify_expected.npy', np.stack([attention_of(r['eval_id']) for r in vrows]))
    files = {n: digest(tmp_path / n) for n in ('rows.jsonl', 'verify_rows.jsonl', 'verify_expected.npy')}
    run = dict(schema=config.SCHEMA, policy=dict(layer=config.LAYER, batch_size=batch_size, shards=2, measurement=config.MEASUREMENT,
                                                 verify_rows=list(range(verify_rows)),
                                                 thresholds=dict(min_top_k_overlap=0.99, max_relative_l1=0.05, top_k=64)),
               counts=dict(labels=count, verify=verify_rows, test=100), source=dict(), execution=state.execution_identity(), files=files)
    run['fingerprint'] = identity(run)
    atomic_json(tmp_path / 'run.json', run)
    return run


def run_ranks(tmp_path, run, *, calls=None, ranks=(0, 1)):
    tokenizer = FakeTokenizer()
    reader = {i: np.ones((2,), np.float16) for i in range(4)}
    for rank in ranks:
        worker.run_export(tmp_path, run, rank, None, reader, tokenizer, render, lambda **kw: None, lambda: None, operations=fake_operations(calls))


def test_export_two_ranks_then_finalize_gives_table_order_and_resumes(tmp_path, monkeypatch):
    run = make_run(tmp_path)
    calls = []
    run_ranks(tmp_path, run, calls=calls)
    assert runtime._pending(tmp_path, run) == []
    assert sum(len(c) for c in calls) == 37
    again = []
    run_ranks(tmp_path, run, calls=again)                                          # everything committed: nothing is measured again
    assert again == []
    with pytest.raises(RuntimeError, match='verification'):
        runtime.finalize(tmp_path)
    atomic_json(tmp_path / 'verify.json', dict(run_fingerprint=run['fingerprint'], passed=False))
    with pytest.raises(RuntimeError, match='did not pass'):
        runtime.finalize(tmp_path)
    atomic_json(tmp_path / 'verify.json', dict(run_fingerprint=run['fingerprint'], passed=True, rows=5))
    result = runtime.finalize(tmp_path)
    assert result.array.shape == (37, VISUAL) and result.array.dtype == np.float32
    for i in (0, 1, 18, 19, 36):                                                    # both shards, both ends
        assert np.array_equal(result.array[i], attention_of(i))
    assert [s['eval_id'] for s in result.samples] == list(range(37)) and result.samples[5]['prompt_length'] == 5 + VISUAL + 2
    assert result.metadata['layer'] == 17 and result.metadata['run_fingerprint'] == run['fingerprint']
    assert runtime.open_result(tmp_path / 'attention').manifest['complete']


def test_export_resumes_after_an_interruption_and_rejects_a_torn_batch(tmp_path):
    run = make_run(tmp_path)
    tokenizer = FakeTokenizer()
    reader = {i: np.ones((2,), np.float16) for i in range(4)}
    seen = []

    def stop_after_two(**kw):
        if kw.get('processed', 0) >= 8 and kw.get('stage') == 'export':
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        worker.run_export(tmp_path, run, 0, None, reader, tokenizer, render, stop_after_two, lambda: None, operations=fake_operations())
    run_ranks(tmp_path, run, calls=seen)                                           # rank 0 continues, rank 1 starts
    assert sum(len(c) for c in seen) == 37 - 8 and runtime._pending(tmp_path, run) == []
    # a commit that covers part of a fixed batch is refused
    import shutil
    shutil.rmtree(tmp_path / 'export_work')
    from internvl_analysis.storage import PromptShard
    shard = PromptShard(worker.shard_config(tmp_path, run), 0)
    shard.commit(0, np.stack([attention_of(i)[None] for i in range(2)]))
    with pytest.raises(ValueError, match='Partial'):
        run_ranks(tmp_path, run, ranks=(0,))


def test_export_refuses_an_unnormalised_row(tmp_path):
    run = make_run(tmp_path)
    ops = fake_operations()
    ops['prompt'] = lambda m, f, layer_ids: np.full((len(f['rows']), 1, VISUAL), 1.0, np.float32)
    with pytest.raises(ValueError, match='mass'):
        worker.run_export(tmp_path, run, 0, None, {i: np.ones((2,), np.float16) for i in range(4)}, FakeTokenizer(), render,
                          lambda **kw: None, lambda: None, operations=ops)


def test_verify_stage_report_and_gate(tmp_path):
    run = make_run(tmp_path, batch_size=2)
    reader = {i: np.ones((2,), np.float16) for i in range(4)}
    timing = worker.run_verify(tmp_path, run, None, reader, lambda **kw: None, lambda: None, operations=fake_operations())
    assert timing['rows'] == 5 and timing['batches'] == 3 and timing['rows_per_second_median'] > 0
    report = runtime.verify_report(tmp_path)
    assert report['passed'] and report['max_abs'] == 0 and report['mean_top_k_overlap'] == 1.0
    assert report['timing']['estimated_export_minutes_two_gpus'] == pytest.approx(report['timing']['estimated_export_minutes_one_gpu'] / 2)
    assert 'extrapolated' in report['timing']['estimate_note']
    wrong = np.load(tmp_path / 'verify' / 'attention.npy')
    np.save(tmp_path / 'verify' / 'attention.npy', wrong[::-1].copy())
    assert not runtime.verify_report(tmp_path)['passed']
    with pytest.raises(RuntimeError, match='did not pass'):
        runtime._require_verified(tmp_path, run)
    assert runtime.verify_report(tmp_path, min_overlap=0.0, max_relative_l1=10.0)['passed']
    runtime._require_verified(tmp_path, run)


def test_launch_export_needs_a_passed_verification(tmp_path):
    run = make_run(tmp_path)
    with pytest.raises(RuntimeError, match='verification'):
        runtime.launch_export(tmp_path)
    atomic_json(tmp_path / 'verify.json', dict(run_fingerprint='other', passed=True))
    with pytest.raises(RuntimeError, match='did not pass'):
        runtime.launch_export(tmp_path)


def test_run_receipt_detects_changed_inputs_and_code(tmp_path, monkeypatch):
    run = make_run(tmp_path)
    assert state.read_attn_run(tmp_path, check_execution=True)['fingerprint'] == run['fingerprint']
    with (tmp_path / 'rows.jsonl').open('a') as stream:
        stream.write('\n')
    with pytest.raises(ValueError, match='checksum'):
        state.read_attn_run(tmp_path)
    run = make_run(tmp_path)
    atomic_json(tmp_path / 'run.json', dict(run, policy=dict(run['policy'], batch_size=99)))
    with pytest.raises(ValueError, match='identity'):
        state.read_attn_run(tmp_path)
    run = make_run(tmp_path)
    monkeypatch.setattr(state, 'execution_identity', lambda: dict(sources={}, versions={}))
    with pytest.raises(ValueError, match='Code/libraries'):
        state.read_attn_run(tmp_path, check_execution=True)


def test_execution_identity_covers_this_package_and_the_measurement_code():
    sources = state.execution_identity()['sources']
    assert 'internvl_router_attn/export.py' in sources and 'internvl_router_attn/worker.py' in sources
    assert 'internvl_analysis/collector.py' in sources and 'internvl_benchmark/adapter.py' in sources


def test_result_detects_corruption(tmp_path):
    run = make_run(tmp_path)
    run_ranks(tmp_path, run)
    atomic_json(tmp_path / 'verify.json', dict(run_fingerprint=run['fingerprint'], passed=True))
    runtime.finalize(tmp_path)
    with (tmp_path / 'attention' / 'samples.jsonl').open('a') as stream:
        stream.write('x')
    with pytest.raises(ValueError, match='Checksum'):
        runtime.open_result(tmp_path / 'attention')


def test_bundle_has_the_result_and_receipts_but_not_the_work_shards(tmp_path):
    import zipfile
    run = make_run(tmp_path)
    run_ranks(tmp_path, run)
    atomic_json(tmp_path / 'verify.json', dict(run_fingerprint=run['fingerprint'], passed=True))
    runtime.finalize(tmp_path)
    names = set(zipfile.ZipFile(runtime.make_bundle(tmp_path)).namelist())
    assert {'attention/attention.npy', 'attention/manifest.json', 'run.json', 'verify.json'} <= names
    assert not any(n.startswith('export_work') for n in names)


def test_configuration_reuses_the_analysis_policy_and_layer_17():
    from internvl_analysis.config import POLICY
    assert config.LAYER == 17 and config.BATCH_SIZE == POLICY['batch_size'] == 16
    assert config.MEASUREMENT['forward'] == 'fp16_sdpa' and config.MEASUREMENT['image_renormalization'] is False
    assert config.MEASUREMENT['query'] == 'last_valid_native_prompt_or_generated_content_including_self'
    with pytest.raises(ValueError):
        config.validate_counts(0, 16)
