import json
import numpy as np
import pytest
from internvl_benchmark.store import atomic_json, atomic_jsonl, identity, read_json
from internvl_router import prepare, reporting, selection
from internvl_router.bench_worker import configuration_plan
from internvl_router.benchmark import execute_benchmark
from internvl_router.config import K_VALUES, LOSSES, SCHEMA
from internvl_router.train_worker import train_and_evaluate
from internvl_router import data as dataset_io
from test_router_training import RECIPE, tiny_dataset


def test_resolve_mode_follows_existing_run(tmp_path):
    assert prepare.resolve_mode(tmp_path, 'auto') == 'measure' and prepare.resolve_mode(tmp_path, 'measure') == 'measure'
    with pytest.raises(FileNotFoundError):
        prepare.resolve_mode(tmp_path, 'resume')
    with pytest.raises(ValueError):
        prepare.resolve_mode(tmp_path, 'bogus')
    (tmp_path / 'run.json').write_text('{}')
    assert prepare.resolve_mode(tmp_path, 'auto') == 'resume' and prepare.resolve_mode(tmp_path, 'report') == 'resume'
    with pytest.raises(FileExistsError):
        prepare.resolve_mode(tmp_path, 'measure')


def test_label_source_must_match_export_model():
    measurement = dict(model=dict(base='b', adapter='a'))
    prepare.check_label_source(dict(policy=dict(model=dict(base='b', adapter='a'))), measurement)
    with pytest.raises(ValueError, match='base'):
        prepare.check_label_source(dict(policy=dict(model=dict(base='x', adapter='a'))), measurement)
    with pytest.raises(ValueError, match='adapter'):
        prepare.check_label_source(dict(policy=dict(model=dict(base='b', adapter='x'))), measurement)


def test_arrays_are_assembled_and_localised_to_the_embedding_subset():
    records = [dict(question='q1', qtype='a'), dict(question='q2', qtype='b'), dict(question='q1', qtype='a')]
    test_rows = [dict(question='q2'), dict(question='q1')]
    qinfo = {'q1': (1700, [900, 5, 77]), 'q2': (1710, [5, 1200])}
    arrays = prepare.build_arrays(records, [0, 3, 6], np.zeros((3, 7)), [0, 1, 2], qinfo, test_rows, qinfo, [0, 1, 0], [2, 3], ['a', 'b'])
    assert arrays['prompt_length'].tolist() == [1700, 1710, 1700] and arrays['qtype'].tolist() == [0, 1, 0]
    assert arrays['q_offsets'].tolist() == [0, 3, 5, 8] and arrays['test_prompt_length'].tolist() == [1710, 1700]
    vocab = np.array(sorted({900, 5, 77, 1200}), dtype=np.int32)
    local = prepare.localize(arrays, vocab)
    assert vocab[local['q_tokens']].tolist() == [900, 5, 77, 5, 1200, 900, 5, 77]
    assert vocab[local['test_q_tokens']].tolist() == [5, 1200, 900, 5, 77]
    with pytest.raises(ValueError, match='missing'):
        prepare.localize(dict(q_tokens=np.array([3]), test_q_tokens=np.array([5])), vocab)


def test_extract_embedding_takes_the_used_rows_and_records_the_full_hash(tmp_path):
    import hashlib
    import torch
    from safetensors.torch import save_file
    table = torch.arange(12 * 4, dtype=torch.float16).reshape(12, 4)
    save_file({'emb': table, 'other': torch.zeros(2)}, str(tmp_path / 'model.safetensors'))
    values, vocab, full = prepare.extract_embedding(tmp_path, [7, 3, 3, 9], key='emb', shape=(12, 4))
    assert vocab.tolist() == [3, 7, 9] and np.array_equal(values, table[[3, 7, 9]].numpy())
    assert full == hashlib.sha256(table.numpy().tobytes()).hexdigest()
    with pytest.raises(ValueError, match='not found'):
        prepare.extract_embedding(tmp_path, [1], key='missing', shape=(12, 4))
    with pytest.raises(ValueError, match='geometry'):
        prepare.extract_embedding(tmp_path, [1], key='emb', shape=(13, 4))
    with pytest.raises(ValueError, match='outside'):
        prepare.extract_embedding(tmp_path, [12], key='emb', shape=(12, 4))


class Reader:
    def __init__(self, n):
        self.array = (np.random.default_rng(0).random((n, 1536)) / 1536 * 24).astype(np.float32)
        self.samples = [dict(sample_id=f'test-{i}', eval_id=i, row_index=i) for i in range(n)]
        self.manifest = dict(fingerprint='prompt-fp')


class FakeCache:
    def __getitem__(self, i):
        return np.zeros((6, 256, 2048), dtype=np.float16)


def build_run(root, n_test):
    benchmark = {l: 'bench-' + l for l in LOSSES}
    run = dict(schema=SCHEMA, policy=dict(recipe=dict(RECIPE, epochs=2, batch_size=8), decode_threshold=.5, bench_batch=4, test_count=n_test, tau=.95),
               identities=dict(dataset='d', train={l: 'fp-' + l for l in LOSSES}, benchmark=benchmark), files={})
    rows = [dict(sample_id=f'test-{i}', eval_id=i, question=f'q{i}', answer=f'a{i}', input_ids=list(range(1700)),
                 image_positions=list(range(1536)), feature_index=i) for i in range(n_test)]
    atomic_jsonl(root / 'inputs.jsonl', rows)
    run['files'] = {'inputs.jsonl': __import__('internvl_benchmark.store', fromlist=['digest']).digest(root / 'inputs.jsonl')}
    run['fingerprint'] = identity({k: v for k, v in run.items() if k != 'fingerprint'})
    atomic_json(root / 'run.json', run)
    return run


def fake_generate(model, tokenizer, rows, projected):
    return [dict(prediction='p', generated_ids=[1, 2, 3], generated_length=3, stop_reason='eos') for _ in rows]


def fake_scorer(rows, expected_count):
    assert len(rows) == expected_count
    return dict(metrics={name: float(len(rows)) for name in ('BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4', 'METEOR', 'ROUGE-L', 'CIDEr')})


def test_reports_are_written_for_both_losses_end_to_end(tmp_path):
    pytest.importorskip('matplotlib')
    dataset = tiny_dataset(tmp_path)
    n_test = 6
    run = build_run(tmp_path, n_test)
    assert read_json(tmp_path / 'run.json')['schema'] == SCHEMA
    assert not reporting.train_complete(tmp_path, run, 'corn')
    with pytest.raises(ValueError, match='incomplete'):
        reporting.offline_summary(tmp_path)
    classes = {}
    for loss in LOSSES:
        train_and_evaluate(tmp_path, run, loss, dataset, tmp_path / 'prepared' / 'pooled.npy', 'cpu', lambda **kw: None, lambda: None)
        assert reporting.train_complete(tmp_path, run, loss)
        classes[loss] = np.load(tmp_path / 'train' / loss / 'official_classes.npy')
    rows = reporting.offline_report(tmp_path)
    assert len(rows) == 4 and {r['split'] for r in rows} == {'val', 'test'}
    for name in ('offline_summary.json', 'offline_summary.csv', 'curves.png', 'pareto.png', 'confusion.png'):
        assert (tmp_path / 'report' / name).stat().st_size > 0
    # selection + benchmark with a fake generator, then scoring with a fake scorer
    selection.build_selection(tmp_path, Reader(n_test), classes, loss_names=LOSSES, fingerprint=run['fingerprint'], expected_count=n_test)
    for loss in LOSSES:
        rows_, order, ks, plan = configuration_plan(tmp_path, run, loss)
        assert (np.asarray(ks) == np.asarray(K_VALUES)[classes[loss]]).all()
        execute_benchmark(tmp_path, run, loss, rows_, None, None, FakeCache(), plan, order, ks, generate_fn=fake_generate, attempt='a1')
    results = reporting.score_benchmark(tmp_path, scorer=fake_scorer)
    assert [r['configuration'] for r in results] == list(LOSSES)
    for r, loss in zip(results, LOSSES):
        assert r['mean_k'] == float(np.mean(np.asarray(K_VALUES)[classes[loss]])) and r['questions'] == n_test
        assert 0 < r['flops']['ratio_to_base'] < 1.2 and r['BLEU-1'] == float(n_test) and r['generated_tokens'] == 3 * n_test
        assert sum(r['k_histogram'].values()) == n_test
    scores = read_json(tmp_path / 'report' / 'benchmark_scores.json')
    assert set(scores['by_k']) == set(LOSSES) and (tmp_path / 'report' / 'benchmark_summary.csv').exists()
    # metrics are cached; a second call must not call the scorer again
    reporting.score_benchmark(tmp_path, scorer=lambda *a, **k: (_ for _ in ()).throw(AssertionError('rescored')))
    reporting.figures_benchmark(tmp_path)
    assert (tmp_path / 'report' / 'k_histogram.png').stat().st_size > 0
    baseline = tmp_path / 'baseline.json'
    baseline.write_text(json.dumps(dict(results=[dict(configuration='top_k_64', **{'BLEU-1': .5})])))
    table = reporting.attach_baselines(tmp_path, baseline)
    assert [r['source'] for r in table] == ['baseline'] + ['router'] * 2


def _export_and_rows():
    fields = dict(question='q', answer='a', camera_paths={'Front': 'f'}, input_ids=[1, 2], image_positions=[0], feature_key='k', prompt_length=2,
                  query_position=1, query_id=2, query_token='x', image_token_id=9)
    samples = [dict(fields, sample_id=f'test-{i}', eval_id=i, row_index=i, feature_index=i) for i in range(3)]
    rows = [dict(s, feature_index=100 + i) for i, s in enumerate(samples)]          # the mounted all-splits cache indexes differently
    return rows, samples


def test_export_alignment_ignores_only_the_cache_position():
    rows, samples = _export_and_rows()
    prepare.align_export_rows(rows, samples, same_cache=False)
    assert [r['feature_index'] for r in rows] == [100, 101, 102]                      # our rows keep the mounted cache's index
    with pytest.raises(ValueError, match='mapping differs'):
        prepare.align_export_rows(rows, samples, same_cache=True)                     # identical cache: positions must match too
    prepare.align_export_rows(samples, samples, same_cache=True)
    for field, value in (('feature_key', 'other'), ('question', 'x'), ('input_ids', [1, 3]), ('sample_id', 'zzz')):
        bad = [dict(r) for r in rows]
        bad[1][field] = value
        with pytest.raises(ValueError, match='mapping differs'):
            prepare.align_export_rows(bad, samples, same_cache=False)
    with pytest.raises(ValueError, match='count'):
        prepare.align_export_rows(rows[:2], samples, same_cache=False)


def test_export_alignment_error_names_the_differing_fields():
    rows, samples = _export_and_rows()
    rows[1]['question'] = 'changed'
    with pytest.raises(ValueError, match=r"differing fields: \['question'\]"):
        prepare.align_export_rows(rows, samples, same_cache=False)
