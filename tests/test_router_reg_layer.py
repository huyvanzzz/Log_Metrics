import ast
import json
from pathlib import Path
import numpy as np
import pytest
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json
from internvl_router import config as base_config
from internvl_router import selection
from internvl_router.config import K_VALUES
from internvl_router_reg import layer, runtime
from internvl_router_reg.config import LOSSES
from internvl_router_reg.layer import LAYER, LayerReader, check_label_ranking, prepare_layer_prompt
from internvl_router_reg.state import read_reg_run
from test_router_reg_pipeline import N_TEST, trained_root

N = 7


class FakeExport:
    """Stands in for the strictly validated 24-layer last-prompt-query export (open_export is replaced; its own tests are elsewhere)."""

    def __init__(self, n=N, seed=0):
        g = np.random.default_rng(seed)
        raw = g.random((n, 24, 1536)).astype(np.float32)
        self.array = raw / raw.sum(-1, keepdims=True)                      # probabilities over the 1536 visual tokens, per layer
        self.samples = [dict(sample_id=f'test-{i}', eval_id=i, row_index=i, feature_index=i) for i in range(n)]
        self.metadata = dict(layer_ids=list(range(24)), measurement=dict(mapping=identity(self.samples), cache='c',
                                                                          policy=dict(attention='post_rope_qk_fp32_all_valid_causal_keys_softmax')))
        self.manifest = dict(fingerprint='export-fp', complete=True, shape=[n, 24, 1536], files={})


@pytest.fixture
def export(tmp_path, monkeypatch):
    fake = FakeExport()
    folder = tmp_path / 'export'
    folder.mkdir()
    atomic_json(folder / 'manifest.json', fake.manifest)
    calls = []

    def fake_open(path, *, expected_count):
        calls.append(expected_count)
        return fake

    monkeypatch.setattr('internvl_topk_benchmark.data.find_export', lambda path='': Path(path).resolve())
    monkeypatch.setattr('internvl_topk_benchmark.data.open_export', fake_open)
    fake.folder, fake.calls = folder, calls
    return fake


def build(tmp_path, export, **kw):
    return prepare_layer_prompt(export.folder, tmp_path / 'prompt', expected_count=N, **kw)


# ---- the ranking source -----------------------------------------------------------------------------------------------------

def test_layer_17_slice_is_stored_verbatim_with_a_receipt(tmp_path, export):
    root = build(tmp_path, export)
    stored = np.load(root / 'attention.npy')
    assert stored.dtype == np.float32 and stored.shape == (N, 1536) and np.array_equal(stored, export.array[:, 17, :])
    assert not np.array_equal(stored, export.array[:, 16, :]) and not np.array_equal(stored, export.array[:, 18, :])
    reader = LayerReader(root)
    assert reader.metadata['layer'] == LAYER == 17 and reader.metadata['query'] == layer.QUERY and reader.metadata['source_manifest'] == export.manifest
    assert reader.manifest['fingerprint'] == identity(reader.metadata) and len(reader.samples) == N
    assert reader.manifest['files']['attention.npy'] == digest(root / 'attention.npy') and export.calls == [N]
    assert np.array_equal(reader.lookup('test-3'), export.array[3, 17, :]) and not list(root.glob('*.tmp')) and not list(root.glob('tmp*.npy'))


def test_the_ranking_is_not_the_24_layer_sum(tmp_path, export):
    reader = LayerReader(build(tmp_path, export))
    by_layer = np.argsort(-np.asarray(reader.array), axis=1, kind='stable')
    by_sum = np.argsort(-export.array.sum(1), axis=1, kind='stable')
    assert not np.array_equal(by_layer[:, :64], by_sum[:, :64])


def test_modes_idempotence_and_source_identity(tmp_path, export):
    with pytest.raises(ValueError, match='requires a complete'):
        build(tmp_path, export, mode='report')
    root = build(tmp_path, export)
    assert build(tmp_path, export) == root and export.calls == [N]               # completed: reused without reading the export again
    with pytest.raises(FileExistsError):
        build(tmp_path, export, mode='measure')
    with pytest.raises(ValueError, match='Unknown'):
        build(tmp_path, export, mode='bogus')
    other = tmp_path / 'other_export'
    other.mkdir()
    atomic_json(other / 'manifest.json', dict(export.manifest, fingerprint='another'))
    with pytest.raises(ValueError, match='differs from the completed'):
        prepare_layer_prompt(other, tmp_path / 'prompt', expected_count=N)
    assert build(tmp_path, export, mode='report') == root


def test_reader_detects_tampering_wrong_layer_and_foreign_folders(tmp_path, export):
    root = build(tmp_path, export)
    with pytest.raises(ValueError, match='mismatch'):
        LayerReader(root, layer=16)
    manifest = read_json(root / 'manifest.json')
    atomic_json(root / 'manifest.json', dict(manifest, schema='internvl-sum24-prompt-v1'))      # a 24-layer-sum folder is refused
    with pytest.raises(ValueError, match='Not a complete'):
        LayerReader(root)
    atomic_json(root / 'manifest.json', manifest)
    with (root / 'attention.npy').open('r+b') as stream:
        stream.seek(-1, 2)
        stream.write(b'\x07')
    with pytest.raises(ValueError, match='checksum'):
        LayerReader(root)


def test_invalid_attention_is_rejected_and_leaves_no_partial_file(tmp_path, export):
    export.array[2, 17, :] *= 3.0                                                # a row whose mass exceeds 1
    with pytest.raises(ValueError, match='probabilities'):
        build(tmp_path, export)
    root = tmp_path / 'prompt'
    assert not (root / 'attention.npy').exists() and not (root / 'manifest.json').exists() and not list(root.glob('tmp*.npy'))


def test_layer_must_exist_in_the_export(tmp_path, export):
    export.metadata['layer_ids'] = list(range(10))
    with pytest.raises(ValueError, match='not in the export'):
        build(tmp_path, export)


# ---- selection from this ranking --------------------------------------------------------------------------------------------

def test_selection_is_the_stable_descending_layer_order_with_nested_prefixes(tmp_path, export):
    export.array[0, 17, :] = 1.0 / 1536                                          # exact ties: the source order must be kept
    reader = LayerReader(build(tmp_path, export))
    classes = {loss: np.arange(N) % 7 for loss in LOSSES}
    receipt = selection.build_selection(tmp_path, reader, classes, loss_names=LOSSES, fingerprint='fp', expected_count=N)
    order = np.load(tmp_path / 'selection' / 'order.npy')
    assert order.dtype == np.uint16 and order.shape == (N, 1536)
    assert np.array_equal(order[0], np.arange(1536))
    for i in range(1, N):
        assert np.array_equal(order[i], np.argsort(-export.array[i, 17, :], kind='stable'))
    for k_small, k_big in zip(K_VALUES, K_VALUES[1:]):
        assert (set(order[1, :k_small].tolist()) <= set(order[1, :k_big].tolist()))
    for k in (8, 64, 512):
        assert np.array_equal(selection.row_selection(order[3], k), layer.topk_indices(export.array[3:4, 17, :], k)[0])
    assert receipt['policy']['prompt_fingerprint'] == reader.manifest['fingerprint'] and receipt['policy']['losses'] == list(LOSSES)


def test_finalize_train_writes_the_layer_17_selection_for_both_regressors(tmp_path, export, monkeypatch):
    run = trained_root(tmp_path)
    small = FakeExport(n=N_TEST, seed=5)
    atomic_json(export.folder / 'manifest.json', small.manifest)
    monkeypatch.setattr('internvl_topk_benchmark.data.open_export', lambda path, *, expected_count: small)
    prepare_layer_prompt(export.folder, tmp_path / 'prompt', expected_count=N_TEST)
    monkeypatch.setattr(base_config, 'TEST_COUNT', N_TEST)
    receipt = runtime.finalize_train(tmp_path)
    order = np.load(tmp_path / 'selection' / 'order.npy')
    assert order.shape == (N_TEST, 1536) and np.array_equal(order[2], np.argsort(-small.array[2, 17, :], kind='stable'))
    assert receipt['policy']['fingerprint'] == run['fingerprint'] and receipt['policy']['losses'] == list(LOSSES)
    for loss in LOSSES:
        classes = np.load(tmp_path / 'train' / f'{loss}_pool2' / 'official_classes.npy')
        assert np.array_equal(np.load(tmp_path / 'selection' / f'k_{loss}.npy'), np.asarray(K_VALUES)[classes])
    assert runtime.finalize_train(tmp_path) == receipt                            # idempotent


# ---- label manifest guard ---------------------------------------------------------------------------------------------------

def test_label_manifest_must_be_a_layer_17_last_query_set():
    good = dict(policy=dict(target_layers=[17], target_schema='internvl-router-last-single-layer-v1'))
    check_label_ranking(good)
    for bad in (dict(policy=dict(target_layers=[16], target_schema=good['policy']['target_schema'])),
                dict(policy=dict(target_layers=[17, 18], target_schema=good['policy']['target_schema'])),
                dict(policy=dict(target_layers=[17], target_schema='other')), dict(policy={}), {}):
        with pytest.raises(ValueError, match='layer-17'):
            check_label_ranking(bad)


@pytest.mark.skipif(not Path('router/manifest.json').exists(), reason='label manifest not in this checkout')
def test_shipped_label_manifest_is_the_layer_17_set():
    check_label_ranking(json.loads(Path('router/manifest.json').read_text(encoding='utf-8')))


# ---- prepare is the shared one with only the ranking changed ----------------------------------------------------------------

REPLACEMENTS = [
    ("    from .stage import ensure_idle\n", "    from internvl_router.stage import ensure_idle\n"),
    ("""    # 1. Sum24 ranking input (also provides the producer measurement every other identity is checked against).
    from internvl_sum24.data import SumReader, prepare_prompt
    prepare_prompt(prompt_attention_input, root / 'prompt', mode='auto')
    reader = SumReader(root / 'prompt')
""", """    # 1. Layer-17 last-query ranking input (also provides the producer measurement every other identity is checked against).
    prepare_layer_prompt(prompt_attention_input, root / 'prompt', mode='auto')
    reader = LayerReader(root / 'prompt')
"""),
    ("    check_label_source(manifest, measurement)\n", "    check_label_source(manifest, measurement)\n    check_label_ranking(manifest)\n"),
    ("                                                           selection='stable_global_prefix_v1')) for l in LOSSES}),\n",
     "                                                           selection=SELECTION)) for l in LOSSES}),\n"),
]


def function_text(path):
    text = Path(path).read_text(encoding='utf-8')
    start = text.index('def prepare(output, *, router_nll')
    end = text.find('\ndef ', start + 10)
    return text[start:end if end != -1 else len(text)].rstrip() + '\n'


def test_prepare_is_the_shared_prepare_with_only_the_ranking_replaced():
    expected = function_text('internvl_router/prepare.py')
    for old, new in REPLACEMENTS:
        assert expected.count(old) == 1, 'shared prepare changed; review internvl_router_reg/prepare.py: ' + old[:50]
        expected = expected.replace(old, new)
    assert function_text('internvl_router_reg/prepare.py') == expected


def test_prepare_wires_only_regression_identities():
    import internvl_router_reg.prepare as module
    assert module.LOSSES == LOSSES and module.SELECTION == layer.SELECTION and module.LayerReader is LayerReader
    assert module.check_label_source.__module__ == 'internvl_router.prepare' and module.read_run.__module__ == 'internvl_router.state'


def test_no_24_layer_sum_ranking_anywhere_in_the_package():
    for file in Path('internvl_router_reg').glob('*.py'):
        text = file.read_text(encoding='utf-8')
        for token in ('SumReader', 'prepare_prompt', 'sum_layers', 'internvl_sum24.data', "selection='stable_global_prefix_v1'"):
            assert token not in text, (file.name, token)
        ast.parse(text)


# ---- runtime.prepare identity -----------------------------------------------------------------------------------------------

def stub_base_prepare(calls):
    def fake(output, **options):
        calls.append(options)
        root = Path(output)
        root.mkdir(parents=True, exist_ok=True)
        atomic_jsonl(root / 'inputs.jsonl', [dict(sample_id='test-0')])
        run = dict(schema=base_config.SCHEMA, policy=dict(recipe=dict(epochs=5, batch_size=64), bench_batch=8, test_count=16817, cells=64,
                                                          pool=2),
                   source=dict(measurement=dict(cache='c'), prompt='layer-fp'), identities=dict(dataset='ds'),
                   files={'inputs.jsonl': digest(root / 'inputs.jsonl')})
        run['fingerprint'] = identity(run)
        atomic_json(root / 'run.json', run)
        return root / 'run.json'
    return fake


def test_runtime_prepare_writes_a_layer_17_regression_run(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runtime.reg_prepare, 'prepare', stub_base_prepare(calls))
    with pytest.raises(ValueError, match='TARGET_MEAN_K'):
        runtime.prepare(tmp_path, target_mean_k=7)
    assert calls == []                                                            # validated before any work
    path = runtime.prepare(tmp_path, target_mean_k=64, router_nll='x', tau=0.95)
    assert path.name == 'reg_run.json' and calls == [dict(router_nll='x', tau=0.95)]       # options pass through; target does not
    run = read_reg_run(tmp_path)
    assert run['policy']['target_mean_k'] == 64.0 and run['policy']['losses'] == ['soft_bce', 'mse']
    assert run['policy']['ranking'] == dict(layer=17, query=layer.QUERY, method=layer.SELECTION)
    assert set(run['identities']['benchmark']) == {'soft_bce', 'mse'} and set(run['identities']['train']) == {'soft_bce_pool2', 'mse_pool2'}
    assert run['policy']['weight_alpha'] == 0.0 and run['policy']['pools'] == [2] and run['policy']['micro_batch'] == {'2': 64}
    assert not any(name in json.dumps(run) for name in ('corn', 'ordinal'))
    assert runtime.prepare(tmp_path, target_mean_k=64) == path                    # same inputs: identical run, nothing rewritten
    with pytest.raises(ValueError, match='identity changed'):
        runtime.prepare(tmp_path, target_mean_k=96)
