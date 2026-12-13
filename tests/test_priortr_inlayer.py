"""CPU-only tests for the isolated internvl_priortr_inlayer package."""
import pytest

from internvl_priortr_inlayer.config import (
    METRICS,
    build_dual_schedule,
    config_name,
    validate_options,
)


def test_validate_options_enforces_inlayer_bounds():
    assert validate_options([0, 10, 22], 64, 8) == ([0, 10, 22], 64, 8)
    for bad in ([], [23], [24], [-1], [2, 2], [True], ['10']):
        with pytest.raises(ValueError):
            validate_options(bad, 64, 8)
    for bad_k in (0, 1537, 64.0, True):
        with pytest.raises(ValueError):
            validate_options([2], bad_k, 8)
    with pytest.raises(ValueError):
        validate_options([2], 64, 0)
    assert config_name('priortr_s', 10, 64) == 'priortr_s_layer_10_top_0064'
    assert config_name('posterior_p', 2, 32) == 'posterior_p_layer_02_top_0032'


def test_build_dual_schedule_assigns_full_layers_per_metric():
    sched = build_dual_schedule({'priortr_s': [2, 10, 16], 'posterior_p': [2, 10, 16]})
    assert sched['mode'] == 'dual_metric_inlayer'
    assert sched['assignments'] == [
        {'rank': 0, 'metric': 'priortr_s', 'layers': [2, 10, 16]},
        {'rank': 1, 'metric': 'posterior_p', 'layers': [2, 10, 16]},
    ]
    # Single metric remaining on resume still preserves metric ownership
    partial = build_dual_schedule({'priortr_s': [], 'posterior_p': [16]})
    assert partial['assignments'] == [{'rank': 1, 'metric': 'posterior_p', 'layers': [16]}]
    assert build_dual_schedule({'priortr_s': [], 'posterior_p': []}) == {'mode': 'empty', 'assignments': []}
    assert METRICS == ('priortr_s', 'posterior_p')


import zipfile
from pathlib import Path
import numpy as np
from internvl_benchmark.store import atomic_json, digest, read_json
from internvl_priortr_inlayer import data as inlayer_data
from internvl_priortr_inlayer.config import LAYERS, VISUAL


def _make_dual_export(folder, count=6, seed=5):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    s_arr = rng.normal(0, 1, size=(count, LAYERS, VISUAL)).astype(np.float16)
    p_arr = rng.uniform(0.001, 1.0, size=(count, LAYERS, VISUAL)).astype(np.float16)
    np.save(folder / 'priortr_s.npy', s_arr)
    np.save(folder / 'posterior_p.npy', p_arr)
    manifest = dict(
        schema='internvl-priortr-scores-v1',
        fingerprint='fp-dual',
        count=count,
        shape=[count, LAYERS, VISUAL],
        dtype='float16',
        eps=1e-10,
        files={'priortr_s': 'priortr_s.npy', 'posterior_p': 'posterior_p.npy'},
        sha256={
            'export/priortr_s.npy': digest(folder / 'priortr_s.npy'),
            'export/posterior_p.npy': digest(folder / 'posterior_p.npy'),
        },
        sample_ids=[f's-{i}' for i in range(count)],
        metadata=dict(measurement=dict(model=dict(base={'model_id': 'b'}, adapter=None)), source_provenance={}),
    )
    atomic_json(folder / 'manifest.json', manifest)
    return s_arr, p_arr


def test_open_dual_exports_and_metric_selections_from_folder_and_zip(tmp_path):
    s_arr, p_arr = _make_dual_export(tmp_path / 'raw' / 'export', count=6)
    exports = inlayer_data.open_dual_exports(str(tmp_path / 'raw'), expected_count=6)
    assert set(exports) == {'priortr_s', 'posterior_p'}
    np.testing.assert_array_equal(np.asarray(exports['priortr_s'].array), s_arr)
    np.testing.assert_array_equal(np.asarray(exports['posterior_p'].array), p_arr)

    out = tmp_path / 'out'
    for m in ('priortr_s', 'posterior_p'):
        inlayer_data.save_metric_selection(out, exports[m], 10, 4)
        sel = inlayer_data.read_metric_selection(out, m, 10, 6, 4)
        assert sel.shape == (6, 4) and sel.dtype == np.uint16
    assert (out / 'configs' / 'priortr_s_layer_10_top_0004' / 'selection.npy').is_file()
    assert (out / 'configs' / 'posterior_p_layer_10_top_0004' / 'selection.npy').is_file()

    # Also test reading both metrics from priortr_exports.zip
    zpath = tmp_path / 'priortr_exports.zip'
    with zipfile.ZipFile(zpath, 'w') as zf:
        for fn in ('priortr_s.npy', 'posterior_p.npy', 'manifest.json'):
            zf.write(tmp_path / 'raw' / 'export' / fn, f'export/{fn}')
    zexports = inlayer_data.open_dual_exports(str(zpath), expected_count=6, extract_root=tmp_path / 'cache')
    assert set(zexports) == {'priortr_s', 'posterior_p'}


from internvl_priortr_inlayer.state import BatchStore, initialize, read_run


def test_batch_store_isolates_priortr_s_and_posterior_p(tmp_path):
    exports = inlayer_data.open_dual_exports(str(_make_dual_export_dir(tmp_path, 4)), expected_count=4)
    out = tmp_path / 'out'
    rows = [dict(sample_id=f's-{i}', eval_id=i, question=f'q{i}', answer=f'a{i}', feature_index=0,
                 input_ids=[1, 2, 3], image_positions=[0]) for i in range(4)]
    run = initialize(out, dict(count=4, k=4, batch_size=2, execution={'v': 1}), rows, [10], 'measure')
    assert read_run(out)['fingerprint'] == run['fingerprint']
    for m in ('priortr_s', 'posterior_p'):
        inlayer_data.save_metric_selection(out, exports[m], 10, 4)
        st = BatchStore(out, run, m, 10)
        for start in st.all_starts():
            recs = [dict(sample_id=r['sample_id'], eval_id=r['eval_id'], question=r['question'],
                         reference=r['answer'], prediction=f'{m}:{r["eval_id"]}', generated_ids=[5],
                         generated_length=1, stop_reason='eos') for r in rows[start:start + 2]]
            st.commit(start, recs, dict(attempt='a1', seconds=0.1))
        assert [r['prediction'] for r in st.complete_rows()] == [f'{m}:{i}' for i in range(4)]


def _make_dual_export_dir(tmp_path, count):
    d = tmp_path / 'dual_exp'
    _make_dual_export(d, count=count)
    return d


from internvl_priortr_inlayer import reporting, runtime, worker


def test_dual_metric_end_to_end_with_resume_and_side_by_side_report(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, 'ensure_idle', lambda root: None)
    exp_dir = _make_dual_export_dir(tmp_path, 4)
    exports = inlayer_data.open_dual_exports(str(exp_dir), expected_count=4)
    out = tmp_path / 'out'
    rows = [dict(sample_id=f's-{i}', eval_id=i, question=f'q{i}', answer=f'a{i}', feature_index=0,
                 input_ids=[1, 2, 3], image_positions=[0]) for i in range(4)]
    run = initialize(out, dict(count=4, k=4, batch_size=2, execution={'v': 1}), rows, [2, 10], 'measure')
    atomic_json(out / 'requested.json', dict(layers=[2, 10], metrics=['priortr_s', 'posterior_p'], mode='measure'))
    for m in ('priortr_s', 'posterior_p'):
        for l in (2, 10):
            inlayer_data.save_metric_selection(out, exports[m], l, 4)

    cache = {0: np.zeros((6, 256, 2048), dtype=np.float16)}
    calls = []
    fail_once = True

    def fake_gen(model, tok, batch, feats):
        nonlocal fail_once
        if fail_once and batch[0]['eval_id'] == 2:
            fail_once = False
            raise RuntimeError('simulated interruption')
        calls.append([r['eval_id'] for r in batch])
        return [dict(prediction=f'a{r["eval_id"]}', generated_ids=[5], generated_length=1, stop_reason='eos') for r in batch]

    # Interrupt layer 2 on GPU 0 after committing batch 0, then resume and verify batch 0 is skipped
    with pytest.raises(RuntimeError, match='simulated interruption'):
        worker.execute_layer(out, run, 'priortr_s', 2, rows, None, None, cache, 'att0', rank=0, generate_fn=fake_gen)
    assert calls == [[0, 1]]
    calls.clear()

    # Simulate GPU 0 (priortr_s) and GPU 1 (posterior_p) running both layers 2 and 10
    for rank, m in enumerate(('priortr_s', 'posterior_p')):
        for l in (2, 10):
            worker.execute_layer(out, run, m, l, rows, None, None, cache, 'att1', rank=rank, generate_fn=fake_gen)
            atomic_json(out / 'attempts' / 'att1' / f'timing{rank}_{m}_{l}.json',
                        dict(metric=m, layer=l, rank=rank, seconds=2.0 + rank, peak_vram_bytes=100))

    assert calls[0] == [2, 3]
    assert runtime.resolve_mode(out, 'auto', [2, 10], 4, 2) == 'report'

    # Stale active.json from an earlier failed attempt is overwritten on empty schedule; wait_workers is a clean no-op
    atomic_json(out / 'active.json', dict(id='stale-att', mode='dual_metric_inlayer',
                                          assignments=[{'rank': 0, 'metric': 'priortr_s', 'layers': [2]}],
                                          layers=[2, 10]))
    monkeypatch.setattr(runtime, 'assert_execution', lambda r: None)
    empty = runtime.launch_workers(out / 'run.json')
    assert empty == dict(id=None, mode='empty', assignments=[], layers=[2, 10])
    assert read_json(out / 'active.json') == empty
    assert runtime.wait_workers(out / 'run.json') is None

    def fake_scorer(preds, expected_count):
        assert len(preds) == expected_count
        return dict(metrics=dict(BLEU4=0.5, ROUGE_L=0.6, CIDEr=0.7, METEOR=0.4))

    summary = reporting.score_results(out / 'run.json', layers=[2, 10], scorer=fake_scorer)
    assert [(r['layer'], r['prune_before'], r['score_metric']) for r in summary['results']] == [
        (2, 3, 'priortr_s'),
        (2, 3, 'posterior_p'),
        (10, 11, 'priortr_s'),
        (10, 11, 'posterior_p'),
    ]
    archive = reporting.bundle_results(out / 'run.json')
    assert archive.is_file()
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
    assert 'configs/priortr_s_layer_10_top_0004/predictions.jsonl' in names
    assert 'configs/posterior_p_layer_10_top_0004/predictions.jsonl' in names
    assert not any('/batches/' in n for n in names)


import ast
import json


def test_inlayer_notebook_json_and_wiring():
    nb = json.loads(Path('notebooks/kaggle_internvl_priortr_inlayer_benchmark.ipynb').read_text(encoding='utf-8'))
    code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(code_cells) == 8
    for cell in code_cells:
        ast.parse(''.join(cell['source']))
    text = '\n'.join(''.join(c['source']) for c in code_cells)
    for token in (
        'internvl_priortr_inlayer',
        'internvl_online_pruning',
        'SCORE_INPUT',
        'LAYER_IDS = []',
        'TOP_K = 64',
        'prepare_run',
        'launch_workers',
        'wait_workers',
        'finalize_results',
        'score_results',
        'bundle_results',
    ):
        assert token in text

