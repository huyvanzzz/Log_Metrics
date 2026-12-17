"""Unit tests for internvl_map_qcts (Tasks 1 & 2: QCTS core and Diversity)."""

from __future__ import annotations

import numpy as np
import pytest

from internvl_map_qcts.diversity import select_diversity_all, select_diversity_single
from internvl_map_qcts.qcts import (
    CONFIG_NAMES,
    COORD_RE,
    DEFAULT_REFERENCE_QUESTION,
    LAYERS,
    VISUAL,
    js_divergence_layers,
    l1_normalize,
    select_qcts_layers_and_top_k,
)


def test_qcts_constants():
    assert VISUAL == 1536
    assert LAYERS == 24
    assert DEFAULT_REFERENCE_QUESTION == 'What is shown in these images?'
    assert CONFIG_NAMES == ('QCTS_top64', 'QCTS_div64')
    assert COORD_RE.search('<c1,CAM_FRONT,100.0,200.0> status?')
    assert not COORD_RE.search('Please describe the current scene.')


def test_l1_normalize_validates_and_normalizes():
    arr = np.array([[2.0, 6.0, 2.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    normed = l1_normalize(arr)
    assert normed.dtype == np.float32
    assert np.allclose(normed[0], [0.2, 0.6, 0.2], atol=1e-6)
    assert np.allclose(normed[1], [1.0 / 3.0] * 3, atol=1e-6)
    assert np.allclose(normed.sum(axis=-1), 1.0, atol=1e-6)

    with pytest.raises(ValueError):
        l1_normalize(np.array([1.0, -0.1, 0.5], dtype=np.float32))
    with pytest.raises(ValueError):
        l1_normalize(np.array([1.0, np.nan, 0.5], dtype=np.float32))
    with pytest.raises(ValueError):
        l1_normalize(np.array([1.0, np.inf, 0.5], dtype=np.float32))


def test_js_divergence_layers_properties():
    p = np.array(
        [[[1.0, 0.0, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25]]],
        dtype=np.float32,
    )
    q = np.array(
        [[[0.0, 1.0, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25]]],
        dtype=np.float32,
    )
    js = js_divergence_layers(p, q)
    assert js.dtype == np.float64
    assert js.shape == (1, 2)
    # Disjoint distributions have JS = ln(2); identical distributions have JS = 0
    assert np.isclose(js[0, 0], np.log(2.0), atol=1e-12)
    assert np.isclose(js[0, 1], 0.0, atol=1e-12)
    # Symmetry
    assert np.allclose(js, js_divergence_layers(q, p), atol=1e-12)


def test_qcts_selects_highest_js_layer_and_sorts_top_k_ascending():
    n, layers, visual = 3, 24, 1536
    ref = np.full((2, layers, visual), 1.0 / visual, dtype=np.float32)
    orig = np.full((n, layers, visual), 1.0 / visual, dtype=np.float32)
    # Sample 0 peaks at layer 16 on tokens [500, 12, 999, 3]
    orig[0, 16, [500, 12, 999, 3]] = [0.40, 0.30, 0.20, 0.05]
    # Sample 1 peaks at layer 12 on tokens [100, 200, 300, 400]
    orig[1, 12, [100, 200, 300, 400]] = [0.50, 0.25, 0.15, 0.05]
    # Sample 2 peaks at layer 18 on tokens [1535, 15, 0, 255]
    orig[2, 18, [1535, 15, 0, 255]] = [0.45, 0.30, 0.15, 0.05]

    fidx = np.array([0, 1, 0], dtype=np.int64)
    qs = [
        '<c1,CAM_FRONT,100.0,200.0> status?',
        'Please describe the current scene.',
        'Any pedestrians?',
    ]
    l_star, p_star, sel, stats = select_qcts_layers_and_top_k(
        orig, ref, fidx, k=4, questions=qs, block_size=2
    )
    assert l_star.dtype == np.int32
    assert p_star.dtype == np.float32
    assert sel.dtype == np.uint16
    assert l_star.tolist() == [16, 12, 18]
    assert sel[0].tolist() == [3, 12, 500, 999]
    assert sel[1].tolist() == [100, 200, 300, 400]
    assert sel[2].tolist() == [0, 15, 255, 1535]
    assert np.allclose(p_star.sum(axis=-1), 1.0, atol=1e-5)

    assert stats['count'] == 3
    assert stats['k'] == 4
    assert len(stats['layer_histogram']) == 24
    assert stats['layer_histogram']['16'] == 1
    assert stats['layer_histogram']['12'] == 1
    assert stats['layer_histogram']['18'] == 1
    assert stats['with_coords_histogram']['16'] == 1
    assert stats['no_cam_tag_histogram']['12'] == 1
    assert stats['no_cam_tag_histogram']['18'] == 1
    assert np.isclose(stats['with_coords_mean_l_star'], 16.0)
    assert np.isclose(stats['no_cam_tag_mean_l_star'], 15.0)
    assert stats['mean_max_js'] > 0.0


def test_qcts_tie_breaking_picks_first_layer():
    ref = np.full((1, 24, 16), 1.0 / 16, dtype=np.float32)
    orig = np.full((1, 24, 16), 1.0 / 16, dtype=np.float32)
    orig[0, 5, 0] = 0.9
    orig[0, 10, 0] = 0.9
    l_star, _, _, stats = select_qcts_layers_and_top_k(orig, ref, np.array([0]), k=4)
    assert l_star.tolist() == [5]
    assert 'with_coords_histogram' not in stats


def test_diversity_matches_naive_eq4_exactly_and_avoids_duplicates():
    rng = np.random.default_rng(42)
    v = rng.normal(size=(64, 32)).astype(np.float32)
    # Make token 1 a near-duplicate of token 0, while token 2 is orthogonal
    v[1] = v[0] + 1e-4 * rng.normal(size=32).astype(np.float32)
    scores = np.full(64, 1e-3, dtype=np.float32)
    scores[0] = 0.50
    scores[1] = 0.49  # high score but redundant with token 0
    scores[2] = 0.20  # orthogonal to token 0
    scores /= scores.sum()

    # With k0=1, k=4: token 0 is seed; token 1 has ~0 residual so token 2 must beat token 1
    sel_fast = select_diversity_single(scores, v, k=4, k0=1)
    assert sel_fast.dtype == np.uint16
    assert 0 in sel_fast.tolist() and 2 in sel_fast.tolist() and 1 not in sel_fast.tolist()

    # Exact parity against naive Eq. (4) using full QR at each step for k0=4, k=8
    sel_fast2 = select_diversity_single(scores, v, k=8, k0=4)
    order = np.argsort(-scores, kind='stable')
    chosen = order[:4].tolist()
    chosen_set = set(chosen)
    while len(chosen) < 8:
        q_mat, _ = np.linalg.qr(v[chosen].T, mode='reduced')
        proj = (v @ q_mat) @ q_mat.T
        res = np.linalg.norm(v - proj, axis=1)
        cand = scores * res
        for idx in chosen_set:
            cand[idx] = -1.0
        nxt = int(np.argmax(cand))
        chosen.append(nxt)
        chosen_set.add(nxt)
    assert sel_fast2.tolist() == sorted(chosen)


def test_diversity_preserves_raw_norms_and_k0_equals_k_and_rank_deficient():
    # Token 1 has 10x larger norm than token 2 (both orthogonal to token 0) -> must pick token 1
    v = np.zeros((8, 4), dtype=np.float32)
    v[0] = [1.0, 0.0, 0.0, 0.0]
    v[1] = [0.0, 10.0, 0.0, 0.0]
    v[2] = [0.0, 0.0, 1.0, 0.0]
    scores = np.array([0.5, 0.1, 0.1, 0.01, 0.01, 0.01, 0.01, 0.01], dtype=np.float32)

    sel = select_diversity_single(scores, v, k=2, k0=1)
    assert sel.tolist() == [0, 1]

    # k0 == k edge case returns top-k sorted ascending
    sel_eq = select_diversity_single(scores, v, k=3, k0=3)
    assert sel_eq.dtype == np.uint16
    assert sel_eq.tolist() == [0, 1, 2]

    # Rank-deficient seed matrix (identical rows in R0) must not produce NaNs
    v_dup = np.zeros((8, 4), dtype=np.float32)
    v_dup[0] = [1.0, 0.0, 0.0, 0.0]
    v_dup[1] = [1.0, 0.0, 0.0, 0.0]
    v_dup[2] = [0.0, 1.0, 0.0, 0.0]
    sel_rank = select_diversity_single(scores, v_dup, k=4, k0=2)
    assert len(sel_rank) == 4
    assert len(set(sel_rank.tolist())) == 4
    assert 2 in sel_rank.tolist()


def test_select_diversity_all_groups_by_frame_and_reads_once():
    rng = np.random.default_rng(7)
    n_samples = 6
    visual = 1536
    dim = 16
    p_star = rng.random((n_samples, visual)).astype(np.float32)
    p_star /= p_star.sum(axis=-1, keepdims=True)
    frame_indices = np.array([10, 2, 10, 5, 2, 10], dtype=np.int64)

    class CountingReader:
        def __init__(self):
            self.calls: list[int] = []
            self.data = {
                fid: rng.normal(size=(6, 256, dim)).astype(np.float32)
                for fid in (2, 5, 10)
            }

        def __getitem__(self, fid: int) -> np.ndarray:
            self.calls.append(fid)
            return self.data[fid]

    reader = CountingReader()
    out = select_diversity_all(p_star, frame_indices, reader, k=16, k0=12)

    assert out.shape == (n_samples, 16)
    assert out.dtype == np.uint16
    # Each unique frame read exactly once
    assert sorted(reader.calls) == [2, 5, 10]
    assert len(reader.calls) == 3

    # Every row is strictly increasing and matches single-sample call
    for i in range(n_samples):
        assert np.all(out[i, :-1] < out[i, 1:])
        expected = select_diversity_single(
            p_star[i],
            reader.data[int(frame_indices[i])].reshape(visual, dim),
            k=16,
            k0=12,
        )
        assert np.array_equal(out[i], expected)


def test_extract_reference_attention_deduplicates_frames_and_resumes(tmp_path):
    from internvl_map_qcts.reference import extract_reference_attention

    rows = [
        {'eval_id': i, 'feature_index': i % 3, 'input_ids': [1, 92546, 2], 'image_positions': [1]}
        for i in range(9)
    ]
    calls = []

    def fake_collector(frame_indices_batch, ref_q):
        calls.append((list(frame_indices_batch), ref_q))
        return np.full((len(frame_indices_batch), 24, 1536), 1.0 / 1536, dtype=np.float32)

    arr1, f2s1 = extract_reference_attention(
        tmp_path,
        model_dir='mock',
        cache_receipt={},
        rows=rows,
        reference_question='What is shown in these images?',
        batch_size=2,
        collector_fn=fake_collector,
    )
    assert arr1.shape == (3, 24, 1536)
    assert arr1.dtype == np.float32
    assert f2s1 == {0: 0, 1: 1, 2: 2}
    assert calls == [
        ([0, 1], 'What is shown in these images?'),
        ([2], 'What is shown in these images?'),
    ]
    assert (tmp_path / 'ref_attention.npy').is_file()
    assert (tmp_path / 'ref_meta.json').is_file()

    # Second call with identical metadata must hit cache without calling fake_collector again
    arr2, f2s2 = extract_reference_attention(
        tmp_path,
        model_dir='mock',
        cache_receipt={},
        rows=rows,
        reference_question='What is shown in these images?',
        batch_size=2,
        collector_fn=fake_collector,
    )
    assert len(calls) == 2
    assert np.array_equal(arr1, arr2)
    assert f2s2 == f2s1

    # Changing reference_question invalidates cache and re-runs collector
    arr3, _ = extract_reference_attention(
        tmp_path,
        model_dir='mock',
        cache_receipt={},
        rows=rows,
        reference_question='Describe the scene.',
        batch_size=2,
        collector_fn=fake_collector,
    )
    assert len(calls) == 4
    assert arr3.shape == (3, 24, 1536)


def test_execute_config_four_arg_generate_batch_and_atomic_resume(tmp_path):
    from internvl_benchmark.store import read_jsonl
    from internvl_map_qcts.worker import execute_config

    rows = [
        {
            'sample_id': f'sample-{i}',
            'eval_id': i,
            'feature_index': i % 2,
            'question': f'Question {i}?',
            'answer': f'Answer {i}.',
        }
        for i in range(5)
    ]
    selection = np.arange(5 * 4, dtype=np.uint16).reshape(5, 4)
    reader = {0: np.zeros((6, 256, 8), dtype=np.float16), 1: np.ones((6, 256, 8), dtype=np.float16)}
    calls = []

    def fake_generate(model, tokenizer, batch, projected):
        assert model is None and tokenizer == 'tok'
        assert len(batch) == len(projected)
        calls.append([r['eval_id'] for r in batch])
        for r in batch:
            assert 'selection' in r and len(r['selection']) == 4
        return [{'prediction': f"pred-{r['eval_id']}"} for r in batch]

    processed1 = execute_config(
        tmp_path,
        config_name='QCTS_top64',
        batch_size=2,
        k=4,
        rows=rows,
        selection=selection,
        model=None,
        tokenizer='tok',
        reader=reader,
        attempt='a1',
        rank=0,
        generate_fn=fake_generate,
    )
    assert processed1 == 5
    assert calls == [[0, 1], [2, 3], [4]]

    b0 = read_jsonl(tmp_path / 'configs' / 'QCTS_top64' / 'batches' / 'batch_000000.jsonl')
    assert len(b0) == 2
    assert b0[0]['sample_id'] == 'sample-0'
    assert b0[0]['eval_id'] == 0
    assert b0[0]['question'] == 'Question 0?'
    assert b0[0]['reference'] == 'Answer 0.'
    assert b0[0]['prediction'] == 'pred-0'

    # Resume must skip all completed batches without calling fake_generate again
    processed2 = execute_config(
        tmp_path,
        config_name='QCTS_top64',
        batch_size=2,
        k=4,
        rows=rows,
        selection=selection,
        model=None,
        tokenizer='tok',
        reader=reader,
        attempt='a2',
        rank=0,
        generate_fn=fake_generate,
    )
    assert processed2 == 5
    assert len(calls) == 3


def test_build_report_unpacks_nested_score_rows_and_builds_zip(tmp_path):
    import zipfile

    from internvl_benchmark.store import atomic_json, atomic_jsonl, read_json
    from internvl_map_qcts.runtime import build_report

    atomic_json(
        tmp_path / 'run.json',
        dict(
            schema='internvl-map-qcts-v1',
            configs=['QCTS_top64', 'QCTS_div64'],
            reference_question='What is shown in these images?',
            k=64,
            k0=48,
            batch_size=2,
            count=3,
            run_preflight=True,
        ),
    )
    atomic_json(tmp_path / 'qcts_stats.json', dict(count=3, k=64, k0=48, mean_l_star=15.0))
    atomic_json(tmp_path / 'ref_meta.json', dict(reference_question='What is shown in these images?'))
    atomic_json(tmp_path / 'preflight_rank0_QCTS_top64.json', dict(ok=True))
    atomic_json(tmp_path / 'preflight_rank1_QCTS_div64.json', dict(ok=True))

    for cname in ('QCTS_top64', 'QCTS_div64'):
        bdir = tmp_path / 'configs' / cname / 'batches'
        atomic_jsonl(
            bdir / 'batch_000000.jsonl',
            [
                {'sample_id': 's1', 'eval_id': 1, 'question': 'q1', 'reference': 'r1', 'prediction': 'p1'},
                {'sample_id': 's0', 'eval_id': 0, 'question': 'q0', 'reference': 'r0', 'prediction': 'p0'},
            ],
        )
        atomic_json(bdir / 'batch_000000.timing.json', {'start': 0, 'count': 2, 'elapsed_s': 1.25})
        atomic_jsonl(
            bdir / 'batch_000002.jsonl',
            [
                {'sample_id': 's2', 'eval_id': 2, 'question': 'q2', 'reference': 'r2', 'prediction': 'p2'},
            ],
        )
        atomic_json(bdir / 'batch_000002.timing.json', {'start': 2, 'count': 1, 'elapsed_s': 0.75})

    def nested_score_fn(preds, count):
        assert len(preds) == count == 3
        assert [r['eval_id'] for r in preds] == [0, 1, 2]
        return {
            'count': count,
            'metrics': {
                'Bleu_1': 0.80,
                'Bleu_4': 0.50,
                'METEOR': 0.40,
                'ROUGE_L': 0.60,
                'CIDEr': 2.50,
            },
        }

    report = build_report(tmp_path, score_fn=nested_score_fn)
    summary = read_json(report['summary_json'])
    assert len(summary['results']) == 2
    assert summary['results'][0]['name'] == 'QCTS_top64'
    assert summary['results'][0]['elapsed_s'] == 2.0
    assert summary['results'][0]['CIDEr'] == 2.50
    assert summary['results'][1]['name'] == 'QCTS_div64'
    assert summary['qcts_stats']['mean_l_star'] == 15.0

    with zipfile.ZipFile(report['zip_path'], 'r') as zf:
        names = set(zf.namelist())
    assert {
        'run.json',
        'qcts_stats.json',
        'ref_meta.json',
        'map_qcts_summary.json',
        'map_qcts_summary.csv',
        'configs/QCTS_top64/predictions.jsonl',
        'configs/QCTS_div64/predictions.jsonl',
        'preflight_rank0_QCTS_top64.json',
        'preflight_rank1_QCTS_div64.json',
    }.issubset(names)


def test_map_qcts_notebook_ast_and_tokens():
    import ast
    import json
    from pathlib import Path

    nb_path = Path(__file__).resolve().parent.parent / 'notebooks' / 'kaggle_internvl_map_qcts_benchmark.ipynb'
    assert nb_path.is_file(), f'Missing notebook: {nb_path}'

    nb = json.loads(nb_path.read_text(encoding='utf-8'))
    assert nb.get('nbformat') == 4
    assert nb.get('nbformat_minor') == 5

    code_cells = [c for c in nb.get('cells', []) if c.get('cell_type') == 'code']
    md_cells = [c for c in nb.get('cells', []) if c.get('cell_type') == 'markdown']
    assert len(md_cells) == 1
    assert len(code_cells) == 5

    sources = []
    for idx, cell in enumerate(code_cells):
        src = ''.join(cell.get('source', []))
        ast.parse(src, filename=f'cell_{idx + 1}.py')
        sources.append(src)

    combined = '\n'.join(sources)
    required_tokens = [
        'internvl_map_qcts',
        'prepare_map_qcts_run',
        'run_benchmark',
        "REFERENCE_QUESTION = 'What is shown in these images?'",
        'TOP_K = 64',
        'K0 = 48',
        'RUN_PREFLIGHT = True',
        'openjdk-17-jre-headless',
        'QCTS_top64',
        'QCTS_div64',
        'WITH_COORDS',
        'NO_CAM_TAG',
    ]
    for token in required_tokens:
        assert token in combined, f'Missing required token in notebook: {token}'


