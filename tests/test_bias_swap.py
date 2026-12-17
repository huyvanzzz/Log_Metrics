"""CPU unit tests for isolated paired positional-bias swap (L17_no_bias vs L16_plus_bias)."""
import ast
import json
from pathlib import Path
import zipfile

import numpy as np

from internvl_bias_swap.selection import build_bias_mask, compute_paired_swap_selections


def test_bias_mask_has_exact_102_positions_0_15_and_bottom_row():
    mask = build_bias_mask()
    assert mask.shape == (1536,)
    assert mask.dtype == bool
    assert int(mask.sum()) == 102
    for cam in range(6):
        base = cam * 256
        assert mask[base + 15]  # (0, 15)
        assert not mask[base + 0]  # (0, 0) is NOT in B
        assert mask[base + 240:base + 256].all()  # full row 15
        assert int(mask[base:base + 256].sum()) == 17


def test_paired_swap_skips_rank_65_66_bias_and_injects_top_l17_bias_into_l16():
    k = 8
    mask = build_bias_mask()
    s16 = np.full((2, 1536), 1e-4, dtype=np.float32)
    s17 = np.full((2, 1536), 1e-4, dtype=np.float32)

    # Row 0: L17 Top-8 has 3 bias tokens: 15 (0.9), 255 (0.8), 240 (0.7) + 5 non-bias: 1..5
    # Rank 9 and 10 of L17 are ALSO bias tokens (241=0.55, 242=0.54), followed by non-bias 10, 11, 12
    s17[0, [15, 255, 240]] = [0.9, 0.8, 0.7]
    s17[0, [1, 2, 3, 4, 5]] = [0.65, 0.64, 0.63, 0.62, 0.61]
    s17[0, [241, 242]] = [0.55, 0.54]
    s17[0, [10, 11, 12]] = [0.50, 0.49, 0.48]

    # Row 0: L16 Top-8 has 1 bias token (255=0.85) + 7 non-bias (20..26, where 25, 26 are lowest)
    # Since b_16=1 < m_17=3, d=2: must inject top-2 from R_0 \ S_16 = [15 (0.9), 240 (0.7)],
    # dropping bottom-2 non-bias of L16 (25, 26) and keeping existing bias 255!
    s16[0, 255] = 0.85
    s16[0, [20, 21, 22, 23, 24, 25, 26]] = [0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]

    # Row 1: L16 already has b_16=2 >= m_17=1 -> L16 must remain UNCHANGED
    s17[1, 15] = 0.9
    s17[1, [1, 2, 3, 4, 5, 6, 7, 8]] = [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    s16[1, [15, 255]] = [0.9, 0.8]
    s16[1, [30, 31, 32, 33, 34, 35]] = [0.7, 0.6, 0.5, 0.4, 0.3, 0.2]

    sel17_no, sel16_plus, stats = compute_paired_swap_selections(s16, s17, k=k, bias_mask=mask)

    assert sel17_no[0].tolist() == [1, 2, 3, 4, 5, 10, 11, 12]
    assert not mask[sel17_no[0]].any()
    assert sel16_plus[0].tolist() == [15, 20, 21, 22, 23, 24, 240, 255]
    assert int(mask[sel16_plus[0]].sum()) == 3
    assert sel16_plus[1].tolist() == [15, 30, 31, 32, 33, 34, 35, 255]
    assert stats['pct_l16_already_ge_l17'] == 50.0
    assert stats['mean_bias_injected_into_l16'] == 1.0


def test_execute_config_uses_4arg_generate_batch_and_resumes_atomically(tmp_path):
    from internvl_bias_swap.worker import execute_config

    count, bsz, k = 10, 4, 8
    rows = [
        {'eval_id': i, 'sample_id': f'test-{i}', 'feature_index': 0, 'question': f'Q{i}', 'answer': f'A{i}'}
        for i in range(count)
    ]
    sel = np.tile(np.arange(k, dtype=np.uint16), (count, 1))
    reader = [np.zeros((6, 256, 2048), dtype=np.float16)]
    calls = []

    def fake_gen(model, tokenizer, batch, projected):
        calls.append(len(batch))
        return [
            {'prediction': f"p-{r['eval_id']}-k{len(r['selection'])}", 'generated_ids': [1], 'generated_length': 1, 'stop_reason': 'eos'}
            for r in batch
        ]

    done1 = execute_config(
        tmp_path, config_name='L17_no_bias', batch_size=bsz, k=k, rows=rows, selection=sel,
        model=None, tokenizer=None, reader=reader, attempt='a1', rank=0, generate_fn=fake_gen,
    )
    assert done1 == count
    assert calls == [4, 4, 2]

    done2 = execute_config(
        tmp_path, config_name='L17_no_bias', batch_size=bsz, k=k, rows=rows, selection=sel,
        model=None, tokenizer=None, reader=reader, attempt='a2', rank=0, generate_fn=fake_gen,
    )
    assert done2 == count
    assert calls == [4, 4, 2]


def test_build_report_unpacks_nested_score_rows_and_writes_zip(tmp_path):
    from internvl_benchmark.store import atomic_json
    from internvl_bias_swap.runtime import build_report
    from internvl_bias_swap.worker import execute_config

    count, bsz, k = 8, 4, 8
    rows = [
        {'eval_id': i, 'sample_id': f'test-{i}', 'feature_index': 0, 'question': f'Q{i}', 'answer': f'A{i}'}
        for i in range(count)
    ]
    sel = np.tile(np.arange(k, dtype=np.uint16), (count, 1))
    reader = [np.zeros((6, 256, 2048), dtype=np.float16)]
    atomic_json(
        tmp_path / 'run.json',
        {'schema': 'internvl-bias-swap-v1', 'configs': ['L17_no_bias', 'L16_plus_bias'], 'k': k, 'batch_size': bsz, 'count': count},
    )
    atomic_json(tmp_path / 'swap_stats.json', {'mean_l17_bias_removed': 12.5})

    def fake_gen(model, tokenizer, batch, projected):
        return [{'prediction': f"p-{r['eval_id']}", 'generated_ids': [1], 'generated_length': 1, 'stop_reason': 'eos'} for r in batch]

    for cname in ('L17_no_bias', 'L16_plus_bias'):
        execute_config(
            tmp_path, config_name=cname, batch_size=bsz, k=k, rows=rows, selection=sel,
            model=None, tokenizer=None, reader=reader, attempt='a1', generate_fn=fake_gen,
        )

    def fake_score(preds, expected_count):
        assert len(preds) == expected_count
        return {
            'metrics': {'BLEU-1': 0.62, 'BLEU-2': 0.56, 'BLEU-3': 0.52, 'BLEU-4': 0.49, 'METEOR': 0.35, 'ROUGE-L': 0.74, 'CIDEr': 3.38},
            'diagnostics': {'prediction_count': expected_count},
        }

    rep = build_report(tmp_path, score_fn=fake_score)
    assert len(rep['summary']['results']) == 2
    assert all(r['CIDEr'] == 3.38 and r['BLEU-4'] == 0.49 for r in rep['summary']['results'])
    zp = Path(rep['zip_path'])
    assert zp.is_file()
    with zipfile.ZipFile(zp, 'r') as zf:
        names = set(zf.namelist())
        assert 'bias_swap_summary.json' in names
        assert 'bias_swap_summary.csv' in names
        assert 'swap_stats.json' in names
        assert 'configs/L17_no_bias/predictions.jsonl' in names
        assert 'configs/L16_plus_bias/predictions.jsonl' in names


def test_bias_swap_notebook_ast_and_tokens():
    nb_path = Path(__file__).resolve().parents[1] / 'notebooks' / 'kaggle_internvl_bias_swap_benchmark.ipynb'
    nb = json.loads(nb_path.read_text(encoding='utf-8'))
    codes = [c for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(codes) == 5
    for cell in codes:
        ast.parse(''.join(cell['source']))
    src = '\n'.join(''.join(c['source']) for c in codes)
    assert 'internvl_bias_swap' in src
    assert 'prepare_run' in src
    assert 'run_benchmark' in src
    assert 'RUN_PREFLIGHT = True' in src
    assert 'openjdk-17-jre-headless' in src


def test_compute_priortr_s_last_and_sharded_single_config_pipeline(tmp_path):
    from internvl_benchmark.store import atomic_json
    from internvl_bias_swap.runtime import _split_batch_starts, build_report
    from internvl_bias_swap.selection import compute_priortr_s_last
    from internvl_bias_swap.worker import execute_config

    rng = np.random.default_rng(7)
    q = rng.uniform(1e-4, 1e-2, size=(12, 1536)).astype(np.float32)
    p = rng.uniform(1e-4, 1e-2, size=(12, 1536)).astype(np.float32)
    # Token 42 has much higher P than Q -> must have positive S; token 15 has high Q and low P -> negative S
    p[:, 42] = 0.5
    q[:, 15] = 0.5
    p[:, 15] = 1e-4
    s = compute_priortr_s_last(q, p)
    assert s.shape == (12, 1536) and s.dtype == np.float32
    assert (s[:, 42] > 0).all()
    assert (s[:, 15] < 0).all()

    # Sharded 2-GPU execution for single config L15_priortr_s_plus_bias
    count, bsz, k = 12, 4, 8
    rows = [
        {'eval_id': i, 'sample_id': f'test-{i}', 'feature_index': 0, 'question': f'Q{i}', 'answer': f'A{i}'}
        for i in range(count)
    ]
    sel = np.tile(np.arange(k, dtype=np.uint16), (count, 1))
    reader = [np.zeros((6, 256, 2048), dtype=np.float16)]
    atomic_json(
        tmp_path / 'run.json',
        {'schema': 'internvl-bias-swap-v1', 'mode': 'sharded_single', 'configs': ['L15_priortr_s_plus_bias'], 'k': k, 'batch_size': bsz, 'count': count},
    )
    atomic_json(tmp_path / 'swap_stats.json', {'mean_bias_injected_into_l16': 10.0})

    def fake_gen(model, tokenizer, batch, projected):
        return [{'prediction': f"p-{r['eval_id']}", 'generated_ids': [1], 'generated_length': 1, 'stop_reason': 'eos'} for r in batch]

    shards = _split_batch_starts(count, bsz, num_gpus=2)
    assert len(shards) == 2 and set(shards[0]).isdisjoint(set(shards[1]))
    for rank, starts in enumerate(shards):
        execute_config(
            tmp_path, config_name='L15_priortr_s_plus_bias', batch_size=bsz, k=k, rows=rows, selection=sel,
            model=None, tokenizer=None, reader=reader, attempt='a1', rank=rank, batch_starts=starts, generate_fn=fake_gen,
        )

    def fake_score(preds, expected_count):
        assert len(preds) == expected_count
        assert [p['eval_id'] for p in preds] == list(range(count))
        return {'metrics': {'BLEU-1': 0.63, 'BLEU-4': 0.50, 'METEOR': 0.36, 'ROUGE-L': 0.75, 'CIDEr': 3.45}}

    rep = build_report(tmp_path, score_fn=fake_score)
    assert len(rep['summary']['results']) == 1
    assert rep['summary']['results'][0]['name'] == 'L15_priortr_s_plus_bias'
    assert rep['summary']['results'][0]['CIDEr'] == 3.45

    # Verify new notebook AST
    nb_path = Path(__file__).resolve().parents[1] / 'notebooks' / 'kaggle_internvl_l15_priortr_bias_benchmark.ipynb'
    nb = json.loads(nb_path.read_text(encoding='utf-8'))
    codes = [c for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(codes) == 5
    for cell in codes:
        ast.parse(''.join(cell['source']))
    src = '\n'.join(''.join(c['source']) for c in codes)
    assert 'prepare_priortr_l15_bias_run' in src
    assert 'PRIORTR_EXPORT_INPUT' in src
    assert 'RUN_PREFLIGHT = True' in src
    assert 'row15_102_l17_ranked' in src
    assert 'L15_priortr_s_base' in src
    assert 'L15_priortr_s_plus_bias102' in src


def test_core_register_mask_has_exact_30_positions_and_swap_behavior():
    from internvl_bias_swap.selection import CORE_REGISTER_CELLS, build_core_register_mask

    mask = build_core_register_mask()
    assert mask.shape == (1536,) and mask.dtype == bool
    assert int(mask.sum()) == 30
    expected_local = {r * 16 + c for r, c in CORE_REGISTER_CELLS}
    assert expected_local == {15, 240, 241, 246, 255}
    for cam in range(6):
        base = cam * 256
        cam_idx = {i for i in range(256) if mask[base + i]}
        assert cam_idx == expected_local

    # Non-core row-15 token (e.g. 242 = (15, 2)) must NOT be treated as bias
    s15 = np.full((1, 1536), 1e-4, dtype=np.float32)
    s17 = np.full((1, 1536), 1e-4, dtype=np.float32)
    s17[0, [15, 246, 242, 1, 2, 3, 4, 5]] = [0.9, 0.8, 0.75, 0.7, 0.6, 0.5, 0.4, 0.3]
    s15[0, [20, 21, 22, 23, 24, 25, 26, 27]] = [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    _, sel_plus, stats = compute_paired_swap_selections(s15, s17, k=8, bias_mask=mask)
    assert stats['bias_positions_total'] == 30
    assert stats['bias_positions_per_cam'] == 5
    # Only 2 core tokens (15 and 246) should be injected, NOT 242
    assert sel_plus[0].tolist() == [15, 20, 21, 22, 23, 24, 25, 246]
    assert 242 not in sel_plus[0].tolist()


def test_self_ranked_bias_quota_uses_l17_only_for_count_and_ranks_by_l15():
    from internvl_bias_swap.selection import compute_self_ranked_bias_quota_selection

    mask = build_bias_mask()
    k = 8
    s15 = np.full((2, 1536), -1.0, dtype=np.float32)
    s17 = np.full((2, 1536), 1e-4, dtype=np.float32)

    # Row 0: L17 Top-8 has 3 bias tokens (15, 255, 240) -> m_17 = 3.
    # L15 Top-8 has only 1 bias token (241=0.85) + 7 non-bias (20..26, where 25, 26 are lowest).
    # Outside L15 Top-8, L15 ranks bias tokens 242 (0.05) and 243 (0.04) HIGHER than L17's (15, 255, 240).
    # Must pick L15's top-3 bias [241, 242, 243] + L15's top-5 non-bias [20..24], NOT L17's [15, 255, 240]!
    s17[0, [15, 255, 240]] = [0.9, 0.8, 0.7]
    s17[0, [1, 2, 3, 4, 5]] = [0.6, 0.5, 0.4, 0.3, 0.2]

    s15[0, 241] = 0.85
    s15[0, [20, 21, 22, 23, 24, 25, 26]] = [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
    s15[0, [242, 243]] = [0.05, 0.04]
    s15[0, [15, 255, 240]] = [-0.5, -0.6, -0.7]

    # Row 1: L15 already has b_15=2 >= m_17=1 -> must stay unchanged
    s17[1, 15] = 0.9
    s17[1, [1, 2, 3, 4, 5, 6, 7]] = [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
    s15[1, [244, 245]] = [0.9, 0.8]
    s15[1, [30, 31, 32, 33, 34, 35]] = [0.7, 0.6, 0.5, 0.4, 0.3, 0.2]

    sel, stats = compute_self_ranked_bias_quota_selection(s15, s17, k=k, bias_mask=mask)
    assert sel[0].tolist() == [20, 21, 22, 23, 24, 241, 242, 243]
    assert int(mask[sel[0]].sum()) == 3
    assert 15 not in sel[0].tolist() and 255 not in sel[0].tolist() and 240 not in sel[0].tolist()
    assert sel[1].tolist() == [30, 31, 32, 33, 34, 35, 244, 245]
    assert stats['bias_positions_total'] == 102
    assert stats['mean_l17_bias_quota'] == 2.0
    assert stats['mean_bias_added_from_l15'] == 1.0
    assert stats['pct_l15_already_ge_l17'] == 50.0


def test_compute_topk_selection_and_paired_l15_base_vs_bias102_report(tmp_path):
    from internvl_benchmark.store import atomic_json
    from internvl_bias_swap.runtime import build_report
    from internvl_bias_swap.selection import compute_topk_selection
    from internvl_bias_swap.worker import execute_config

    s = np.zeros((2, 1536), dtype=np.float32)
    s[0, [500, 10, 300, 20]] = [0.9, 0.8, 0.7, 0.6]
    s[1, [15, 255, 240, 1]] = [0.4, 0.9, 0.7, 0.8]
    sel_base = compute_topk_selection(s, k=4)
    assert sel_base.dtype == np.uint16
    assert sel_base[0].tolist() == [10, 20, 300, 500]
    assert sel_base[1].tolist() == [1, 15, 240, 255]

    # Verify paired 2-config build_report packs both predictions.jsonl cleanly
    count, bsz, k = 6, 3, 4
    rows = [
        {'eval_id': i, 'sample_id': f'test-{i}', 'feature_index': 0, 'question': f'Q{i}', 'answer': f'A{i}'}
        for i in range(count)
    ]
    sel = np.tile(np.arange(k, dtype=np.uint16), (count, 1))
    reader = [np.zeros((6, 256, 2048), dtype=np.float16)]
    pair_configs = ['L15_priortr_s_base', 'L15_priortr_s_plus_bias102']
    atomic_json(
        tmp_path / 'run.json',
        {'schema': 'internvl-bias-swap-v1', 'mode': 'paired_two_gpu', 'bias_set': 'row15_102_l17_ranked', 'configs': pair_configs, 'k': k, 'batch_size': bsz, 'count': count},
    )
    atomic_json(tmp_path / 'swap_stats.json', {'bias_set': 'row15_102_l17_ranked'})

    def fake_gen(model, tokenizer, batch, projected):
        return [{'prediction': f"p-{r['eval_id']}", 'generated_ids': [1], 'generated_length': 1, 'stop_reason': 'eos'} for r in batch]

    for rank, cname in enumerate(pair_configs):
        execute_config(
            tmp_path, config_name=cname, batch_size=bsz, k=k, rows=rows, selection=sel,
            model=None, tokenizer=None, reader=reader, attempt='a1', rank=rank, generate_fn=fake_gen,
        )

    def fake_score(preds, expected_count):
        assert len(preds) == expected_count
        return {'metrics': {'BLEU-1': 0.62, 'BLEU-4': 0.49, 'METEOR': 0.36, 'ROUGE-L': 0.75, 'CIDEr': 3.40}}

    rep = build_report(tmp_path, score_fn=fake_score)
    assert [r['name'] for r in rep['summary']['results']] == pair_configs
    with zipfile.ZipFile(rep['zip_path'], 'r') as zf:
        names = set(zf.namelist())
        assert 'configs/L15_priortr_s_base/predictions.jsonl' in names
        assert 'configs/L15_priortr_s_plus_bias102/predictions.jsonl' in names



