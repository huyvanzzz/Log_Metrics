"""CPU unit tests for isolated internvl_head_topk package."""
from pathlib import Path
import zipfile

import numpy as np
import pytest

from internvl_benchmark.store import identity
from internvl_head_topk.config import (
    DEFAULT_HEAD_CONFIGS,
    SCHEMA,
    VISUAL,
    build_benchmark_schedule,
    unique_layers_from_configs,
    validate_options,
)
from internvl_head_topk.runtime import build_report
from internvl_head_topk.storage import (
    BatchStore,
    compute_head_subset_scores,
    finalize_scores_and_selections,
    initialize,
    read_config_selection,
    select_topk_indices,
)
from internvl_head_topk.worker import execute_bench_task, execute_score_batches


def test_validate_options_and_default_three_configs():
    configs, k, bsz = validate_options(DEFAULT_HEAD_CONFIGS, 64, 8)
    assert len(configs) == 3
    assert [c['name'] for c in configs] == ['L16_loc6', 'L17_top2', 'L17_loc6']
    assert configs[0] == {'name': 'L16_loc6', 'layer': 16, 'heads': [0, 4, 5, 8, 12, 13]}
    assert configs[1] == {'name': 'L17_top2', 'layer': 17, 'heads': [0, 10]}
    assert configs[2] == {'name': 'L17_loc6', 'layer': 17, 'heads': [0, 1, 6, 7, 10, 15]}
    assert unique_layers_from_configs(configs) == [16, 17]
    assert k == 64 and bsz == 8

    with pytest.raises(ValueError, match='Duplicate'):
        validate_options([configs[0], configs[0]], 64, 8)
    with pytest.raises(ValueError, match='heads'):
        validate_options([{'name': 'bad', 'layer': 16, 'heads': [0, 16]}], 64, 8)


def test_build_benchmark_schedule_balances_three_configs_across_two_gpus():
    sched = build_benchmark_schedule(['L16_loc6', 'L17_top2', 'L17_loc6'], count=16, batch_size=4)
    assert sched['mode'] == 'balanced_two_gpu'
    assert len(sched['tasks']) == 2
    gpu0, gpu1 = sched['tasks']

    # GPU 0 runs full L16_loc6 + first half of L17_loc6
    assert gpu0[0]['name'] == 'L16_loc6' and gpu0[0]['batch_starts'] == [0, 4, 8, 12] and gpu0[0]['finalize_in_worker'] is True
    assert gpu0[1]['name'] == 'L17_loc6' and gpu0[1]['batch_starts'] == [0, 4] and gpu0[1]['finalize_in_worker'] is False

    # GPU 1 runs full L17_top2 + second half of L17_loc6
    assert gpu1[0]['name'] == 'L17_top2' and gpu1[0]['batch_starts'] == [0, 4, 8, 12] and gpu1[0]['finalize_in_worker'] is True
    assert gpu1[1]['name'] == 'L17_loc6' and gpu1[1]['batch_starts'] == [8, 12] and gpu1[1]['finalize_in_worker'] is False


def test_compute_head_subset_scores_matches_exact_raw_mean_and_topk_order():
    raw = np.zeros((2, 2, 16, VISUAL), dtype=np.float32)
    # Layer 16 (axis 0): put distinct peaks on selected heads [0, 4, 5, 8, 12, 13]
    for h in (0, 4, 5, 8, 12, 13):
        raw[0, 0, h, 100] = 0.6
        raw[0, 0, h, 50] = 0.3
    # Put huge decoy on UNSELECTED head 2 -> must NOT affect L16_loc6!
    raw[0, 0, 2, 999] = 1.0

    # Layer 17 (axis 1): put peak on H0 & H10 vs H1/H6/H7/H15
    raw[0, 1, 0, 200] = 0.8
    raw[0, 1, 10, 200] = 0.8
    raw[0, 1, 6, 300] = 0.9

    configs, _, _ = validate_options(DEFAULT_HEAD_CONFIGS, 4, 2)
    scores = compute_head_subset_scores(raw, [16, 17], configs)

    # L16_loc6: mean of 0.6 across 6 heads = 0.6 at token 100, and 0.0 at decoy token 999
    assert float(scores['L16_loc6'][0, 100]) == pytest.approx(0.6, abs=1e-3)
    assert float(scores['L16_loc6'][0, 999]) == pytest.approx(0.0, abs=1e-5)

    # L17_top2: mean(0.8, 0.8) = 0.8 at 200, 0.0 at 300 (H6 ignored)
    assert float(scores['L17_top2'][0, 200]) == pytest.approx(0.8, abs=1e-3)
    assert float(scores['L17_top2'][0, 300]) == pytest.approx(0.0, abs=1e-5)

    # L17_loc6: mean(0.8, 0, 0, 0, 0.8, 0) = 1.6/6 at 200, and 0.9/6 at 300
    assert float(scores['L17_loc6'][0, 200]) == pytest.approx(1.6 / 6.0, abs=1e-3)
    assert float(scores['L17_loc6'][0, 300]) == pytest.approx(0.9 / 6.0, abs=1e-3)

    # Top-K preserves ascending original token order
    sel = select_topk_indices(scores['L16_loc6'], k=2)
    assert sel[0].tolist() == [50, 100]


def test_end_to_end_two_stage_mock_pipeline_and_zip_report(tmp_path: Path):
    configs, k, bsz = validate_options(DEFAULT_HEAD_CONFIGS, 8, 4)
    count = 8
    rows = [
        {
            'eval_id': i,
            'sample_id': f'test-{i}',
            'question': f'Q{i}',
            'answer': f'A{i}',
            'input_ids': list(range(10)),
            'image_positions': [1, 2],
            'feature_index': 0,
        }
        for i in range(count)
    ]
    exp = dict(
        schema=SCHEMA,
        head_configs=configs,
        unique_layers=[16, 17],
        head_aggregation='raw_mean_selected_heads',
        query_position='last_prompt_token',
        k=k,
        batch_size=bsz,
        count=count,
    )
    run = dict(experiment=exp, fingerprint=identity(exp), base_dir='', merged_dir='', cache_receipt={})
    root = tmp_path / 'head_topk_run'
    run = initialize(root, run, rows)

    def fake_fuse(model, batch_rows, projected):
        return {'attention_mask': np.ones((len(batch_rows), 10), dtype=np.int64)}

    def fake_collect(model, fused, image_positions, last_positions, *, layer_ids):
        b = len(image_positions)
        arr = np.full((b, len(layer_ids), 16, VISUAL), 1e-4, dtype=np.float32)
        arr[:, 0, [0, 4, 5, 8, 12, 13], :8] = 0.1
        arr[:, 1, [0, 10], 10:18] = 0.1
        arr[:, 1, [1, 6, 7, 15], 20:28] = 0.08
        return arr

    reader = [np.zeros((6, 256, 2048), dtype=np.float16)]
    for rank in (0, 1):
        execute_score_batches(
            root, run, rank, rows, model=None, reader=reader,
            operations={'fuse': fake_fuse, 'collect': fake_collect},
        )

    manifest_path = finalize_scores_and_selections(root, run)
    assert manifest_path.is_file()
    for cfg in configs:
        sel = read_config_selection(BatchStore(root, run, cfg['name']).folder, count, k)
        assert sel.shape == (count, k)

    # Stage 2: run balanced schedule across 2 simulated ranks
    sched = build_benchmark_schedule([c['name'] for c in configs], count, bsz)

    def fake_gen(model, tokenizer, batch_rows, projected):
        return [
            {
                'prediction': f"pred-{r['eval_id']}-k{len(r['selection'])}",
                'generated_ids': [1, 2],
                'generated_length': 2,
                'stop_reason': 'eos',
            }
            for r in batch_rows
        ]

    for rank, my_tasks in enumerate(sched['tasks']):
        for task in my_tasks:
            execute_bench_task(root, run, task, rows, None, None, reader, 'att1', rank=rank, generate_fn=fake_gen)

    # Finalize sharded tail config
    for cfg in configs:
        st = BatchStore(root, run, cfg['name'])
        if not (st.folder / 'complete.json').exists():
            st.complete_rows()

    def fake_score(preds, expected_count):
        assert len(preds) == expected_count
        assert all('sample_id' in p and 'eval_id' in p and 'reference' in p and 'prediction' in p for p in preds)
        return {
            'metrics': {'BLEU-1': 0.8, 'BLEU-4': 0.5, 'METEOR': 0.4, 'ROUGE-L': 0.75, 'CIDEr': 3.45},
            'diagnostics': {'prediction_count': expected_count},
        }

    rep = build_report(root, score_fn=fake_score)
    assert len(rep['summary']['results']) == 3
    assert all(r['CIDEr'] == 3.45 and r['BLEU-4'] == 0.5 for r in rep['summary']['results'])
    zip_path = Path(rep['zip_path'])
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, 'r') as zf:
        names = set(zf.namelist())
        assert 'summary.json' in names
        assert 'summary.csv' in names
        assert 'configs/L16_loc6_top_0064/predictions.jsonl' not in names  # k=8 in test
        assert 'configs/L16_loc6_top_0008/predictions.jsonl' in names
        assert 'configs/L17_top2_top_0008/predictions.jsonl' in names
        assert 'configs/L17_loc6_top_0008/predictions.jsonl' in names
