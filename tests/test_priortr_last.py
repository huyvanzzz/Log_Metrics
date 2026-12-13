"""CPU-only unit tests for the isolated internvl_priortr_last 2-stage pipeline (layers [15, 17])."""
import ast
import json
from pathlib import Path
import zipfile

import numpy as np

from internvl_priortr_last import runtime, storage, worker
from internvl_priortr_last.config import PRIORTR_EPS, VISUAL, build_benchmark_schedule, config_name, validate_options


def _make_rows(count=6):
    rows = []
    for i in range(count):
        # Synthetic prompt with visual positions 0..3, img_end=4, prior_pos=5, question tokens 6..8
        rows.append(dict(
            sample_id=f's-{i}',
            eval_id=i,
            question=f'q{i}',
            answer=f'a{i}',
            feature_index=0,
            input_ids=[10] * (9 + (i % 2)),
            image_positions=[0, 1, 2, 3],
            img_end=4,
            prior_pos=5,
        ))
    return rows


def test_validate_and_schedule_for_15_and_17():
    assert validate_options([15, 17], 64, 8) == ([15, 17], 64, 8)
    sched = build_benchmark_schedule([15, 17], 16817, 8)
    assert sched['mode'] == 'multi_layer'
    assert [t['layer'] for t in sched['tasks'][0]] == [15]
    assert [t['layer'] for t in sched['tasks'][1]] == [17]


def test_end_to_end_stage1_last_token_and_stage2_before_block0(tmp_path):
    count, k, batch = 6, 4, 2
    layers = [15, 17]
    rows = _make_rows(count)
    out = tmp_path / 'run'
    exp = dict(count=count, layers=layers, k=k, batch_size=batch, eps=PRIORTR_EPS, posterior_mode='last')
    run = storage.initialize(out, exp, rows, 'measure')

    # Mock Stage 1: verify ONLY layers [15, 17] are requested, and posterior query is strictly last token (-1)
    rng = np.random.default_rng(12)
    seen_layer_ids = []
    seen_last_queries = []

    def fake_fuse(model, batch_rows, projected):
        w = max(len(r['input_ids']) for r in batch_rows)
        return dict(attention_mask=np.ones((len(batch_rows), w), dtype=np.int64))

    def fake_replay(model, fused, prior_q, img_pos, *, layer_ids, query_groups, query_chunk_size):
        seen_layer_ids.append(list(layer_ids))
        w = fused['attention_mask'].shape[1]
        assert query_groups['posterior_last'] == [[w - 1]] * len(prior_q)
        seen_last_queries.append(query_groups['posterior_last'])
        b = len(prior_q)
        return dict(
            visual=rng.uniform(0.01, 1.0, size=(b, len(layer_ids), VISUAL)).astype(np.float32),
            targets=dict(posterior_last=rng.uniform(0.01, 1.0, size=(b, len(layer_ids), VISUAL)).astype(np.float32)),
        )

    cache = {0: np.zeros((6, 256, 2048), dtype=np.float16)}
    for rank in (0, 1):
        worker.execute_score_batches(out, run, rank, rows, None, cache,
                                     operations=dict(fuse=fake_fuse, replay=fake_replay))

    assert all(l == [15, 17] for l in seen_layer_ids)
    assert len(seen_last_queries) >= 2

    manifest, selections = storage.finalize_scores_and_selections(out, run, rows)
    assert manifest['shape'] == [count, 2, VISUAL]
    assert manifest['layers'] == [15, 17]
    assert manifest['posterior_mode'] == 'last'
    assert set(selections) == {15, 17}

    # Mock Stage 2: GPU 0 runs layer 15, GPU 1 runs layer 17
    sched = build_benchmark_schedule(layers, count, batch)

    def fake_gen(model, tok, b_rows, feats):
        assert all(len(r['selection']) == k for r in b_rows)
        return [dict(prediction=f'a{r["eval_id"]}', generated_ids=[5], generated_length=1, stop_reason='eos') for r in b_rows]

    for rank, tasks in enumerate(sched['tasks']):
        for task in tasks:
            worker.execute_bench_task(out, run, task, rows, None, None, cache, 'att1', rank=rank, generate_fn=fake_gen)

    assert runtime.resolve_mode(out, 'auto', layers, k, batch) == 'report'

    def fake_scorer(preds, expected_count):
        assert len(preds) == expected_count
        return dict(metrics=dict(BLEU4=0.5, ROUGE_L=0.6, CIDEr=0.7, METEOR=0.4))

    summary = runtime.finalize_and_score(out / 'run.json', scorer=fake_scorer)
    assert [r['layer'] for r in summary['results']] == [15, 17]
    assert all(r['posterior_mode'] == 'last' and r['score_metric'] == 'priortr_s_last' for r in summary['results'])

    zpath = runtime.bundle_results(out / 'run.json', include_scores=True)
    assert zpath.is_file()
    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
    assert 'report/summary.csv' in names
    assert 'scores/export/priortr_s_last.npy' in names
    assert f'configs/{config_name(15, k)}/predictions.jsonl' in names
    assert f'configs/{config_name(17, k)}/predictions.jsonl' in names


def test_last_token_notebook_valid_and_wired():
    nb = json.loads(Path('notebooks/kaggle_internvl_priortr_last_benchmark.ipynb').read_text(encoding='utf-8'))
    code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(code_cells) == 7
    for c in code_cells:
        ast.parse(''.join(c['source']))
    text = '\n'.join(''.join(c['source']) for c in code_cells)
    for tok in ('internvl_priortr_last', 'LAYER_IDS = [15, 17]', 'TOP_K = 64',
                'run_stage1_scores', 'run_stage2_benchmark', 'finalize_and_score', 'bundle_results'):
        assert tok in text
