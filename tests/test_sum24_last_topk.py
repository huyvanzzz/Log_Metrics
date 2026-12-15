"""CPU unit tests for isolated 2-GPU data-sharded Sum24 (last query) Top-K-only runner."""
import ast
import json
from pathlib import Path
import zipfile

import numpy as np

from internvl_benchmark.store import atomic_json, atomic_jsonl
from internvl_sum24_last_topk.runtime import compute_offline_flops, finalize_and_report, split_batch_starts
from internvl_sum24_last_topk.worker import execute_shard


def test_split_batch_starts_covers_all_batches_disjointly_across_two_gpus():
    shards = split_batch_starts(16817, 8, num_gpus=2)
    assert len(shards) == 2
    assert set(shards[0]).isdisjoint(set(shards[1]))
    combined = shards[0] + shards[1]
    assert combined == list(range(0, 16817, 8))
    assert abs(len(shards[0]) - len(shards[1])) <= 1


def test_offline_flops_and_two_gpu_sharded_topk_pipeline(tmp_path):
    count, batch_size, k = 18, 4, 64
    root = tmp_path / 'sum24_last_run'
    root.mkdir()
    rows = [
        {
            'eval_id': i,
            'sample_id': f'test-{i}',
            'feature_index': 0,
            'question': f'Q{i}?',
            'answer': f'A{i}',
            'input_ids': [0] * (1600 + i),
        }
        for i in range(count)
    ]
    atomic_jsonl(root / 'inputs.jsonl', rows)
    atomic_json(root / 'run.json', {'policy': {'k': k, 'batch_size': batch_size, 'test_count': count}})

    flops = compute_offline_flops(root, top_k=k, prompt_query_mode='last')
    assert flops['with_router'] is False
    assert flops['router_flops'] == 0.0
    assert flops['llm_prefill_flops'] < flops['base_llm_prefill_flops']
    assert 0.0 < flops['ratio_to_base'] < 0.2
    assert (root / 'prefill_flops_offline.json').is_file()

    selection = np.tile(np.arange(k, dtype=np.uint16), (count, 1))
    reader = [np.zeros((6, 256, 2048), dtype=np.float16)]

    def fake_gen(model, tokenizer, batch, projected):
        return [
            {
                'prediction': f"pred-{r['eval_id']}-k{len(r['selection'])}",
                'generated_ids': [1],
                'generated_length': 1,
                'stop_reason': 'eos',
            }
            for r in batch
        ]

    shards = split_batch_starts(count, batch_size, num_gpus=2)
    for rank, starts in enumerate(shards):
        done = execute_shard(
            root,
            rank=rank,
            batch_starts=starts,
            batch_size=batch_size,
            k=k,
            rows=rows,
            selection=selection,
            model=None,
            tokenizer=None,
            reader=reader,
            attempt='att0',
            generate_fn=fake_gen,
        )
        assert done == sum(min(batch_size, count - s) for s in starts)

    def fake_score(preds, expected_count):
        assert len(preds) == expected_count
        assert [p['eval_id'] for p in preds] == list(range(count))
        assert all(p['prediction'] == f"pred-{p['eval_id']}-k{k}" for p in preds)
        return {
            'metrics': {'BLEU-1': 0.8, 'BLEU-2': 0.7, 'BLEU-3': 0.6, 'BLEU-4': 0.5, 'METEOR': 0.4, 'ROUGE-L': 0.75, 'CIDEr': 3.5},
            'metrics_display': {'BLEU-1': 80.0},
            'diagnostics': {'prediction_count': expected_count},
            'scoring_identity': {'pycocoevalcap_version': '1.2'},
        }

    rep = finalize_and_report(root, score_fn=fake_score)
    res = rep['summary']['result']
    assert res['name'] == 'sum24_last_top64'
    assert res['count'] == count
    assert res['prefill_gflops'] > 0
    assert res['CIDEr'] == 3.5
    assert res['BLEU-4'] == 0.5
    assert Path(rep['zip_path']).is_file()
    with zipfile.ZipFile(rep['zip_path'], 'r') as zf:
        names = set(zf.namelist())
        assert 'prefill_flops_offline.json' in names
        assert 'sum24_last_topk_summary.json' in names
        assert 'topk_sharded/predictions.jsonl' in names


def test_notebook_ast_and_tokens():
    nb_path = Path(__file__).resolve().parents[1] / 'notebooks' / 'kaggle_internvl_sum24_last_flops.ipynb'
    nb = json.loads(nb_path.read_text(encoding='utf-8'))
    codes = [c for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(codes) == 6
    src = '\n'.join(''.join(c['source']) for c in codes)
    for cell in codes:
        ast.parse(''.join(cell['source']))
    assert "PROMPT_QUERY_MODE = 'last'" in src
    assert 'TOP_K = 64' in src
    assert 'compute_offline_flops' in src
    assert 'run_sharded_topk' in src
    assert src.index('compute_offline_flops') < src.index('run_sharded_topk')
