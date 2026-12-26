"""Unit and integration tests for internvl_layer_mean_bench."""

from __future__ import annotations

import csv
from pathlib import Path
import zipfile

import numpy as np
import pytest

from internvl_benchmark.store import atomic_json, atomic_jsonl
from internvl_layer_mean_bench.config import (
    DEFAULT_LAYERS,
    DEFAULT_TOP_K,
    LAYERS,
    SCHEMA,
    VISUAL,
    config_name,
    split_layers_for_gpus,
    validate_layers,
    validate_top_k,
)
from internvl_layer_mean_bench.runtime import _resolve_precomputed_attn, build_report
from internvl_layer_mean_bench.selection import select_topk_layers


def test_config_validation_and_gpu_split():
    assert DEFAULT_LAYERS == tuple(range(7, 21))
    assert DEFAULT_TOP_K == 76
    layers = validate_layers(list(range(7, 21)))
    assert layers == [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
    assert split_layers_for_gpus(layers, 2) == [
        [7, 8, 9, 10, 11, 12, 13],
        [14, 15, 16, 17, 18, 19, 20],
    ]
    assert split_layers_for_gpus([16], 2) == [[16]]
    assert config_name(7, 76) == 'layer_07_top0076'
    assert validate_top_k(76) == 76

    with pytest.raises(ValueError):
        validate_layers([])
    with pytest.raises(ValueError):
        validate_layers([7, 7])
    with pytest.raises(ValueError):
        validate_layers([24])
    with pytest.raises(ValueError):
        validate_top_k(0)


def test_select_topk_layers_exact_and_sorted(tmp_path):
    rng = np.random.default_rng(0)
    attn = rng.uniform(0.0, 1.0, size=(12, 24, 32)).astype(np.float16)
    attn[:, 7, :] = 0.01
    attn[:, 7, [20, 5, 11, 2]] = np.array([0.9, 0.8, 0.7, 0.6], dtype=np.float16)
    attn_path = tmp_path / 'test_mean_attn_24layer.npy'
    np.save(attn_path, attn)

    stats = select_topk_layers(attn_path, layers=[7, 14], top_k=4, out_root=tmp_path, block_size=5)
    sel7 = np.load(tmp_path / 'configs' / 'layer_07_top0004' / 'selection.npy')
    assert sel7.shape == (12, 4)
    assert sel7.dtype == np.uint16
    for row in sel7:
        assert row.tolist() == [2, 5, 11, 20]
    assert set(stats['configs']) == {'layer_07_top0004', 'layer_14_top0004'}

    # Re-running should reuse existing selections cleanly
    stats2 = select_topk_layers(attn_path, layers=[7, 14], top_k=4, out_root=tmp_path)
    assert stats2['configs']['layer_07_top0004']['reused'] is True


def test_resolve_precomputed_attn_accepts_file_or_dir(tmp_path):
    arr = np.zeros((3, LAYERS, VISUAL), dtype=np.float16)
    p = tmp_path / 'test_mean_attn_24layer.npy'
    np.save(p, arr)

    assert _resolve_precomputed_attn(str(p), 3) == p.resolve()
    assert _resolve_precomputed_attn(str(tmp_path), 3) == p.resolve()
    with pytest.raises(ValueError):
        _resolve_precomputed_attn(str(p), 4)


def test_build_report_dual_cider_and_zip(tmp_path):
    root = tmp_path / 'run'
    root.mkdir()
    layers = [7, 14]
    atomic_json(root / 'run.json', dict(schema=SCHEMA, test_count=4, batch_size=2, layers=layers, top_k=76))
    (root / 'attention_24layer').mkdir()
    np.save(root / 'attention_24layer' / 'test_mean_attn_24layer.npy', np.zeros((4, 24, 8), dtype=np.float16))
    atomic_json(root / 'attention_24layer' / 'test_mean_attn_meta.json', dict(shape=[4, 24, 8]))

    for layer in layers:
        cname = config_name(layer, 76)
        bdir = root / 'configs' / cname / 'batches'
        for s in (0, 2):
            atomic_jsonl(bdir / f'batch_{s:06d}.jsonl', [
                dict(sample_id=f's{s}', eval_id=s, question='q', reference='yes', prediction='yes'),
                dict(sample_id=f's{s+1}', eval_id=s + 1, question='q', reference='no', prediction='no'),
            ])
            atomic_json(bdir / f'batch_{s:06d}.timing.json', dict(start=s, count=2, elapsed_s=1.25))

    def fake_score(preds, count):
        assert len(preds) == count == 4
        return dict(
            metrics={'BLEU-1': 0.62, 'BLEU-2': 0.56, 'BLEU-3': 0.51, 'BLEU-4': 0.47, 'METEOR': 0.35, 'ROUGE-L': 0.75, 'CIDEr': 3.4},
            metrics_display={'BLEU-1': 0.62, 'BLEU-2': 0.56, 'BLEU-3': 0.51, 'BLEU-4': 0.47, 'METEOR': 0.35, 'ROUGE-L': 0.75, 'CIDEr': 0.34},
            acc=dict(
                overall=dict(acc=0.84, correct=16, count=19),
                yes_no=dict(acc=0.85, correct=11, count=13),
                labels=dict(acc=0.82, correct=5, count=6),
            ),
        )

    out = build_report(root, score_fn=fake_score)
    rows = list(csv.DictReader(open(out['summary_csv'], encoding='utf-8')))
    assert len(rows) == 2
    assert float(rows[0]['CIDEr']) == pytest.approx(3.4)
    assert float(rows[0]['display_CIDEr']) == pytest.approx(0.34)
    with zipfile.ZipFile(out['zip_path']) as zf:
        names = set(zf.namelist())
    assert 'summary.csv' in names
    assert 'report.json' in names
    assert 'attention_24layer/test_mean_attn_meta.json' in names
    assert 'configs/layer_07_top0076/predictions.jsonl' in names
    assert 'configs/layer_14_top0076/predictions.jsonl' in names
    assert 'attention_24layer/test_mean_attn_24layer.npy' not in names
