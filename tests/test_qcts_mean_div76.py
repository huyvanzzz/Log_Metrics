"""Unit tests for internvl_qcts_mean_div76."""

from __future__ import annotations

from pathlib import Path
import zipfile

import numpy as np

from internvl_benchmark.store import atomic_json, atomic_jsonl
from internvl_qcts_mean_div76 import CONFIG_NAME, K, K0, SCHEMA, build_report
from internvl_qcts_mean_div76.runtime import _split_chunks


def test_constants_and_split_chunks():
    assert CONFIG_NAME == 'QCTS_mean_div76'
    assert (K, K0) == (76, 57)
    shards = _split_chunks(32, 8, num_gpus=2)
    assert shards == [[0, 8], [16, 24]]


def test_build_report_and_zip(tmp_path):
    root = tmp_path / 'run'
    root.mkdir()
    atomic_json(root / 'run.json', dict(schema=SCHEMA, config_name=CONFIG_NAME, k=K, k0=K0, test_count=4, batch_size=2))
    atomic_json(root / 'qcts' / 'qcts_stats.json', dict(count=4))
    atomic_json(root / 'configs' / 'selection_stats.json', dict(config=CONFIG_NAME, k=K, k0=K0))

    bdir = root / 'configs' / CONFIG_NAME / 'batches'
    for s in (0, 2):
        atomic_jsonl(bdir / f'batch_{s:06d}.jsonl', [
            dict(sample_id=f's{s}', eval_id=s, question='q', reference='yes', prediction='yes'),
            dict(sample_id=f's{s+1}', eval_id=s + 1, question='q', reference='no', prediction='no'),
        ])
        atomic_json(bdir / f'batch_{s:06d}.timing.json', dict(start=s, count=2, elapsed_s=1.25))

    def fake_score(preds, count):
        assert len(preds) == count == 4
        return dict(
            metrics={'BLEU-1': 0.6, 'BLEU-2': 0.5, 'BLEU-3': 0.4, 'BLEU-4': 0.48, 'METEOR': 0.35, 'ROUGE-L': 0.76, 'CIDEr': 3.45},
            acc=dict(
                overall=dict(acc=0.84, correct=17, count=20),
                yes_no=dict(acc=0.85, correct=12, count=14),
                labels=dict(acc=0.82, correct=5, count=6),
            ),
        )

    out = build_report(root, score_fn=fake_score)
    assert Path(out['summary_csv']).is_file()
    assert Path(out['report_json']).is_file()
    with zipfile.ZipFile(out['zip_path']) as zf:
        names = set(zf.namelist())
    assert 'summary.csv' in names
    assert 'report.json' in names
    assert f'configs/{CONFIG_NAME}/predictions.jsonl' in names
