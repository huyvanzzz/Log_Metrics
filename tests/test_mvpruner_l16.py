"""Unit tests for internvl_mvpruner_l16."""

from __future__ import annotations

import csv
import zipfile

import pytest

from internvl_benchmark.store import atomic_json, atomic_jsonl
from internvl_mvpruner_l16.config import (
    CONFIG_NAMES,
    SCHEMA,
    average_visual_tokens,
    layer_token_counts,
    method_config,
    validate_configs,
)
from internvl_mvpruner_l16.runtime import build_report

FIRST_TWO = ['mvpruner_l16_153', 'mvpruner_l16_76']


def test_methods_and_budget_math():
    m153 = method_config('mvpruner_l16_153')
    m76 = method_config('mvpruner_l16_76')
    assert m153['stages'] == [dict(before=0, keep=200), dict(before=16, keep=60)]
    assert m153['attention_layer'] == 15
    assert layer_token_counts(m153) == [200] * 16 + [60] * 8
    assert average_visual_tokens(m153) == pytest.approx((16 * 200 + 8 * 60) / 24)

    assert m76['stages'] == [dict(before=0, keep=100), dict(before=16, keep=28)]
    assert m76['attention_layer'] == 15
    assert layer_token_counts(m76) == [100] * 16 + [28] * 8
    assert average_visual_tokens(m76) == pytest.approx(76.0)

    assert validate_configs(['mvpruner_l16_76', 'mvpruner_l16_153']) == FIRST_TWO
    with pytest.raises(ValueError):
        validate_configs([])
    with pytest.raises(ValueError):
        validate_configs(['unknown'])


def test_75_percent_config_keeps_384_tokens_per_layer_on_average():
    m384 = method_config('mvpruner_l16_384')
    assert m384['stages'] == [dict(before=0, keep=496), dict(before=16, keep=160)]
    assert m384['attention_layer'] == 15
    assert layer_token_counts(m384) == [496] * 16 + [160] * 8
    assert average_visual_tokens(m384) == 384 == 1536 / 4
    assert list(CONFIG_NAMES) == FIRST_TWO + ['mvpruner_l16_384']
    assert validate_configs(['mvpruner_l16_384']) == ['mvpruner_l16_384']


def test_384_alone_is_split_over_both_gpus_without_losing_a_question(tmp_path, monkeypatch):
    from internvl_benchmark.store import read_json
    from internvl_mvpruner_l16 import runtime
    count, name = 16817, 'mvpruner_l16_384'
    atomic_json(tmp_path / 'run.json', dict(schema=SCHEMA, test_count=count, batch_size=8, configs=[name]))
    calls = []
    monkeypatch.setattr(runtime, '_spawn_workers', lambda root, assignments: calls.append(assignments))
    monkeypatch.setattr(runtime, 'build_report', lambda root: 'report')
    assert runtime.run_benchmark_and_score(tmp_path) == 'report'
    schedule = read_json(tmp_path / 'shard_schedule.json')
    first, second = schedule['shards']
    assert schedule['config'] == name and first + second == list(range(0, count, 8))
    assert [(rank, config) for rank, config, _ in calls[0]] == [(0, name), (1, name)] and len(calls) == 1
    assert sum(total for _, _, total in calls[0]) == count
    assert abs(len(first) - len(second)) <= 1


def test_engine_validate_method_compatibility():
    pytest.importorskip('torch')
    from internvl_baseline_bench.engine import validate_method

    for cname in CONFIG_NAMES:
        validate_method(method_config(cname))


def test_build_report_dual_cider_and_zip(tmp_path):
    root = tmp_path / 'run'
    root.mkdir()
    atomic_json(root / 'run.json', dict(schema=SCHEMA, test_count=4, batch_size=2, configs=FIRST_TWO))

    for cname in FIRST_TWO:
        bdir = root / 'configs' / cname / 'batches'
        for s in (0, 2):
            atomic_jsonl(bdir / f'batch_{s:06d}.jsonl', [
                dict(sample_id=f's{s}', eval_id=s, question='q', reference='yes', prediction='yes'),
                dict(sample_id=f's{s+1}', eval_id=s + 1, question='q', reference='no', prediction='no'),
            ])
            atomic_json(bdir / f'batch_{s:06d}.timing.json', dict(start=s, count=2, elapsed_s=1.5))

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
    assert float(rows[0]['avg_visual_tokens']) == pytest.approx(153.33)
    assert float(rows[1]['avg_visual_tokens']) == pytest.approx(76.0)
    assert float(rows[0]['CIDEr']) == pytest.approx(3.4)
    assert float(rows[0]['display_CIDEr']) == pytest.approx(0.34)
    with zipfile.ZipFile(out['zip_path']) as zf:
        names = set(zf.namelist())
    assert 'summary.csv' in names
    assert 'report.json' in names
    assert 'configs/mvpruner_l16_153/predictions.jsonl' in names
    assert 'configs/mvpruner_l16_76/predictions.jsonl' in names
