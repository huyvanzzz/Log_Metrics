"""Unit tests for internvl_div_ablation (MAP Eq.4 diversity on L15_priortr_s & L17_last)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from internvl_benchmark.store import atomic_json, atomic_jsonl
from internvl_div_ablation.runtime import added_token_stats, build_report
from internvl_div_ablation.selection import (
    CONFIG_NAMES,
    CONFIG_SPECS,
    GPU_ASSIGNMENTS,
    select_diversity_all,
    select_diversity_single,
)
from internvl_map_qcts.diversity import select_diversity_single as map_select_single

REPO = Path(__file__).resolve().parent.parent


def test_config_names_and_gpu_assignments():
    assert CONFIG_NAMES == (
        'L15_priortr_s_div64_k48',
        'L15_priortr_s_div64_k56',
        'L17_last_div64_k48',
        'L17_last_div64_k56',
    )
    assert GPU_ASSIGNMENTS == {
        0: ('L15_priortr_s_div64_k48', 'L15_priortr_s_div64_k56'),
        1: ('L17_last_div64_k48', 'L17_last_div64_k56'),
    }
    assert [c for c, _, _ in CONFIG_SPECS] == list(CONFIG_NAMES)
    assert [k0 for _, _, k0 in CONFIG_SPECS] == [48, 56, 48, 56]


@pytest.mark.parametrize('k0', [12, 14])
def test_matches_map_qcts_reference_on_nonnegative_scores(k0):
    """For non-negative scores the result must equal the already-run QCTS_div64 implementation."""
    rng = np.random.default_rng(42)
    v = (rng.standard_normal((128, 32)) * rng.uniform(0.5, 3.0, size=(128, 1))).astype(np.float32)
    s = rng.uniform(0.0, 1.0, size=(128,)).astype(np.float32)
    ours = select_diversity_single(s, v, k=16, k0=k0)
    ref = map_select_single(s, v, k=16, k0=k0)
    np.testing.assert_array_equal(ours, ref)
    assert ours.dtype == np.uint16 and ours.shape == (16,)
    assert np.all(ours[:-1] < ours[1:])


def test_keeps_topk0_and_k0_equal_k_is_plain_topk():
    rng = np.random.default_rng(1)
    v = rng.standard_normal((100, 24)).astype(np.float32)
    s = rng.uniform(0.0, 1.0, size=(100,)).astype(np.float32)
    top12 = set(np.argsort(-s, kind='stable')[:12].tolist())
    assert top12.issubset(set(select_diversity_single(s, v, k=16, k0=12).tolist()))
    np.testing.assert_array_equal(
        select_diversity_single(s, v, k=16, k0=16),
        np.sort(np.argsort(-s, kind='stable')[:16]).astype(np.uint16),
    )


def test_signed_priortr_scores_never_reselect():
    """Scores < -1.0 broke the old `-1.0` mask; -inf mask must still give k unique tokens."""
    rng = np.random.default_rng(7)
    v = rng.standard_normal((64, 16)).astype(np.float32)
    s = np.full(64, -5.0, dtype=np.float32)
    s[:6] = np.linspace(1.0, 0.1, 6, dtype=np.float32)
    sel = select_diversity_single(s, v, k=10, k0=6)
    assert len(set(sel.tolist())) == 10
    assert set(range(6)).issubset(set(sel.tolist()))


def test_rejects_bad_inputs():
    v = np.zeros((10, 4), dtype=np.float32)
    with pytest.raises(ValueError):
        select_diversity_single(np.zeros(9, dtype=np.float32), v, k=4, k0=2)
    with pytest.raises(ValueError):
        select_diversity_single(np.zeros(10, dtype=np.float32), v, k=4, k0=5)
    with pytest.raises(ValueError):
        select_diversity_single(np.full(10, np.nan, dtype=np.float32), v, k=4, k0=2)


def test_select_diversity_all_reads_each_frame_once_cpu():
    rng = np.random.default_rng(123)
    frames = {i: rng.standard_normal((2, 32, 16)).astype(np.float32) for i in (0, 1)}

    class CountingReader:
        def __init__(self):
            self.reads = 0

        def __getitem__(self, idx):
            self.reads += 1
            return frames[idx]

    reader = CountingReader()
    scores = rng.uniform(-0.5, 1.0, size=(4, 64)).astype(np.float32)
    fidx = np.array([0, 1, 0, 1], dtype=np.int64)
    out = select_diversity_all(scores, fidx, reader, k=16, k0=12, use_gpu=False)
    assert reader.reads == 2
    assert out.shape == (4, 16) and out.dtype == np.uint16
    for i in range(4):
        exp = select_diversity_single(scores[i], frames[int(fidx[i])].reshape(64, 16), k=16, k0=12)
        np.testing.assert_array_equal(out[i], exp)


def test_gpu_path_matches_cpu_when_available():
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    rng = np.random.default_rng(5)
    frames = {0: rng.standard_normal((6, 256, 64)).astype(np.float32)}
    scores = rng.uniform(0.0, 1.0, size=(3, 1536)).astype(np.float32)
    fidx = np.zeros(3, dtype=np.int64)
    cpu = select_diversity_all(scores, fidx, frames, k=64, k0=48, use_gpu=False)
    gpu = select_diversity_all(scores, fidx, frames, k=64, k0=48, use_gpu=True)
    overlap = np.mean([len(set(a) & set(b)) for a, b in zip(cpu.tolist(), gpu.tolist())])
    assert overlap >= 63.0


def test_added_token_stats_border_and_cameras():
    top = np.array([[17, 18]], dtype=np.int64)          # interior cells of camera 0
    div = np.array([[17, 0, 256 + 255]], dtype=np.int64)  # adds (0,0) cam0 and (15,15) cam1
    st = added_token_stats(top, div)
    assert st['mean_added_tokens'] == 2.0
    assert st['added_in_border_360_pct'] == 100.0
    assert st['added_in_core30_pct'] == 50.0      # (15,15) is a core register cell
    assert st['added_in_row15_102_pct'] == 50.0
    assert st['random_border_360_pct'] == round(100 * 360 / 1536, 2)
    assert st['mean_cameras_top'] == 1.0 and st['mean_cameras_div'] == 2.0


def test_build_report_creates_summary_csv_and_zip(tmp_path):
    root = tmp_path / 'run'
    root.mkdir()
    atomic_json(root / 'run.json', dict(schema='internvl-div-ablation-v1', configs=list(CONFIG_NAMES), k=64, batch_size=2, count=4))
    atomic_json(root / 'div_ablation_stats.json', dict(count=4, configs={c: dict(k0=k0) for c, _, k0 in CONFIG_SPECS}))
    for cname in CONFIG_NAMES:
        bdir = root / 'configs' / cname / 'batches'
        bdir.mkdir(parents=True)
        np.save(root / 'configs' / cname / 'selection.npy', np.zeros((4, 64), dtype=np.uint16))
        for s in (2, 0):
            atomic_jsonl(bdir / f'batch_{s:06d}.jsonl', [
                dict(eval_id=s, prediction='a car', reference='a car'),
                dict(eval_id=s + 1, prediction='a bus', reference='a bus'),
            ])
            atomic_json(bdir / f'batch_{s:06d}.timing.json', dict(elapsed_s=1.25))

    def fake_score(preds, count):
        assert [p['eval_id'] for p in preds] == [0, 1, 2, 3]
        return dict(metrics={'BLEU-1': 0.65, 'BLEU-4': 0.51, 'CIDEr': 3.45})

    res = build_report(root, score_fn=fake_score)
    rows = res['summary']['results']
    assert [r['name'] for r in rows] == list(CONFIG_NAMES)
    assert [r['k0'] for r in rows] == [48, 56, 48, 56]
    assert rows[0]['elapsed_s'] == 2.5
    with zipfile.ZipFile(root / 'div_ablation_results.zip') as zf:
        names = set(zf.namelist())
    assert {'div_ablation_summary.json', 'div_ablation_summary.csv', 'run.json', 'div_ablation_stats.json'} <= names
    for cname in CONFIG_NAMES:
        assert f'configs/{cname}/predictions.jsonl' in names
        assert f'configs/{cname}/selection.npy' in names


def test_notebook_valid_and_wired():
    nb = json.loads((REPO / 'notebooks/kaggle_internvl_div_ablation_benchmark.ipynb').read_text(encoding='utf-8'))
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(code) == 5
    for src in code:
        ast.parse(src)
    full = '\n'.join(code)
    assert 'internvl_div_ablation/requirements.txt' in full
    assert 'prepare_div_ablation_run' in full and 'run_benchmark' in full
    assert "PRIORTR_EXPORT_INPUT = '/kaggle/input/datasets/huynguyn12123/prior-s/prior_q.npy'" in full
    assert 'hf_' not in full.lower().replace('hf_token', '')
