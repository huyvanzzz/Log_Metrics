"""CPU-only unit tests for the isolated internvl_priortr_scores package."""
import ast
import json
from pathlib import Path

import numpy as np

from internvl_priortr_scores import (
    METRICS,
    PriorTRShard,
    bundle_exports,
    bundle_figures,
    compute_priortr_batch,
    plot_all_summaries,
    shard_indices,
)
from internvl_priortr_scores.storage import finalize_priortr_exports


def test_shard_indices_splits_16817_evenly():
    s0 = shard_indices(16817, 0, 2)
    s1 = shard_indices(16817, 1, 2)
    assert len(s0) == 8409
    assert len(s1) == 8408
    assert s0 + s1 == list(range(16817))


def test_compute_priortr_batch_and_shard_finalize_and_plot(tmp_path: Path):
    count, layers, visual = 10, 24, 1536
    config = dict(
        output=str(tmp_path),
        count=count,
        layers=list(range(layers)),
        visual_tokens=visual,
        shards=2,
        fingerprint='test-fp-001',
    )
    rng = np.random.default_rng(42)
    raw_q = rng.uniform(0.001, 1.0, size=(count, layers, visual)).astype(np.float32)
    raw_p = rng.uniform(0.001, 1.0, size=(count, layers, visual)).astype(np.float32)

    for rank in (0, 1):
        idx = shard_indices(count, rank, 2)
        shard = PriorTRShard(config, rank)
        batch = compute_priortr_batch(raw_q[idx], raw_p[idx])
        shard.commit(0, batch)
        # Re-open shard to verify resume & checksum validation
        reopened = PriorTRShard(config, rank)
        assert reopened.done == set(range(len(idx)))

    rows = [dict(sample_id=f's-{i}', eval_id=i) for i in range(count)]
    summary = finalize_priortr_exports(config, rows, metadata={'test': True})
    assert summary['questions'] == count
    for name in METRICS:
        arr = np.load(tmp_path / 'export' / f'{name}.npy', allow_pickle=False)
        assert arr.shape == (count, layers, visual)
        assert arr.dtype == np.float16
        assert np.isfinite(arr).all()

    figs = plot_all_summaries(tmp_path, dpi=72)
    assert set(figs) == {'prior_q', 'posterior_p', 'priortr_s_pos'}
    for paths in figs.values():
        assert len(paths) == 6  # 3 figures x (png + pdf)
        for p in paths:
            assert Path(p).is_file() and Path(p).stat().st_size > 0

    zip_path = bundle_figures(tmp_path)
    assert zip_path.is_file() and zip_path.stat().st_size > 0
    exports_zip = bundle_exports(tmp_path, cleanup_shards=True)
    assert exports_zip.is_file() and exports_zip.stat().st_size > 0
    assert not (tmp_path / 'shards').exists()


def test_full_test_notebook_json_and_syntax():
    nb = json.loads(Path('notebooks/kaggle_internvl_priortr_full_test.ipynb').read_text(encoding='utf-8'))
    code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(code_cells) == 8
    for cell in code_cells:
        ast.parse(''.join(cell['source']))
