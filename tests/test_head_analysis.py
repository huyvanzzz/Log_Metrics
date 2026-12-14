"""Unit tests for isolated internvl_head_analysis package (Plan v2)."""
import importlib.util
import json
import math
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use('Agg')
import numpy as np
from PIL import Image
import pytest

from internvl_head_analysis import collector as head_collector
from internvl_head_analysis.config import (
    CAMERA_KEYS,
    DEFAULT_CONFIG,
    NUM_HEADS,
    NUM_KV_HEADS,
    NUM_LAYERS,
    QUERIES,
    SPLITS,
    VISUAL_TOKENS,
    validate_config,
)
from internvl_head_analysis.data import enrich_query_positions, select_analysis_splits
from internvl_head_analysis.metrics import (
    SplitAccumulator,
    build_bbox_masks,
    compute_spatial_entropy,
    rank_heads,
)
from internvl_head_analysis.plotting import (
    export_sample_visuals,
    generate_all_summary_figures,
    plot_layer_16_heads_grid,
    plot_top_vs_bias_heads,
)
from internvl_head_analysis.runtime import execute_head_analysis, pack_samples_zip


class _DummyTokenizer:
    def convert_tokens_to_ids(self, tok):
        return {'</img>': 92545, '<IMG_CONTEXT>': 92546}[tok]

    def decode(self, ids):
        return {100: '\n', 101: 'hello', 92545: '</img>'}.get(ids[0], 'x')


def test_default_config_validates_and_has_expected_constants():
    assert NUM_LAYERS == 24
    assert NUM_HEADS == 16
    assert NUM_KV_HEADS == 8
    assert VISUAL_TOKENS == 1536
    assert CAMERA_KEYS == ('Front', 'Front-Left', 'Front-Right', 'Back', 'Back-Left', 'Back-Right')
    assert QUERIES == ('Q', 'P_last', 'P_mean')
    assert SPLITS == ('with_coords', 'without_coords', 'random_test')

    cfg = validate_config(dict(DEFAULT_CONFIG))
    assert cfg['layer_ids'] == list(range(24))
    assert cfg['n_with_coords'] == 749
    assert cfg['n_without_coords'] == 210
    assert cfg['n_random_test'] == 15858
    assert cfg['n_spatial_entropy'] == 749
    assert cfg['batch_size'] == 8


def test_validate_config_rejects_invalid_layers_and_counts():
    with pytest.raises(ValueError, match='layer_ids'):
        validate_config(dict(DEFAULT_CONFIG, layer_ids=[0, 24]))
    with pytest.raises(ValueError, match='duplicate'):
        validate_config(dict(DEFAULT_CONFIG, layer_ids=[10, 10]))
    with pytest.raises(ValueError, match='n_spatial_entropy'):
        validate_config(dict(DEFAULT_CONFIG, n_with_coords=10, n_spatial_entropy=20))


def test_enrich_query_positions_extracts_exact_anchors():
    rows = [
        {
            'eval_id': 0,
            'input_ids': [1, 92546, 92546, 92545, 100, 101, 102],
            'image_positions': [1, 2],
        }
    ]
    enriched = enrich_query_positions(rows, _DummyTokenizer())
    r = enriched[0]
    assert r['img_end'] == 3
    assert r['prior_pos'] == 4
    assert r['last_pos'] == 6
    assert r['posterior_positions'] == [3, 4, 5, 6]


def test_select_analysis_splits_disjoint_camera_balanced_and_validates_ids():
    all_rows = [{'eval_id': i, 'sample_id': f'test-{i}', 'question': f'q{i}'} for i in range(100)]
    wc_rows = [
        {
            'eval_id': i,
            'sample_id': f'test-{i}',
            'targets': [{'camera': CAMERA_KEYS[i % 6], 'bbox': [10, 10, 100, 100], 'image_size': [1600, 900]}],
        }
        for i in range(36)
    ]
    wo_rows = [
        {
            'eval_id': 36 + i,
            'sample_id': f'test-{36 + i}',
            'targets': [{'camera': CAMERA_KEYS[i % 6], 'bbox': [10, 10, 100, 100], 'image_size': [1600, 900]}],
        }
        for i in range(12)
    ]
    splits = select_analysis_splits(
        all_rows,
        wc_rows,
        wo_rows,
        n_with_coords=18,
        n_without_coords=10,
        n_random_test=20,
        n_spatial_entropy=12,
        seed=42,
    )
    assert len(splits['with_coords']) == 18
    assert len(splits['without_coords']) == 10
    assert len(splits['random_test']) == 20
    assert len(splits['spatial_entropy']) == 12
    assert set(splits['spatial_entropy']).issubset(set(splits['with_coords']))
    assert set(splits['random_test']).isdisjoint(set(splits['with_coords']))
    assert set(splits['random_test']).isdisjoint(set(splits['without_coords']))

    wc_cam = {r['eval_id']: r['targets'][0]['camera'] for r in wc_rows}
    counts = {c: 0 for c in CAMERA_KEYS}
    for eid in splits['spatial_entropy']:
        counts[wc_cam[eid]] += 1
    assert all(v == 2 for v in counts.values())

    bad_wc = [dict(wc_rows[0], sample_id='wrong-id')]
    with pytest.raises(ValueError, match='sample_id mismatch'):
        select_analysis_splits(
            all_rows, bad_wc, wo_rows, n_with_coords=1, n_without_coords=1, n_random_test=1, n_spatial_entropy=1
        )


def test_build_bbox_masks_handles_normal_and_tiny_bboxes():
    normal_target = [{'camera': 'Front', 'bbox': [0.0, 0.0, 100.0, 56.25], 'image_size': [1600, 900]}]
    peak_mask, cell_mask, reachable, cell_count = build_bbox_masks(normal_target)
    assert reachable is True
    assert bool(peak_mask[0]) is True
    assert bool(cell_mask[0]) is True
    assert cell_count >= 1

    tiny_target = [{'camera': 'Front', 'bbox': [1.0, 1.0, 5.0, 5.0], 'image_size': [1600, 900]}]
    peak_mask2, cell_mask2, reachable2, cell_count2 = build_bbox_masks(tiny_target)
    assert reachable2 is False
    assert not peak_mask2.any()
    assert bool(cell_mask2[0]) is True
    assert cell_count2 == 1


def test_compute_spatial_entropy_single_two_clusters_and_flat():
    m1 = np.zeros(1536, dtype=np.float32)
    m1[0] = 0.6
    m1[1] = 0.4
    assert compute_spatial_entropy(m1) == pytest.approx(0.0, abs=1e-6)

    m2 = np.zeros(1536, dtype=np.float32)
    m2[0] = 0.5
    m2[256] = 0.5
    assert compute_spatial_entropy(m2) == pytest.approx(math.log(2.0), abs=1e-5)

    m_flat = np.full(1536, 1.0 / 1536.0, dtype=np.float32)
    assert math.isnan(compute_spatial_entropy(m_flat))


def test_split_accumulator_dead_head_guard_and_rank_heads():
    acc = SplitAccumulator(num_layers=2, num_heads=4, has_localization=True, track_spatial=True)
    targets_s0 = [{'camera': 'Front', 'bbox': [0.0, 0.0, 100.0, 56.25], 'image_size': [1600, 900]}]
    targets_s1 = [{'camera': 'Front-Left', 'bbox': [0.0, 0.0, 100.0, 56.25], 'image_size': [1600, 900]}]

    for target_tok, targets in ((0, targets_s0), (256, targets_s1)):
        raw_q = np.full((2, 4, 1536), 0.2 / 1536.0, dtype=np.float32)
        raw_p = np.full((2, 4, 1536), 0.2 / 1536.0, dtype=np.float32)
        raw_p[0, 0, :] = 0.0
        raw_p[0, 0, target_tok] = 0.8
        raw_q[1, 3, :] = 0.0
        raw_q[1, 3, 1535] = 0.9
        raw_p[1, 3, :] = 0.0
        raw_p[1, 3, 1535] = 0.9
        raw_q[0, 2, :] = 0.0
        raw_p[0, 2, :] = 0.0

        acc.update(
            raw_visual={'Q': raw_q, 'P_last': raw_p, 'P_mean': raw_p},
            targets=targets,
            compute_spatial=True,
        )

    res = acc.finalize()
    assert res['P_last']['peak_acc_reachable'][0, 0] == pytest.approx(1.0)
    assert res['P_last']['visual_mass_mean'][0, 0] == pytest.approx(0.8, abs=1e-5)
    assert res['P_last']['spatial_entropy_mean'][0, 0] == pytest.approx(0.0, abs=1e-5)
    assert res['P_last']['kl_from_q_mean'][0, 0] > 5.0

    assert res['P_last']['positional_bias'][1, 3] == pytest.approx(1.0, abs=1e-5)
    assert res['P_last']['kl_from_q_mean'][1, 3] == pytest.approx(0.0, abs=1e-5)

    assert res['P_last']['visual_mass_mean'][0, 2] == pytest.approx(0.0)
    assert res['P_last']['token_entropy_mean'][0, 2] == pytest.approx(1.0, abs=1e-4)
    assert res['P_last']['positional_bias'][0, 2] == pytest.approx(0.0, abs=1e-4)
    assert res['P_last']['zero_mass_count'][0, 2] == 2

    # Simulate diverse random_test where localization head (0, 0) spreads across many positions
    # while sink head (1, 3) stays fixed on token 1535
    rnd_res = {
        'P_last': {
            'positional_bias': np.array(
                [[0.15, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32
            ),
            'kl_from_q_mean': np.array(
                [[4.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32
            ),
        }
    }
    ranking = rank_heads(
        with_coords_summary=res,
        random_test_summary=rnd_res,
        layer_ids=[10, 11],
        query='P_last',
        top_k=2,
    )
    assert ranking['localization_heads'][0]['layer'] == 10
    assert ranking['localization_heads'][0]['head'] == 0
    assert ranking['bias_sink_heads'][0]['layer'] == 11
    assert ranking['bias_sink_heads'][0]['head'] == 3


def test_collector_module_imports_cleanly_without_eager_torch():
    assert hasattr(head_collector, 'PerHeadAttentionObserver')
    assert hasattr(head_collector, 'collect_per_head_attention')


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason='torch not installed in local CPU venv')
def test_per_head_attention_observer_preserves_all_heads():
    import torch

    class _FakeRotary(torch.nn.Module):
        def forward(self, x, seq_len=None):
            t = seq_len or x.shape[-2]
            return torch.ones((1, 1, t, x.shape[-1])), torch.zeros((1, 1, t, x.shape[-1]))

    class _FakeAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_key_value_groups = 2
            self.num_key_value_heads = 2
            self.head_dim = 4
            self.max_position_embeddings = 32
            self.wqkv = torch.nn.Linear(16, 2 * (2 + 2) * 4, bias=False)
            self.rotary_emb = _FakeRotary()

        def forward(self, hidden_states, position_ids=None, past_key_value=None):
            _ = self.wqkv(hidden_states)
            return hidden_states

    def _apply_rotary(q, k, cos, sin, position_ids=None):
        return q, k

    def _repeat_kv(k, g):
        return k.repeat_interleave(g, dim=1)

    class _FakeLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = _FakeAttn()

        def forward(self, x, position_ids=None):
            return self.attention(x, position_ids=position_ids)

    class _FakeInner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_FakeLayer(), _FakeLayer()])

        def forward(self, inputs_embeds=None, attention_mask=None, position_ids=None, **kwargs):
            x = inputs_embeds
            for layer in self.layers:
                x = layer(x, position_ids=position_ids)
            return x

    class _FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _FakeInner()

    model = _FakeModel()
    batch = {
        'inputs_embeds': torch.randn(1, 8, 16),
        'attention_mask': torch.ones(1, 8, dtype=torch.long),
        'position_ids': torch.arange(8)[None],
    }
    out = head_collector.collect_per_head_attention(
        model,
        batch,
        image_positions=[[1, 2, 3]],
        prior_positions=[[5]],
        last_positions=[[7]],
        posterior_positions=[[4, 5, 6, 7]],
        layer_ids=[0, 1],
        rotary_ops=(_apply_rotary, _repeat_kv),
    )
    for key in ('Q', 'P_last', 'P_mean'):
        assert out[key].shape == (1, 2, 4, 3)
        assert torch.isfinite(out[key]).all()
        assert (out[key] >= 0).all()
        assert (out[key].sum(-1) <= 1.0001).all()


def _dummy_split_summary(num_layers=4, num_heads=16, has_loc=True, has_sp=True):
    rng = np.random.Generator(np.random.PCG64(7))
    out = {'count': 20, 'reachable_count': 18, 'spatial_sample_count': 20 if has_sp else 0}
    for q in QUERIES:
        entry = {
            'visual_mass_mean': rng.uniform(0.05, 0.8, (num_layers, num_heads)).astype(np.float32),
            'visual_mass_std': rng.uniform(0.01, 0.1, (num_layers, num_heads)).astype(np.float32),
            'zero_mass_count': np.zeros((num_layers, num_heads), dtype=np.int32),
            'token_entropy_mean': rng.uniform(0.2, 0.9, (num_layers, num_heads)).astype(np.float32),
            'token_entropy_std': rng.uniform(0.01, 0.1, (num_layers, num_heads)).astype(np.float32),
            'positional_bias': rng.uniform(0.05, 0.9, (num_layers, num_heads)).astype(np.float32),
            'mean_map': np.full((num_layers, num_heads, 1536), 1.0 / 1536.0, dtype=np.float32),
        }
        if q in ('P_last', 'P_mean'):
            entry['kl_from_q_mean'] = rng.uniform(0.1, 3.0, (num_layers, num_heads)).astype(np.float32)
            entry['kl_from_q_std'] = rng.uniform(0.05, 0.5, (num_layers, num_heads)).astype(np.float32)
        if has_loc:
            entry['peak_acc_all'] = rng.uniform(0.0, 0.6, (num_layers, num_heads)).astype(np.float32)
            entry['peak_acc_reachable'] = rng.uniform(0.0, 0.65, (num_layers, num_heads)).astype(np.float32)
            entry['in_bbox_energy_norm'] = rng.uniform(0.01, 0.4, (num_layers, num_heads)).astype(np.float32)
            entry['in_bbox_energy_raw'] = rng.uniform(0.005, 0.2, (num_layers, num_heads)).astype(np.float32)
            entry['bbox_lift'] = rng.uniform(0.5, 25.0, (num_layers, num_heads)).astype(np.float32)
        if has_sp:
            entry['spatial_entropy_mean'] = rng.uniform(0.0, 2.5, (num_layers, num_heads)).astype(np.float32)
            entry['spatial_entropy_valid_count'] = np.full((num_layers, num_heads), 20, dtype=np.int32)
        out[q] = entry
    return out


def test_summary_and_interactive_plots_render_pngs(tmp_path: Path):
    wc = _dummy_split_summary(num_layers=4, has_loc=True, has_sp=True)
    wo = _dummy_split_summary(num_layers=4, has_loc=True, has_sp=False)
    rnd = _dummy_split_summary(num_layers=4, has_loc=False, has_sp=False)
    layer_ids = [10, 11, 12, 13]
    ranking = {
        'P_last': rank_heads(with_coords_summary=wc, random_test_summary=rnd, layer_ids=layer_ids, query='P_last', top_k=6),
        'P_mean': rank_heads(with_coords_summary=wc, random_test_summary=rnd, layer_ids=layer_ids, query='P_mean', top_k=6),
    }

    paths = generate_all_summary_figures(
        splits_summary={'with_coords': wc, 'without_coords': wo, 'random_test': rnd},
        ranking=ranking,
        layer_ids=layer_ids,
        output_dir=tmp_path / 'figures',
    )
    assert len(paths) == 9
    for p in paths:
        assert p.is_file() and p.stat().st_size > 1000

    images = {cam: Image.new('RGB', (64, 64), color=(120, 140, 160)) for cam in CAMERA_KEYS}
    sample_result = {
        'sample_index': 7,
        'sample_id': 'test-7',
        'question': 'What is the visual description of <c5,CAM_FRONT_RIGHT,1218.3,476.7>?',
        'images': images,
        'targets': [{'camera': 'Front-Right', 'bbox': [10.0, 10.0, 40.0, 40.0], 'image_size': [64, 64], 'description': 'White sedan.'}],
        'layer_ids': layer_ids,
        'P_last': np.full((4, 16, 1536), 0.3 / 1536.0, dtype=np.float32),
        'P_mean': np.full((4, 16, 1536), 0.3 / 1536.0, dtype=np.float32),
        'Q': np.full((4, 16, 1536), 0.3 / 1536.0, dtype=np.float32),
    }
    p_grid = tmp_path / 'grid16.png'
    plot_layer_16_heads_grid(sample_result, layer_id=11, query='P_last', tile_size=40, save_path=p_grid, show=False)
    assert p_grid.is_file() and p_grid.stat().st_size > 1000

    p_top = tmp_path / 'top_vs_bias.png'
    plot_top_vs_bias_heads(sample_result, ranking['P_last'], query='P_last', top_k=4, tile_size=40, save_path=p_top, show=False)
    assert p_top.is_file() and p_top.stat().st_size > 1000


def test_execute_head_analysis_exports_json_npz_figures_and_zip(tmp_path: Path):
    rows = [
        {
            'eval_id': i,
            'sample_id': f'test-{i}',
            'question': f'Question {i}',
            'input_ids': [1, 92546, 92545, 100, 101],
            'image_positions': list(range(1536)),
            'img_end': 1536,
            'prior_pos': 1537,
            'last_pos': 1539,
            'posterior_positions': [1536, 1537, 1538, 1539],
            'feature_index': 0,
        }
        for i in range(12)
    ]
    targets_by_id = {
        i: [{'camera': CAMERA_KEYS[i % 6], 'bbox': [0.0, 0.0, 150.0, 90.0], 'image_size': [1600, 900]}]
        for i in range(8)
    }
    splits = {
        'with_coords': [0, 1, 2, 3],
        'without_coords': [4, 5, 6, 7],
        'random_test': [8, 9, 10, 11],
        'spatial_entropy': [0, 1],
    }

    def fake_fuse(model, batch_rows, projected):
        return {'attention_mask': np.ones((len(batch_rows), 1540), dtype=np.int64)}

    def fake_collect(model, fused, *, image_positions, prior_positions, last_positions, posterior_positions, layer_ids, query_chunk_size):
        bsz = len(image_positions)
        nl = len(layer_ids)
        base = np.full((bsz, nl, 16, 1536), 0.25 / 1536.0, dtype=np.float32)
        base[:, 0, 0, :] = 0.0
        base[:, 0, 0, 0] = 0.75
        return {'Q': base.copy(), 'P_last': base.copy(), 'P_mean': base.copy(), 'layer_ids': list(layer_ids)}

    out_dir = tmp_path / 'head_out'
    result = execute_head_analysis(
        rows=rows,
        splits=splits,
        targets_by_id=targets_by_id,
        layer_ids=[10, 11],
        output_dir=out_dir,
        model=None,
        reader=[np.zeros((6, 256, 2048), dtype=np.float16)],
        batch_size=2,
        run_metadata={'adapter_repo': '', 'seed': 42},
        operations={'fuse': fake_fuse, 'collect': fake_collect},
    )

    for fname in ('run_config.json', 'selected_splits.json', 'head_metrics.json', 'head_ranking.json', 'head_arrays.npz', 'head_analysis_results.zip'):
        assert (out_dir / fname).is_file()

    metrics_json = json.loads((out_dir / 'head_metrics.json').read_text(encoding='utf-8'))
    assert metrics_json['layer_ids'] == [10, 11]
    assert metrics_json['splits']['with_coords']['count'] == 4
    assert metrics_json['splits']['with_coords']['spatial_sample_count'] == 2

    with zipfile.ZipFile(out_dir / 'head_analysis_results.zip', 'r') as zf:
        names = set(zf.namelist())
        assert 'run_config.json' in names
        assert 'head_metrics.json' in names
        assert 'head_ranking.json' in names
        assert 'head_arrays.npz' in names
        assert 'figures/01_visual_mass.png' in names
        assert 'figures/09_cross_split_consistency.png' in names
    assert result['zip_path'] == str(out_dir / 'head_analysis_results.zip')


def test_export_sample_visuals_and_pack_samples_zip(tmp_path: Path):
    layer_ids = [15, 16, 17]
    wc = _dummy_split_summary(num_layers=3, has_loc=True, has_sp=True)
    rnd = _dummy_split_summary(num_layers=3, has_loc=False, has_sp=False)
    ranking_p_last = rank_heads(
        with_coords_summary=wc, random_test_summary=rnd, layer_ids=layer_ids, query='P_last', top_k=6
    )
    images = {cam: Image.new('RGB', (64, 64), color=(120, 140, 160)) for cam in CAMERA_KEYS}
    sample_result = {
        'sample_index': 7,
        'sample_id': 'test-7',
        'question': 'What is the visual description of <c5,CAM_FRONT_RIGHT,1218.3,476.7>?',
        'answer': 'White sedan.',
        'images': images,
        'targets': [{'camera': 'Front-Right', 'bbox': [10.0, 10.0, 40.0, 40.0], 'image_size': [64, 64], 'description': 'White sedan.'}],
        'layer_ids': layer_ids,
        'P_last': np.full((3, 16, 1536), 0.3 / 1536.0, dtype=np.float32),
        'P_mean': np.full((3, 16, 1536), 0.3 / 1536.0, dtype=np.float32),
        'Q': np.full((3, 16, 1536), 0.3 / 1536.0, dtype=np.float32),
    }

    samples_dir = tmp_path / 'samples'
    out_sample = export_sample_visuals(
        sample_result,
        ranking_p_last,
        samples_dir,
        inspect_layers=(15, 16, 17),
        query='P_last',
        top_k=4,
        tile_size=40,
    )
    expected_files = ('raw_bbox.png', 'L15_16heads.png', 'L16_16heads.png', 'L17_16heads.png', 'top4_vs_bias4.png', 'metadata.json')
    for fname in expected_files:
        assert (out_sample / fname).is_file()

    zip_path = pack_samples_zip(samples_dir, tmp_path / 'head_analysis_samples.zip')
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, 'r') as zf:
        names = set(zf.namelist())
        for fname in expected_files:
            assert f'sample_00007/{fname}' in names
