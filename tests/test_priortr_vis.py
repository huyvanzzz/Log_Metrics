"""CPU-only unit tests for the isolated internvl_priortr_vis package."""
import ast
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pytest

from internvl_priortr_vis import (
    CAMERA_KEYS,
    GRID_2X3_LAYOUT,
    IMAGE_TOKEN_ID,
    IMG_END_TOKEN_ID,
    PRIORTR_EPS,
    VISUAL_TOKENS,
    ImageResolver,
    build_2x3_composite,
    compute_priortr_scores,
    plot_layers_block,
    plot_raw_sample,
    resolve_priortr_positions,
)


class _DummyTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab

    def decode(self, ids):
        return ''.join(self.vocab[int(i)] for i in ids)


def test_compute_priortr_scores_matches_official_formula():
    rng = np.random.default_rng(7)
    raw_q = rng.uniform(0.0, 1.0, size=(24, VISUAL_TOKENS)).astype(np.float32)
    raw_p = rng.uniform(0.0, 1.0, size=(24, VISUAL_TOKENS)).astype(np.float32)

    out = compute_priortr_scores(raw_q, raw_p)
    assert set(out) == {'Q', 'P', 'S', 'S_pos'}
    for k, v in out.items():
        assert v.shape == (24, VISUAL_TOKENS)
        assert v.dtype == np.float32
        assert np.isfinite(v).all()

    np.testing.assert_allclose(out['Q'].sum(axis=-1), np.ones(24), atol=1e-5)
    np.testing.assert_allclose(out['P'].sum(axis=-1), np.ones(24), atol=1e-5)
    expected_s = out['P'] * np.log((out['P'] + PRIORTR_EPS) / (out['Q'] + PRIORTR_EPS))
    np.testing.assert_allclose(out['S'], expected_s, atol=1e-6, rtol=1e-5)
    np.testing.assert_array_equal(out['S_pos'], np.maximum(out['S'], 0.0))


def test_compute_priortr_scores_handles_zeros():
    raw_q = np.zeros((2, 16), dtype=np.float32)
    raw_p = np.zeros((2, 16), dtype=np.float32)
    raw_p[:, 3] = 1.0
    out = compute_priortr_scores(raw_q, raw_p)
    assert np.isfinite(out['S']).all()
    assert (out['S_pos'][:, 3] > 0).all()


def test_resolve_priortr_positions_exact_newline_and_question_slice():
    # Build a synthetic 6-camera token sequence: prefix + 6*(<img> + 256*<IMG_CONTEXT> + </img> + \n) + question
    tok = _DummyTokenizer({
        1: '<s>',
        10: 'prefix',
        92544: '<img>',
        IMAGE_TOKEN_ID: '<IMG_CONTEXT>',
        IMG_END_TOKEN_ID: '</img>',
        364: '\n',
        100: 'What',
        101: '?',
    })
    ids = [1, 10]
    for _ in range(6):
        ids.extend([92544] + [IMAGE_TOKEN_ID] * 256 + [IMG_END_TOKEN_ID, 364])
    ids.extend([100, 101])

    img_pos, img_end, prior_pos, post_pos = resolve_priortr_positions(ids, tok)
    assert len(img_pos) == VISUAL_TOKENS
    assert ids[img_end] == IMG_END_TOKEN_ID
    assert prior_pos == img_end + 1
    assert tok.decode([ids[prior_pos]]) == '\n'
    assert post_pos == list(range(img_end, len(ids)))


def test_resolve_priortr_positions_rejects_non_newline_anchor():
    tok = _DummyTokenizer({
        IMAGE_TOKEN_ID: '<IMG_CONTEXT>',
        IMG_END_TOKEN_ID: '</img>',
        200: '\nWhat',
    })
    ids = [IMAGE_TOKEN_ID] * VISUAL_TOKENS + [IMG_END_TOKEN_ID, 200]
    with pytest.raises(ValueError, match='pure newline'):
        resolve_priortr_positions(ids, tok)


def test_image_resolver_strips_data_prefix_locally(tmp_path: Path):
    rel = Path('nuscenes/samples/CAM_FRONT/test_cam.jpg')
    target = tmp_path / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (16, 16), color=(10, 20, 30)).save(target)

    resolver = ImageResolver(str(tmp_path))
    assert resolver.resolve('data/nuscenes/samples/CAM_FRONT/test_cam.jpg') == target.resolve()


def test_2x3_composite_and_vertical_8layer_block(tmp_path: Path):
    # Distinct solid colors per camera to verify exact 2x3 placement
    colors = {
        'Front': (255, 0, 0),
        'Front-Left': (0, 255, 0),
        'Front-Right': (0, 0, 255),
        'Back': (255, 255, 0),
        'Back-Left': (255, 0, 255),
        'Back-Right': (0, 255, 255),
    }
    images = {cam: Image.new('RGB', (32, 32), color=colors[cam]) for cam in CAMERA_KEYS}
    comp = build_2x3_composite(images, scores_1536=None, tile_size=20, border=2)
    assert comp.shape == (2 * 20 + 2, 3 * 20 + 4, 3)
    # Check center pixel of each tile matches GRID_2X3_LAYOUT
    for r, row_specs in enumerate(GRID_2X3_LAYOUT):
        for c, (cam_name, _cam_idx, _short) in enumerate(row_specs):
            cy = r * 22 + 10
            cx = c * 22 + 10
            np.testing.assert_array_equal(comp[cy, cx], np.array(colors[cam_name], dtype=np.uint8))

    # Verify 8-layer vertical block plotting (8 rows x 3 cols)
    rng = np.random.default_rng(0)
    maps = compute_priortr_scores(
        rng.uniform(0.01, 1.0, size=(24, VISUAL_TOKENS)).astype(np.float32),
        rng.uniform(0.01, 1.0, size=(24, VISUAL_TOKENS)).astype(np.float32),
    )
    result = {
        'sample_index': 0,
        'sample_id': 'sample-0',
        'question': 'What objects are ahead?',
        'answer': 'A car.',
        'images': images,
        **maps,
    }
    fig_raw = plot_raw_sample(result, tile_size=20, show=False)
    plt.close(fig_raw)

    out_png = tmp_path / 'layers_0_7.png'
    fig = plot_layers_block(result, range(0, 8), tile_size=20, save_path=out_png, show=False)
    assert len(fig.axes) == 8 * 3
    assert out_png.is_file() and out_png.stat().st_size > 0
    plt.close(fig)


def test_kaggle_notebook_json_and_syntax():
    nb_path = Path('notebooks/kaggle_internvl_priortr_visualization.ipynb')
    nb = json.loads(nb_path.read_text(encoding='utf-8'))
    code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(code_cells) == 6
    for cell in code_cells:
        ast.parse(''.join(cell['source']))
