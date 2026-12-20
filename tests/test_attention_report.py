import json
import math
from pathlib import Path
import zipfile

import numpy as np
import pytest

from drivelmm_o1 import attention_report as report
from drivelmm_o1.data import CAMERAS as DATA_CAMERAS

V = report.IMAGE_TOKENS


def make_array(samples=7, layers=5, seed=0):
    rng = np.random.default_rng(seed)
    raw = rng.random((samples, layers, V)).astype(np.float32) ** 3
    mass = rng.uniform(0.02, 0.3, size=(samples, layers, 1)).astype(np.float32)
    return raw / raw.sum(-1, keepdims=True) * mass


def save(tmp_path, array, name='attn_last.npy'):
    path = tmp_path / name
    np.save(path, array)
    return path


def test_entropy_extremes_and_scale_invariance():
    uniform = np.full((2, V), 0.0001)
    assert np.allclose(report.normalized_entropy(uniform), 1.0)
    onehot = np.zeros((2, V))
    onehot[:, 17] = 0.2
    assert np.allclose(report.normalized_entropy(onehot), 0.0)
    values = np.random.default_rng(1).random((3, V))
    assert np.allclose(report.normalized_entropy(values), report.normalized_entropy(values * 0.013))     # only the shape of the distribution counts
    half = np.zeros(V)
    half[:2] = 0.1
    assert np.isclose(report.normalized_entropy(half), math.log(2) / math.log(V))


def test_summary_matches_a_direct_computation():
    array = make_array()
    stats = report.summarize(array, chunk=3)
    direct_mean = array.astype(np.float64).mean(0)
    assert np.allclose(stats['mean_map'], direct_mean)
    per_token = array.astype(np.float64).mean(-1)                         # [samples, layers]
    assert np.allclose(stats['attention_mean'], per_token.mean(0)) and np.allclose(stats['attention_std'], per_token.std(0))
    entropies = np.array([[-(p / p.sum() * np.log(p / p.sum())).sum() / math.log(V) for p in sample.astype(np.float64)] for sample in array])
    assert np.allclose(stats['entropy_mean'], entropies.mean(0)) and np.allclose(stats['entropy_std'], entropies.std(0))
    assert stats['samples'] == 7 and stats['layers'] == 5
    assert 0 <= stats['entropy_mean'].min() and stats['entropy_mean'].max() <= 1


def test_chunk_size_does_not_change_the_result():
    array = make_array(samples=10)
    a, b = report.summarize(array, chunk=1), report.summarize(array, chunk=10)
    for key in ('mean_map', 'attention_mean', 'attention_std', 'entropy_mean', 'entropy_std'):
        assert np.allclose(a[key], b[key])


def test_layer_count_comes_from_the_file():
    stats = report.summarize(make_array(samples=3, layers=32))
    assert stats['mean_map'].shape == (32, V) and stats['entropy_mean'].shape == (32,)


@pytest.mark.parametrize('breakage, text', [
    ('nan', 'NaN'), ('negative', 'negative'), ('empty', 'no attention at all'), ('mass', 'adds up to'),
])
def test_unusable_rows_stop_the_run(tmp_path, breakage, text):
    array = make_array()
    if breakage == 'nan':
        array[2, 1, 5] = np.nan
    elif breakage == 'negative':
        array[2, 1, 5] = -0.001
    elif breakage == 'empty':
        array[4:] = 0                                              # what an unfinished run leaves behind
    else:
        array[3, 0] *= 1000
    with pytest.raises(report.AttentionError, match=text):
        report.summarize(array, chunk=2)
    path = save(tmp_path, array)
    assert report.main(['--attn', str(path), '--out', str(tmp_path / 'out')]) == 2
    assert not (tmp_path / 'out' / 'attention_attn_last' / 'summary.json').exists()


def test_shape_and_dtype_are_checked(tmp_path):
    for bad in (np.zeros((4, V), np.float32), np.zeros((4, 3, 10), np.float32), np.zeros((4, 3, V), np.int32)):
        with pytest.raises(report.AttentionError):
            report.load_attention(save(tmp_path, bad, 'bad.npy'))
    with pytest.raises(report.AttentionError):
        report.load_attention(tmp_path / 'missing.npy')


def test_camera_order_is_the_order_of_the_images():
    assert report.CAMERAS == DATA_CAMERAS and len(report.CAMERAS) * report.TOKENS_PER_CAMERA == V and report.GRID ** 2 == report.TOKENS_PER_CAMERA


def test_run_writes_figures_numbers_and_zip(tmp_path):
    array = make_array(samples=6, layers=6)
    path = save(tmp_path, array, 'attn_mean.npy')
    folder, zip_path, summary = report.run(path, tmp_path / 'out', chunk=4, log=lambda *_: None)
    assert folder.name == 'attention_attn_mean' and zip_path.name == 'attention_attn_mean.zip'
    for name in ('curves', 'token_atlas', 'spatial_atlas', 'layer_histogram'):
        for ext in ('png', 'pdf'):
            assert (folder / 'figures' / f'{name}.{ext}').stat().st_size > 1000
    saved = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    assert saved == json.loads(json.dumps(summary)) and saved['samples'] == 6 and saved['layers'] == 6
    assert 'averaged map' in saved['note'] and len(saved['entropy_mean']) == 6 and saved['file'] == 'attn_mean.npy' and len(saved['sha256']) == 64
    numbers = np.load(folder / 'summary.npz')
    assert numbers['mean_map'].shape == (6, V) and np.allclose(numbers['entropy_mean'], saved['entropy_mean'])
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
    assert 'attention_attn_mean/summary.json' in names and 'attention_attn_mean/figures/curves.png' in names
    assert report.label_and_note('x/attn_last.npy')[1] == report.NOTES['attn_last'] and report.label_and_note('x/other.npy')[1] == report.DEFAULT_NOTE


def test_two_files_do_not_overwrite_each_other(tmp_path):
    last = save(tmp_path, make_array(samples=3, layers=4, seed=1), 'attn_last.npy')
    mean = save(tmp_path, make_array(samples=3, layers=4, seed=2), 'attn_mean.npy')
    one = report.run(last, tmp_path / 'out', log=lambda *_: None)[0]
    two = report.run(mean, tmp_path / 'out', log=lambda *_: None)[0]
    assert one != two and one.exists() and two.exists()
    assert json.loads((one / 'summary.json').read_text(encoding='utf-8'))['file'] == 'attn_last.npy'


def test_spatial_atlas_puts_each_camera_on_its_own_16x16_grid():
    mean_map = np.zeros((1, V))
    mean_map[0, 256 * 3 + 17] = 0.5                 # CAM_BACK_RIGHT, row 1, column 1
    counts, edges = report.histogram_counts(mean_map)
    assert counts.sum() == V and counts[0, -1] == 1 and edges[-1] == 0.5
    cells = mean_map[0, 256 * 3:256 * 4].reshape(report.GRID, report.GRID)
    assert cells[1, 1] == 0.5 and cells.sum() == 0.5


def test_notebook_is_valid_and_carries_no_secret_or_local_path():
    path = Path(__file__).resolve().parents[1] / 'notebooks' / 'attention_report_kaggle.ipynb'
    if not path.exists():
        pytest.skip('notebook not generated')
    text = path.read_text(encoding='utf-8')
    notebook = json.loads(text)
    assert notebook['nbformat'] == 4 and all(c['cell_type'] in ('code', 'markdown') for c in notebook['cells'])
    assert 'ATTN_FILE' in text and 'attention_report' in text
    for forbidden in ('D:\\\\', 'C:\\\\', 'Users', 'sk-', 'API_KEY'):
        assert forbidden not in text
