"""The Kaggle kernel executes code cells only, including the checkout and overlays."""
import json
from pathlib import Path


def test_spatial_setup_runs_before_config():
    path = Path(__file__).resolve().parents[1]/'notebooks/kaggle_router_layer17_spatial.ipynb'
    notebook = json.loads(path.read_text(encoding='utf8'))
    code = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
    for index, source in enumerate(code):
        compile(source, f'cell-{index}', 'exec')
    setup, config = code[:2]
    assert 'SOURCE_REVISION =' in setup
    assert 'activate_source(SOURCE, packages=PACKAGES)' in setup
    assert 'internvl_router_spatial' in setup
    assert 'from internvl_benchmark import store' in setup
    assert 'from internvl_benchmark.store import' in config
