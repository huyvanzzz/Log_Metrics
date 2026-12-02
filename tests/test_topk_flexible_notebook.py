import ast
import json
from pathlib import Path


def test_notebook_uses_one_settings_source_and_single_custom_wave():
    from scripts.build_topk_benchmark_notebook import make_notebook
    nb=make_notebook()
    code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
    text='\n'.join(code)
    for source in code: ast.parse(source)
    assert "CONFIG_SET = 'custom'" in text
    assert 'EXPERIMENT_CONFIG' in text and 'SETTINGS = load_settings(EXPERIMENT_CONFIG)' in text
    assert "SETTINGS['top_k']" in text
    assert text.index('sync_source(SOURCE_REPOSITORY') < text.index('SETTINGS = load_settings')
    assert 'settings=SETTINGS' in code[0]
    assert 'settings=SETTINGS' in code[3]
    assert 'settings=SETTINGS' in code[6]
    assert 'PREVIOUS_RESULTS' not in text
    assert 'first' not in ''.join(nb['cells'][0]['source'])
    assert 'torch' not in text[:text.index("os.environ['PYTORCH_CUDA_ALLOC_CONF']")]


def test_checked_in_notebook_matches_builder():
    from scripts.build_topk_benchmark_notebook import make_notebook
    actual=json.loads(Path('notebooks/kaggle_smolvlm_topk_benchmark.ipynb').read_text(encoding='utf-8'))
    assert actual==make_notebook()
