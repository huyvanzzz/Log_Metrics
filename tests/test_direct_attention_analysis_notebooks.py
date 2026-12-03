import ast
import importlib.util
import json
from pathlib import Path


def test_analysis_notebooks_generated_and_safe():
    path = Path('scripts/build_direct_attention_analysis_notebooks.py')
    spec = importlib.util.spec_from_file_location('direct_analysis_builder', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    helper = Path('scripts/kaggle_source_setup.py').read_text(encoding='utf-8').strip()
    for name, expected in module.make_notebooks().items():
        actual = json.loads((Path('notebooks') / name).read_text(encoding='utf-8'))
        assert actual == expected
        code = [''.join(c['source']) for c in actual['cells'] if c['cell_type'] == 'code']
        assert helper in code[0]
        for cell in actual['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))
                assert cell['execution_count'] is None and cell['outputs'] == []
        joined = '\n'.join(code)
        if 'visualization' in name:
            assert 'visualize_export(ATTENTION_INPUT, OUTPUT)' in joined
            assert 'import torch' not in joined and 'resolve_artifacts' not in joined
            assert 'CACHE_INPUT' not in joined
        else:
            assert "launch_stage(RUN_CONFIG, 'baseline')" in joined
            assert "launch_stage(RUN_CONFIG, 'localization')" in joined
            assert "launch_stage(RUN_CONFIG, 'causal')" not in joined
            assert 'render_results(RESULTS, OUTPUT)' in joined
            plot = code[-1]
            assert 'load_results' in plot and 'launch_stage' not in plot
            assert 'resolve_artifacts' not in plot and 'fetch_example_images' not in joined
