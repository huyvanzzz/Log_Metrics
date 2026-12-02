import ast
import json
from pathlib import Path


def test_analysis_notebooks_reproduce_and_do_not_inherit_benchmark_policy():
    from scripts.build_internvl_analysis_notebooks import make_notebooks
    notebooks=make_notebooks()
    assert len(notebooks)==3
    for name,notebook in notebooks.items():
        assert json.loads((Path('notebooks')/name).read_text(encoding='utf-8'))==notebook
        code='\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
        assert "BATCH_SIZE = 16" in code
        assert 'ADAPTER_REPO' in code and 'ADAPTER_REVISION' in code and 'PROJECTED_CACHE_INPUT' in code
        assert 'internvl_analysis' in code and 'sync_source' in code and 'wait_workers' in code
        assert 'QuotaLogitsProcessor' not in code and 'pycocoevalcap' not in code and 'apt-get' not in code
        for cell in notebook['cells']:
            if cell['cell_type']=='code':
                ast.parse(''.join(cell['source']))
                assert cell['execution_count'] is None and cell['outputs']==[]
