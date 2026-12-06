import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_sum24_notebook_is_reproducible_and_parseable():
    from scripts.build_internvl_sum24_notebook import make_notebook
    notebook = make_notebook()
    assert notebook == json.loads((ROOT/'notebooks/kaggle_internvl_sum24_checks.ipynb').read_text(encoding='utf-8'))
    codes = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
    assert len(codes) == 12
    for cell in codes:
        ast.parse(''.join(cell['source']))
        assert cell['outputs'] == [] and cell['execution_count'] is None
    sources = [''.join(cell['source']) for cell in codes]
    assert "'internvl_sum24'" in sources[0]
    assert "'internvl_topk_benchmark'" in sources[0]
    assert 'internvl_sum24/requirements.txt' in sources[0]
    assert 'CUDA_PACKAGES' in sources[0] and 'openjdk-17-jre-headless' in sources[0]
    assert 'resolve_mode(OUTPUT, RUN_MODE)' in sources[1]
    assert 'prepare_prompt(PROMPT_ATTENTION_INPUT' in sources[2]
    for source in sources[2:6]:
        assert "MODE != 'report'" in source
    assert 'prepare_run(' in sources[3] and 'source_identity=SOURCE_IDENTITY' in sources[3]
    assert 'launch_workers(RUN_CONFIG)' in sources[4]
    assert 'wait_workers(RUN_CONFIG)' in sources[5]
    assert 'finalize_results(RUN_CONFIG)' in sources[6]
    assert 'score_results(RUN_CONFIG)' in sources[7]
    for index, part in [(8, 'prompt'), (9, 'probing'), (10, 'montage')]:
        assert f"part='{part}'" in sources[index]
    assert 'bundle_results(RUN_CONFIG)' in sources[11]
    assert "OUTPUT/'scores.json'" in sources[11]
    assert 'ADAPTER_REPO' not in '\n'.join(sources)
