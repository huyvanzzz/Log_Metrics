import ast
import json
from pathlib import Path


def code_cells(notebook):
    return [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']


def test_router_notebook_is_reproducible_single_and_output_free():
    from scripts.build_internvl_router_notebook import make_notebook
    notebook = make_notebook()
    assert json.loads(Path('notebooks/kaggle_internvl_router.ipynb').read_text(encoding='utf-8')) == notebook
    assert notebook['nbformat'] == 4 and notebook['nbformat_minor'] == 5
    cells = code_cells(notebook)
    assert len(cells) == 9 and notebook['cells'][0]['cell_type'] == 'markdown'
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            ast.parse(''.join(cell['source']))
            assert cell['execution_count'] is None and cell['outputs'] == []
    code = '\n'.join(cells)
    for token in ('prepare(', 'launch_train', 'wait_train', 'finalize_train', 'offline_report', 'launch_benchmark', 'wait_benchmark',
                  'benchmark_report', 'make_bundle', 'PROJECTED_CACHE_INPUT', 'PROMPT_ATTENTION_INPUT', 'ROUTER_NLL', 'TAU = 0.95',
                  'EPOCHS, TRAIN_BATCH, LR, WEIGHT_DECAY, GAMMA, SEED = 5, 64, 1e-4, 0.05, 0.9, 42', 'BENCH_BATCH = 8', 'ACCEPT_CACHE_DIFFERENCE = False', 'accept_cache_difference=ACCEPT_CACHE_DIFFERENCE', 'test_cache_input=TEST_CACHE_INPUT'):
        assert token in code, token
    assert code.count('make_bundle(OUTPUT)') == 1                     # one ZIP cell, last
    assert 'make_bundle' in cells[-1] and 'make_bundle' not in '\n'.join(cells[:-1])
    # Train and benchmark use the all-splits cache only; the test-only cache is read just to compare its 189 frames.
    assert code.count('PROJECTED_CACHE_INPUT =') == 1 and code.count('TEST_CACHE_INPUT =') == 1


def test_router_setup_patches_the_analysis_template_in_memory_only():
    from scripts.build_internvl_router_notebook import setup
    text = setup()
    assert "internvl_router_outputs" in text and "internvl_analysis_outputs" not in text
    assert "'internvl_sum24'" in text and "'internvl_router'" in text and 'internvl_router/requirements.txt' in text
    assert "'internvl_router.stage'" in text and 'openjdk' in text
    # the shared template file is untouched: the analysis builder still produces its own paths
    from scripts.build_internvl_analysis_notebooks import setup as analysis_setup
    original = analysis_setup()
    assert 'internvl_analysis_outputs' in original and 'internvl_router' not in original
