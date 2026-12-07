import ast
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / 'scripts/build_internvl_online_pruning_notebook.py'
NOTEBOOK = ROOT / 'notebooks/kaggle_internvl_mvpruner_v2drop_benchmark.ipynb'


def load_builder():
    assert BUILDER.exists(), 'online notebook builder is required'
    spec = importlib.util.spec_from_file_location('online_notebook_builder', BUILDER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_output_free_notebook_is_reproducible_and_parses():
    builder = load_builder()
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    assert notebook == builder.make_notebook()
    codes = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
    assert len(codes) == 8
    for cell in codes:
        ast.parse(''.join(cell['source']))
        assert cell['execution_count'] is None and cell['outputs'] == []


def test_config_and_execution_order_without_gpu():
    notebook = load_builder().make_notebook()
    codes = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
    namespace = {'Path': Path, 'OUTPUT_ROOT': Path('/tmp/online')}
    exec(codes[1], namespace)
    for key in ('ADAPTER_REPO', 'ADAPTER_REVISION', 'MERGED_MODEL_INPUT', 'PROJECTED_CACHE_INPUT', 'BASE_INPUT', 'PREPARED_INPUT'):
        assert namespace[key] == ''
    assert namespace['BATCH_SIZE'] == 8 and namespace['RUN_MODE'] == 'auto'
    assert str(namespace['OUTPUT']).replace('\\', '/') == '/kaggle/working/internvl_mvpruner_v2drop_outputs'
    assert codes[2].index("get_secret('HF_TOKEN')") < codes[2].index('prepare_run(')
    assert 'merged_model_input=MERGED_MODEL_INPUT' in codes[2]
    for index in (2, 3, 4):
        tree = ast.parse(codes[index])
        guard = next(node for node in tree.body if isinstance(node, ast.If))
        assert ast.unparse(guard.test) == "MODE != 'report'"
    text = '\n'.join(codes)
    assert text.index('prepare_run(') < text.index('launch_workers(') < text.index('wait_workers(') < text.index('finalize_results(') < text.index('score_results(') < text.index('bundle_results(')
    assert 'prompt_attention' not in text and 'flash-attn' not in text
    assert "'internvl_online_pruning'" in codes[0]
    assert 'internvl-analysis-processes' in codes[0]
    assert 'pycocoevalcap==1.2' in codes[0]


def test_report_mode_skips_artifacts_and_workers():
    import sys
    import types
    codes = [''.join(c['source']) for c in load_builder().make_notebook()['cells'] if c['cell_type'] == 'code']
    namespace = {'Path': Path, 'OUTPUT_ROOT': Path('/tmp/online')}
    exec(codes[1], namespace)
    namespace['RUN_MODE'] = 'report'
    # In report mode none of these cells may import runtime or access secrets.
    original = sys.modules.get('internvl_online_pruning.runtime')
    sys.modules['internvl_online_pruning.runtime'] = types.ModuleType('internvl_online_pruning.runtime')
    try:
        for code in codes[2:5]:
            exec(code, namespace)
    finally:
        if original is None:
            sys.modules.pop('internvl_online_pruning.runtime', None)
        else:
            sys.modules['internvl_online_pruning.runtime'] = original
    assert namespace['RUN_CONFIG'] == namespace['OUTPUT'] / 'run.json'
