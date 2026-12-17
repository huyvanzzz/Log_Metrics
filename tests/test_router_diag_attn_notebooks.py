"""The two Kaggle notebooks of the router diagnostics / labelled-row attention export: in sync with their builders, output free, importable."""
import ast
import importlib
import json
from pathlib import Path
import pytest
from scripts import build_internvl_router_attn_notebook as attn_builder
from scripts import build_internvl_router_diag_notebook as diag_builder

ROOT = Path(__file__).resolve().parents[1]
CASES = (('kaggle_internvl_router_diag.ipynb', diag_builder, 'internvl_router_diag'),
         ('kaggle_internvl_router_attn.ipynb', attn_builder, 'internvl_router_attn'))


@pytest.mark.parametrize('name,builder,package', CASES)
def test_committed_notebook_is_the_builders_output_and_has_no_outputs(name, builder, package):
    saved = json.loads((ROOT / 'notebooks' / name).read_text(encoding='utf-8'))
    assert saved == builder.make_notebook()
    for cell in saved['cells']:
        assert cell['cell_type'] == 'markdown' or (cell['outputs'] == [] and cell['execution_count'] is None)


@pytest.mark.parametrize('name,builder,package', CASES)
def test_setup_cell_pulls_this_package_and_nothing_heavier(name, builder, package):
    setup = builder.setup()
    assert f"'{package}')" in setup and f"SOURCE/'{package}/requirements.txt'" in setup
    assert 'java' not in setup
    assert f"OUTPUT_ROOT = Path('/kaggle/working/{package}_outputs')" in setup
    ast.parse(setup)


@pytest.mark.parametrize('name,builder,package', CASES)
def test_every_imported_name_exists(name, builder, package):
    notebook = builder.make_notebook()
    seen = 0
    for cell in notebook['cells'][2:]:
        for node in ast.walk(ast.parse(''.join(cell['source']))):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(package):
                module = importlib.import_module(node.module)
                for alias in node.names:
                    assert hasattr(module, alias.name), f'{node.module}.{alias.name}'
                    seen += 1
    assert seen >= 4


def test_notebook_calls_match_the_function_signatures():
    import inspect
    from internvl_router_attn import runtime as attn
    from internvl_router_diag import runtime as diag
    source = ''.join(c['source'] if isinstance(c['source'], str) else ''.join(c['source']) for c in attn_builder.make_notebook()['cells'][2:])
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and hasattr(attn, node.func.id):
            function = getattr(attn, node.func.id)
            if inspect.isfunction(function):
                inspect.signature(function).bind(*[None] * len(node.args), **{k.arg: None for k in node.keywords if k.arg})
    source = ''.join(''.join(c['source']) for c in diag_builder.make_notebook()['cells'][2:])
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and hasattr(diag, node.func.id):
            function = getattr(diag, node.func.id)
            if inspect.isfunction(function):
                inspect.signature(function).bind(*[None] * len(node.args), **{k.arg: None for k in node.keywords if k.arg})


def test_diag_notebook_demands_the_checkpoint_folder_and_attn_notebook_two_gpus():
    diag = ''.join(''.join(c['source']) for c in diag_builder.make_notebook()['cells'])
    attn = ''.join(''.join(c['source']) for c in attn_builder.make_notebook()['cells'])
    assert "CHECKPOINT_INPUT = SOURCE/'checkpoint'" in diag and 'FileNotFoundError' in diag
    assert 'device_count() < 2' in attn and 'launch_export' in attn and 'verify_report' in attn
