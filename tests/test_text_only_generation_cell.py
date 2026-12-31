"""The paste cell must isolate its trainer and account for zero visual router inputs."""
import ast
import base64
import json
from pathlib import Path
import zlib

ROOT=Path(__file__).resolve().parents[1]
CELL=ROOT/'notebooks/cell_token_inputs_text_only_generation.py'


def embedded_sources():
    nb=json.loads((ROOT/'notebooks/kaggle_router_layer17_token_inputs_e3_e8.ipynb').read_text(encoding='utf8'))
    setup=next(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code' and 'BUILD_ID =' in ''.join(c['source']))
    encoded=next(ast.literal_eval(n.args[0]) for n in ast.walk(ast.parse(setup))
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='b64decode')
    return json.loads(zlib.decompress(base64.b64decode(encoded)))


def test_cell_is_valid_and_does_not_read_visual_inputs_in_router():
    source=CELL.read_text(encoding='utf8')
    compile(source,str(CELL),'exec')
    tree=ast.parse(source)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='_NoVisualRouter')
    forward=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
    assert not any(isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and n.id=='visual' for n in ast.walk(forward))
    assert not any(isinstance(n,ast.Attribute) and n.attr in ('visual_norm','visual_proj','camera','cell') for n in ast.walk(forward))
    assert "router_input_tokens=0" in source
    assert 'parallel_generate(TEST, OFFICIAL, SOURCE, max_gpus=2' in source
    assert 'TARGET_MEAN_K' in source and 'prepare_test(' in source
    assert 'official_selected_96_32_9_plus_text.csv' in source


def test_adapter_clones_real_pinned_token_trainer_without_mutating_other_models():
    tree=ast.parse(CELL.read_text(encoding='utf8'))
    adapter=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='_TextAdapter')
    ns={'ast':ast}
    exec(compile(ast.Module(body=[adapter],type_ignores=[]),'adapter','exec'),ns)
    transform=ns['_TextAdapter']
    files=embedded_sources()
    pairs=[('internvl_router_supervision/experiment.py','train_job'),
           ('internvl_router_supervision/experiment.py','evaluate'),
           ('internvl_router_supervision/official.py','score')]
    for path,name in pairs:
        original=ast.parse(files[path])
        node=next(n for n in original.body if isinstance(n,ast.FunctionDef) and n.name==name)
        changed=transform().visit(ast.Module(body=[node],type_ignores=[]))
        ast.fix_missing_locations(changed)
        compile(changed,'adapted_'+name,'exec')
        for item in ast.walk(changed):
            if isinstance(item,ast.ImportFrom):
                assert item.module not in ('internvl_router_token_inputs.model','internvl_router_token_inputs.inputs','internvl_router_token_inputs.report')
            if isinstance(item,ast.Call) and isinstance(item.func,ast.Name):
                if item.func.id=='Inputs':
                    assert len(item.args)==3 and ast.unparse(item.args[1])=='mode'
                if item.func.id=='router_cost':
                    assert ast.literal_eval(item.args[0])=='E0'
        if name=='train_job':
            assert not any(isinstance(n,ast.ImportFrom) and any(a.name=='make_model' for a in n.names) for n in ast.walk(changed))
