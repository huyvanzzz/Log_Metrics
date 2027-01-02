"""Materialize the audited baseline locally, without changing the working tree.

Also used by build_notebook.py: the notebook carries this exact source bundle.
"""
import ast
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REVISION = 'cc60b773698c4d95705acb7632256f105105967a'
PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis',
            'internvl_topk_benchmark', 'internvl_sum24', 'internvl_compact_checks',
            'internvl_online_pruning', 'internvl_router', 'internvl_router_reg')


def sources():
    blob = subprocess.check_output(['git', '-c', f'safe.directory={ROOT.as_posix()}',
        '-C', str(ROOT), 'archive', REVISION, *PACKAGES])
    with tarfile.open(fileobj=io.BytesIO(blob)) as archive:
        files = {m.name: archive.extractfile(m).read().decode('utf8')
                 for m in archive.getmembers() if m.isfile() and m.name.endswith(('.py', '.txt'))}
    # The actual layer-17 baseline has a checked-in overlay. Read literals;
    # never execute the notebook setup (which downloads/install packages).
    nb = json.loads((ROOT/'notebooks/kaggle_router_layer17_train_four.ipynb').read_text(encoding='utf8'))
    tree = ast.parse(''.join(nb['cells'][1]['source']))
    for node in tree.body:
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
            call = node.iter.func
            if isinstance(call, ast.Attribute) and call.attr == 'items' and isinstance(call.value, ast.Dict):
                overlay = ast.literal_eval(call.value)
                if 'internvl_router/config.py' in overlay:
                    files.update(overlay)
    for name in ('internvl_router_crb',):
        for p in (ROOT/name).glob('*.py'):
            if p.name != 'build.py' and not p.name.startswith('test_'):
                files[f'{name}/{p.name}'] = p.read_text(encoding='utf8')
    for name in ('__init__.py', 'build_key.py', 'score.py', 'data/manifest.json', 'data/test_key.jsonl'):
        path = 'drivevqa_eval/'+name
        files[path] = subprocess.check_output(['git','-c',f'safe.directory={ROOT.as_posix()}',
            '-C',str(ROOT),'show','20a56a17a0c720d1680554a3b9a42da59e7962a9:'+path]).decode('utf8')
    return {name:content.replace('\r\n','\n').lstrip('\ufeff') for name,content in files.items()}


def activate():
    vendor = HERE/'_vendor'
    if not (vendor/'bundle-v2.json').exists():
        for name, content in sources().items():
            p = vendor/name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(content.encode('utf8'))
        (vendor/'bundle-v2.json').write_text(json.dumps(dict(revision=REVISION)),encoding='utf8')
    sys.path.insert(0, str(vendor))
    sys.path.insert(0, str(HERE))
    return vendor


if __name__ == '__main__':
    print(activate())
