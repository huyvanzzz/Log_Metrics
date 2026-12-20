"""Packaging tests independent of CUDA and the downloaded benchmark."""
import ast
import json
from .build import HERE, TARGET


def test_embedded_package():
    nb = json.loads(TARGET.read_text(encoding='utf8'))
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    for cell in code:
        compile(cell, 'cell', 'exec')
    package = next(ast.literal_eval(n.iter.func.value) for n in ast.parse(code[0]).body
                   if isinstance(n, ast.For) and isinstance(n.target, ast.Tuple)
                   and ast.unparse(n.target) == '(filename, content)')
    assert package == {p.name:p.read_text(encoding='utf8') for p in HERE.glob('*.py')
                       if p.name != 'build.py' and not p.name.startswith('test_')}
    assert "waves('test', RESIDUAL" in code[-1]
    assert 'for name in RESIDUAL:' in code[-2]
    assert "('E0','E1'), RESIDUAL" in code[3]
    assert '/kaggle/working/crb_layer17' in code[0]
    assert all(not c.get('outputs') for c in nb['cells'])
    for stem in ('01_checkpoints', '01b_pareto', '02_E11', '03_E12'):
        assert code.count((HERE/'extras'/f'{stem}_cell.py').read_text(encoding='utf8')) == 1
