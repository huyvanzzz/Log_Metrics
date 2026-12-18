"""Isolation and compatibility requirements for the InternVL-only checkout."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_active_scorer_is_independent_of_smolvlm():
    from internvl_benchmark.scoring import _meteor_text
    assert _meteor_text('red\ncar') == 'red car'
    for path in (ROOT/'internvl_benchmark').glob('*.py'):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or '').startswith(('smolvlm_', 'reference.'))


def test_guard_finds_worker_in_custom_output(tmp_path, monkeypatch):
    from scripts.kaggle_source_setup import ensure_no_workers
    root=tmp_path/'isolated'/'run';root.mkdir(parents=True)
    (root/'worker1.json').write_text(json.dumps({'pid':os.getpid()}))
    # Kaggle's kill(pid, 0) probe must not deliver Windows console signals.
    monkeypatch.setattr('scripts.kaggle_source_setup.os.kill', lambda pid, signal: None)
    with pytest.raises(RuntimeError, match='worker|Worker'):
        ensure_no_workers([root])


def test_notebook_activates_only_internvl():
    from scripts.build_internvl_notebook import make_notebook
    code=''.join(make_notebook()['cells'][1]['source'])
    assert "PACKAGES = ('internvl_benchmark',)" in code
    assert 'smolvlm_' not in code


def test_guard_rejects_invalid_pid_without_signalling(tmp_path,monkeypatch):
    from scripts.kaggle_source_setup import ensure_no_workers
    root=tmp_path/'isolated'/'run';root.mkdir(parents=True)
    (root/'worker0.json').write_text(json.dumps({'pid':-1}))
    monkeypatch.setattr('scripts.kaggle_source_setup.os.kill',lambda *args:pytest.fail('Invalid PID must not be probed'))
    with pytest.raises(RuntimeError,match='Invalid worker PID'):
        ensure_no_workers([root])


def test_fresh_process_does_not_need_reference():
    code='''
import sys, importlib.util
import internvl_benchmark.report, internvl_benchmark.workflow, internvl_benchmark.scoring
assert not any('reference' in p for p in sys.path)
assert importlib.util.find_spec('smolvlm_topk_benchmark') is None
assert not any(n.startswith('smolvlm_') for n in sys.modules)
'''
    subprocess.run([sys.executable,'-c',code],cwd=ROOT,check=True)
