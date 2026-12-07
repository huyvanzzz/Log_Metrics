"""Isolation and compatibility requirements for the InternVL-only checkout."""
import ast
import hashlib
import importlib.util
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


def test_source_and_data_hashes_survive_cleanup():
    baseline=json.loads((ROOT/'docs/cleanup_inventory.json').read_text(encoding='utf-8'))
    from internvl_benchmark.runtime import measurement_sources, measurement_versions
    from internvl_benchmark.store import identity
    # Frozen cleanup evidence remains intact; configurable K intentionally changes
    # selection/config/preflight and therefore requires a new measurement identity.
    current=measurement_sources()
    for name in ('adapter.py','cache:_project_native','cache:frame_key'):
        assert current[name]==baseline['measurement_sources'][name]
    assert identity(dict(model='fixture',sources=baseline['measurement_sources'],versions=baseline['measurement_versions'])) == baseline['synthetic_fingerprint']
    for row in baseline['inventory']:
        if row['action']=='reference' or row['path'].startswith('data/'):
            path=ROOT/row['destination']
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256'], row['path']
        if row['action'] in ('reference','delete'):
            assert not (ROOT/row['path']).is_file(), row['path']


def test_fresh_process_does_not_need_reference():
    code='''
import sys, importlib.util
import internvl_benchmark.report, internvl_benchmark.workflow, internvl_benchmark.scoring
assert not any('reference' in p for p in sys.path)
assert importlib.util.find_spec('smolvlm_topk_benchmark') is None
assert not any(n.startswith('smolvlm_') for n in sys.modules)
'''
    subprocess.run([sys.executable,'-c',code],cwd=ROOT,check=True)


def test_extracted_scorer_matches_original_all_seven_metrics():
    from internvl_benchmark import scoring
    path=ROOT/'reference/smolvlm/smolvlm_topk_benchmark/scoring.py'
    spec=importlib.util.spec_from_file_location('original_caption_scoring', path)
    original=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    try:
        scoring._identity()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    rows=[dict(sample_id='a',eval_id=0,reference='a red car drives down the road',prediction='a red car drives down the road'),
          dict(sample_id='b',eval_id=1,reference='a blue bus stops near a tree',prediction='a blue bus stops near a tree')]
    assert scoring.score_rows(rows,expected_count=2)==original.score_rows(rows,expected_count=2)


def test_pre_cleanup_fixed_k_state_is_not_reinterpreted(tmp_path):
    from internvl_benchmark.runtime import validate_run, measurement_versions
    from internvl_benchmark.store import digest
    baseline=json.loads((ROOT/'docs/cleanup_inventory.json').read_text(encoding='utf-8'))
    inputs=tmp_path/'inputs.jsonl';inputs.write_text('{}\n')
    state=dict(artifacts=dict(inputs_file=str(inputs)),measurement=dict(
        inputs_sha256=digest(inputs),sources=baseline['measurement_sources'],versions=measurement_versions()))
    with pytest.raises(ValueError,match='legacy top32'):
        validate_run(state)
