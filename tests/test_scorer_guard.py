"""Guard: new code must score with drivevqa_eval, not the legacy internvl_benchmark scorer.

The legacy scorer (no PTB, no ACC) is still imported by the files below, which predate drivevqa_eval
and are left unchanged. Any other .py or .ipynb that imports it fails this test: switch it to
``from drivevqa_eval.score import score_rows`` (see docs/evaluation.md).
"""
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEGACY_IMPORT = re.compile(r'internvl_benchmark\.(scoring|report)\b'
                           r'|from\s+internvl_benchmark\s+import[^\n]*\b(scoring|report)\b')
SKIP_DIRS = {'.git', '.pytest_cache', '__pycache__', 'node_modules', 'json', 'checkpoint', 'data'}
EXEMPT_PREFIXES = ('internvl_benchmark/', 'tests/test_scorer_guard.py')

LEGACY_USERS = frozenset('''
internvl_adaptive_budget/runtime.py
internvl_bias_swap/runtime.py
internvl_div_ablation/runtime.py
internvl_head_topk/runtime.py
internvl_lora/evaluation.py
internvl_map_qcts/runtime.py
internvl_online_pruning/reporting.py
internvl_priortr_benchmark/reporting.py
internvl_priortr_benchmark/runtime.py
internvl_priortr_inlayer/reporting.py
internvl_priortr_inlayer/runtime.py
internvl_priortr_last/runtime.py
internvl_router/reporting.py
internvl_router_reg/reporting.py
internvl_sgprune/runtime.py
internvl_sum24/reporting.py
internvl_sum24/runtime.py
internvl_sum24/stage_reporting.py
internvl_sum24/stages.py
internvl_sum24_last_topk/runtime.py
internvl_topk_benchmark/reporting.py
internvl_topk_benchmark/runtime.py
internvl_topk_sweep/artifacts.py
internvl_topk_sweep/reporting.py
notebooks/kaggle_internvl2_5_2b_timing_benchmark.ipynb
notebooks/kaggle_internvl_l16_div64_k48.ipynb
scripts/build_internvl_notebook.py
tests/test_internvl_cleanup.py
tests/test_internvl_end_to_end.py
tests/test_internvl_reporting.py
tests/test_internvl_workflow.py
tests/test_sweep_artifacts.py
'''.split())


def legacy_scorer_users(root):
    found = set()
    for directory, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in files:
            if not name.endswith(('.py', '.ipynb')):
                continue
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if relative.startswith(EXEMPT_PREFIXES):
                continue
            if LEGACY_IMPORT.search(path.read_text(encoding='utf-8', errors='replace')):
                found.add(relative)
    return found


def test_only_files_predating_drivevqa_eval_use_the_legacy_scorer():
    new_users = sorted(legacy_scorer_users(ROOT) - LEGACY_USERS)
    assert not new_users, ('These files import the legacy scorer; use drivevqa_eval.score.score_rows '
                           f'(docs/evaluation.md): {new_users}')


def test_guard_flags_a_new_package_and_a_new_notebook(tmp_path):
    (tmp_path / 'internvl_new').mkdir()
    (tmp_path / 'internvl_new' / 'run.py').write_text(
        'from internvl_benchmark.scoring import score_rows\n', encoding='utf-8')
    (tmp_path / 'nb.ipynb').write_text(
        '{"cells": [{"source": ["from internvl_benchmark import report\\n"]}]}', encoding='utf-8')
    (tmp_path / 'ok.py').write_text('from drivevqa_eval.score import score_rows\n', encoding='utf-8')
    assert legacy_scorer_users(tmp_path) == {'internvl_new/run.py', 'nb.ipynb'}
