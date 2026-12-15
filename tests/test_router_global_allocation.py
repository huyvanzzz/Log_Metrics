import json
from pathlib import Path

import numpy as np
import pytest

from scripts.router_global_allocation import allocate


def test_global_budget_can_favor_one_question():
    delta = np.array([[0, 0, 0, 0, 0, 0, 0], [2, 3, 0, 1, 1, 1, 1]])
    labels, report = allocate(delta, 20)
    assert labels.tolist() == [0, 2]
    assert report['tokens_used'] == 40


def test_price_tie_and_upgrade():
    delta = np.tile([1, 0, 0, 0, 0, 0, 0], (2, 1))
    labels, report = allocate(delta, 12)
    assert labels.tolist() == [1, 0]
    assert report['upgrades'] == 1
    assert report['tokens_used'] == 24


def test_saturation_and_minimum():
    labels, report = allocate([[0, -1, -2, -3, -4, -5, -6]], 64)
    assert labels.tolist() == [0] and report['unused_tokens'] == 56
    assert allocate([[2, 2, 1, 0, 0, 0, 0]], 8)[0].tolist() == [0]
    for invalid in (7, 513, np.nan):
        with pytest.raises(ValueError):
            allocate([[0] * 7], invalid)


def test_embedded_allocator_and_notebook():
    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / 'notebooks/kaggle_router_global_budget64.ipynb').read_text(encoding='utf-8'))
    cells = [''.join(cell['source']) for cell in nb['cells']]
    for code in cells[1:]:
        compile(code, 'cell', 'exec')
    assert (root / 'scripts/router_global_allocation.py').read_text(encoding='utf-8') in cells[1]
    assert 'BUDGET = 64' in cells[2] and 'budget=BUDGET' in cells[3]
    assert 'launch_train(' in cells[4] and 'launch_benchmark(' in cells[6]
