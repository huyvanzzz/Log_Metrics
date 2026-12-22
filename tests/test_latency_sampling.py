import json

import numpy as np
import pytest
from scipy.stats import ks_2samp

from drivelm_analysis.latency_sampling import (
    LEVELS, LIMITS, TARGETS, Population, choose_oracle, improve, load_delta, parser,
    solve, validate,
)


def small():
    # Every frame contains two copies of each question type.
    frames = np.repeat(np.arange(5), 8)
    types = np.tile(np.repeat(np.arange(4), 2), 5)
    tokens = np.column_stack((types + 1, 2 * frames + 1))
    k = LEVELS[(types[:, None] + np.arange(4)) % 7]
    return Population(frames, frames // 2, types, tokens, k, 20)


def test_default_quota_and_sampling():
    args = parser().parse_args(["--tokenizer", "local", "--output", "out"])
    types = np.repeat(np.arange(4), [7188, 5524, 3916, 189])
    frames = np.arange(len(types)) % 189
    pop = Population(frames, frames // 6, types, np.ones((len(types), 2), int),
                     np.full((len(types), 4), 64), args.size)
    assert pop.quota.tolist() == [855, 657, 466, 22]
    ids = pop.sample(np.random.default_rng(42))
    np.testing.assert_array_equal(ids, pop.sample(np.random.default_rng(42)))
    assert pop.structure(ids) == pop.required()
    by_cell = np.bincount(pop.cells[ids], minlength=189*4).reshape(189, 4)
    assert (abs(by_cell - pop.expected) < 1).all()


def test_frozen_thresholds():
    delta = np.random.default_rng(2).uniform(size=(500, 7))
    for budget in TARGETS:
        selected, stats = choose_oracle(delta, budget, LEVELS)
        replay = np.where(delta <= -np.log(stats["tau"]), LEVELS, 512).min(axis=1)
        np.testing.assert_array_equal(selected, replay)
        assert abs(selected.mean() - budget) < 1.1
    selected, stats = choose_oracle(np.zeros((10, 7)), 256, LEVELS)
    assert stats["mean_k"] == 8


def test_nll_inputs(tmp_path):
    path = tmp_path / "scores.jsonl"
    scores = [dict(id=f"test-{i}", nll_ref=i, **{f"nll_{b}": 2 for b in LEVELS})
              for i in range(2)]
    rows = [({"Q": str(i), "A": "a", "question_type": "planning"}, {}) for i in range(2)]
    path.write_text("\n".join(map(json.dumps, reversed(scores))))
    assert load_delta(path, rows)[:, 0].tolist() == [2, 1]
    path.write_text(json.dumps(scores[0]))
    with pytest.raises(ValueError, match="IDs"):
        load_delta(path, rows)
    path.write_text("\n".join([json.dumps(scores[0])] * 2))
    with pytest.raises(ValueError, match="Duplicate"):
        load_delta(path, rows)
    path = tmp_path / "scores.json"
    table = [[dict(q, **score), cams] for (q, cams), score in zip(rows, scores)]
    path.write_text(json.dumps(table))
    assert load_delta(path, rows)[:, 0].tolist() == [2, 1]
    with pytest.raises(ValueError, match="mismatch"):
        load_delta(path, rows[::-1])
    table[0][0]["nll_8"] = float("nan")
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="Nonfinite"):
        load_delta(path, rows)


def test_audit_and_solver(tmp_path):
    pop = small()
    ids = solve(pop, 10)
    validate(pop, ids, tmp_path)
    report = json.loads((tmp_path / "validation.json").read_text())
    assert len(report["checks"]) == 23
    assert not report["failed"]
    ids[0] = ids[1]
    with pytest.raises(ValueError, match="duplicates"):
        validate(pop, ids, tmp_path)


def test_swap_and_ks():
    pop = small()
    ids = np.arange(0, 40, 2)
    ids[-1] = 7
    errors = dict(zip(LIMITS, pop.errors(ids)))
    for index, name in enumerate(("question", "answer")):
        ks = ks_2samp(pop.tokens[:, index], pop.tokens[ids, index]).statistic
        assert errors[name + "_ks"] == pytest.approx(ks)
    rank, improved = improve(pop, ids, np.random.default_rng(1), 1000)
    assert rank < pop.rank(ids)[0]
    assert pop.structure(improved) == pop.required()

