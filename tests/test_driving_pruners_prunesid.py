"""PruneSID-Dyn: token choice against the official steps, budgets per frame, and the whole benchmark on a tiny model."""
import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from tests.test_driving_pruners_integration import Tok, patch_ids, rows_and_features, tiny  # noqa: F401


def official_nms(similarity_matrix, scores, threshold):
    """prunesid_qwen/modeling_qwen2_vl.py:21-29 (Apache-2.0), verbatim."""
    keep = []
    while scores.sum() > 0:
        max_idx = scores.argmax(axis=0)
        scores[max_idx] = 0
        keep.append(max_idx)
        condition = similarity_matrix[max_idx] > threshold
        scores[condition] = 0
    return keep


def official_choice(hidden_states, need_token_num, sim_mean, seed):
    """Lines 14-19 and 51-118 of the official forward. Changed as the 8B branch does: `need_token_num` is given,
    `sim_mean` is an argument (paper Eq. 4), the PCA is seeded; the caller sorts the result."""
    torch.manual_seed(seed)
    V = torch.abs(torch.pca_lowrank(torch.sigmoid(hidden_states.to(torch.float32)).permute(1, 0),
                                    q=max(int(need_token_num / 4), 4))[2])
    projector_lengths, belong_components = V, torch.argmax(V, dim=1)
    projector_scores = projector_lengths.clone()
    projector_mask = belong_components.unsqueeze(1).repeat(1, projector_lengths.shape[1])
    index_map = torch.arange(projector_lengths.shape[1]).unsqueeze(0).repeat(projector_lengths.shape[0], 1)
    weights_mask = torch.where(projector_mask != index_map)
    projector_lengths[weights_mask] = 0
    projector_scores[weights_mask] = 0
    normalized_states = F.normalize(hidden_states, p=2, dim=-1)
    group_similarity = (normalized_states @ normalized_states.T).to(torch.float32).numpy()
    group_idxs = []
    ratio = max(need_token_num / ((hidden_states.shape[0]) / 18), 1)
    given_scores = torch.arange(projector_lengths.shape[0], 0, -1, dtype=projector_lengths.dtype)
    for g in range(projector_lengths.shape[1]):
        group_indices = torch.where(belong_components == g)[0].numpy()
        if group_indices.shape[0] == 0:
            group_idxs.append(np.array([]))
            continue
        g_similarity = group_similarity[group_indices, :][:, group_indices]
        g_scores = projector_lengths[:, g][group_indices].numpy()
        keep_indices = official_nms(g_similarity, g_scores, float(ratio * sim_mean))
        keep_indices = group_indices[keep_indices]
        projector_scores[keep_indices, g] = given_scores[:keep_indices.shape[0]]
        group_idxs.append(keep_indices)
    keep_nms_counts = torch.tensor([group_idxs[i].shape[0] for i in range(len(group_idxs))])
    group_counts = (projector_mask == index_map).sum(dim=0)
    group_lower_bound = torch.min(torch.ones(group_counts.shape[0]), group_counts)
    group_upper_bound = torch.ones(group_counts.shape[0]) * 5 * math.ceil(need_token_num / 64)
    group_upper_bound = torch.min(torch.min(group_upper_bound, group_counts), keep_nms_counts)
    while group_upper_bound.sum() < need_token_num:
        group_upper_bound = torch.min(group_upper_bound + 1, group_counts)
    other_token_nums = max(0, need_token_num - group_lower_bound.sum())
    cumulative_sum = torch.cumsum(keep_nms_counts / keep_nms_counts.sum(), dim=0)
    other_token_d = (cumulative_sum * other_token_nums).round().int()
    other_token_d = other_token_d - torch.cat([torch.zeros(1), other_token_d[:-1]])
    group_token_d = torch.min(other_token_d + group_lower_bound, group_upper_bound)
    group_mean_sort_index = torch.argsort(keep_nms_counts, descending=True, dim=0, stable=True)  # stable: ours
    filling_group = 0
    while group_token_d.sum() < other_token_nums + group_lower_bound.sum():
        g = group_mean_sort_index[filling_group]
        group_token_d[g] += min(group_upper_bound[g] - group_token_d[g],
                                other_token_nums + group_lower_bound.sum() - group_token_d.sum())
        filling_group += 1
    projector_sort_index = torch.argsort(projector_scores, descending=True, dim=0)
    chosen = [projector_sort_index[:, g][:int(group_token_d[g])] for g in range(len(group_token_d))]
    return torch.cat(chosen)[:need_token_num]


def frame(seed=0, tokens=1536, hidden=64, groups=12, noise=0.6):
    g = torch.Generator().manual_seed(seed)
    centres = torch.randn(groups, hidden, generator=g)
    return centres[torch.randint(groups, (tokens,), generator=g)] + noise * torch.randn(tokens, hidden, generator=g) + 0.5


@pytest.mark.parametrize('budget', [153, 166, 76, 60])
@pytest.mark.parametrize('noise', [0.2, 0.6, 2.0])
def test_choice_matches_the_official_steps(budget, noise):
    from internvl_driving_pruners.prunesid import select_frame, similarity_mean
    x = frame(budget, noise=noise)
    ours = select_frame(x, budget, seed=0)
    assert ours.tolist() == sorted(official_choice(x, budget, similarity_mean(x), seed=0).tolist())
    assert len(ours) == budget and (np.diff(ours) > 0).all()


def test_similarity_is_the_mean_cosine_over_the_pairs():
    from internvl_driving_pruners.prunesid import similarity_mean
    x = frame(tokens=9)
    pairs = [float(torch.cosine_similarity(x[i].double(), x[j].double(), dim=0)) for i in range(9) for j in range(i)]
    assert similarity_mean(x) == pytest.approx(np.mean(pairs), abs=1e-6)


@pytest.mark.parametrize('target', [153, 76])
def test_budgets_average_over_the_questions(target):
    from internvl_driving_pruners.prunesid import dynamic_budgets
    rng = np.random.default_rng(0)
    rho, questions = rng.uniform(0.2, 0.6, 189), rng.integers(20, 160, 189)
    budgets, scale = dynamic_budgets(rho, questions, target)
    assert np.average(budgets, weights=questions) == pytest.approx(target, abs=0.05)
    assert budgets.tolist() == [round(scale * (1 - r)) for r in rho]
    assert budgets[rho.argmin()] == budgets.max() > budgets.min() == budgets[rho.argmax()]
    with pytest.raises(ValueError, match='below 1'):
        dynamic_budgets([1.0], [1], target)


def test_suppress_and_quotas_by_hand():
    from internvl_driving_pruners.prunesid import quotas, suppress
    similarity = np.array([[1, .9, .1, .1], [.9, 1, .1, .6], [.1, .1, 1, .1], [.1, .6, .1, 1]], dtype=np.float32)
    strength = np.array([.5, .8, .1, .3], dtype=np.float32)
    assert suppress(similarity, strength, .5) == [1, 2] and suppress(similarity, strength, .7) == [1, 3, 2]
    for budget, members, survivors, expected in ((8, [5, 3, 0, 4], [4, 1, 0, 2], [4, 2, 0, 2]),
                                                 (6, [8, 3], [8, 3], [4, 2]), (8, [20, 3], [20, 3], [5, 3])):
        assert quotas(torch.tensor(members), torch.tensor(survivors), budget).tolist() == expected


def test_choice_is_repeatable_and_leaves_the_global_seed():
    from internvl_driving_pruners.prunesid import select_frame
    x = frame(3)
    torch.manual_seed(5)
    before = torch.random.get_rng_state()
    first = select_frame(x, 76, seed=0)
    assert torch.equal(before, torch.random.get_rng_state())
    torch.manual_seed(99)
    assert select_frame(x, 76, seed=0).tolist() == first.tolist()


def test_configs():
    from internvl_driving_pruners.config import validate_configs
    configs = validate_configs([dict(method='prunesid', total_tokens=t) for t in (153, 76)], 8)
    assert configs[0] == dict(method='prunesid', total_tokens=153, seed=0, dynamic=True, name='prunesid_dyn_t0153')
    assert configs[1]['name'] == 'prunesid_dyn_t0076'
    for bad in (dict(), dict(total_tokens=5), dict(total_tokens=1537), dict(total_tokens=76, seed='0')):
        with pytest.raises(ValueError):
            validate_configs([dict(method='prunesid', **bad)], 8)


def _patch(monkeypatch, rows, cache):
    from internvl_driving_pruners import data, runtime
    import internvl_analysis.inputs as inputs

    class Dataset:
        def file(self, split):
            return 'test.jsonl'
    monkeypatch.setattr(runtime, '_common', lambda *a, **k: (dict(path='m', identity=dict(name='tiny')), dict(index={})))
    monkeypatch.setattr(runtime, 'cache_fingerprint', lambda receipt: 'c')
    monkeypatch.setattr(runtime, 'open_features', lambda receipt: cache)
    monkeypatch.setattr(data, 'make_dataset', lambda name, prepared_input='': Dataset())
    monkeypatch.setattr(inputs, 'prepare_test_inputs', lambda *a: rows)


def questions_on_two_frames():
    """Four questions: three on a dull frame, one on a varied frame. 32 features: only small budgets (at most 32 groups)."""
    rows, feats = rows_and_features(4)
    rows = [dict(r, feature_index=min(i, 1) ^ 1, feature_key=f'k{min(i, 1) ^ 1}') for i, r in enumerate(rows)]
    dull = frame(1, hidden=32, groups=2, noise=0.3).numpy().reshape(6, 256, 32)
    varied = frame(2, hidden=32, groups=40, noise=1.0).numpy().reshape(6, 256, 32)
    return rows, {0: dull.astype(np.float16), 1: varied.astype(np.float16)}


def test_prepare_stores_one_choice_per_frame_and_reuses_it(tmp_path, monkeypatch):
    from internvl_benchmark.store import atomic_json, read_json
    from internvl_driving_pruners import prunesid, runtime
    rows, cache = questions_on_two_frames()
    _patch(monkeypatch, rows, cache)
    spec = [dict(method='prunesid', total_tokens=t) for t in (48, 24)]
    root, _ = runtime.prepare_benchmark(tmp_path / 'r', configs=spec, batch_size=2)
    for total in (48, 24):
        folder = root / 'configs' / f'prunesid_dyn_t{total:04d}'
        selection = read_json(folder / 'selection.json')
        counts = {k: len(v) for k, v in selection['frames'].items()}
        assert counts['k1'] > counts['k0']
        assert np.mean([counts[r['feature_key']] for r in rows]) == selection['stats']['tokens_mean'] == pytest.approx(total, abs=1)
        assert sum(selection['stats']['tokens_per_view']) == pytest.approx(selection['stats']['tokens_mean'])
        for key, ids in selection['frames'].items():
            assert ids == prunesid.select_frame(cache[int(key[1])].reshape(1536, 32), counts[key], 0).tolist()
    # Smoke run: fewer rows, the same choice as the full split.
    smoke, _ = runtime.prepare_benchmark(tmp_path / 's', configs=spec, batch_size=2, limit=2)
    for name in ('prunesid_dyn_t0048', 'prunesid_dyn_t0024'):
        a, b = (read_json(r / 'configs' / name / 'selection.json') for r in (root, smoke))
        assert a['frames'] == b['frames'] and b['stats']['questions'] == 4
    # Resume: nothing is computed again; other settings or a changed file are refused.
    monkeypatch.setattr(prunesid, 'select_all', lambda *a: pytest.fail('computed again'))
    runtime.prepare_benchmark(tmp_path / 'r', configs=spec, batch_size=2)
    with pytest.raises(ValueError, match='different settings'):
        runtime.prepare_benchmark(tmp_path / 'r', configs=[dict(spec[0], seed=1)], batch_size=2)
    path = root / 'configs' / 'prunesid_dyn_t0048' / 'selection.json'
    atomic_json(path, dict(read_json(path), stats={}))
    with pytest.raises(ValueError, match='missing or changed'):
        runtime.prepare_benchmark(tmp_path / 'r', configs=spec, batch_size=2)


def test_benchmark_end_to_end(tiny, tmp_path, monkeypatch):  # noqa: F811
    from internvl_benchmark.store import atomic_jsonl, read_json, read_jsonl
    from internvl_driving_pruners import bench, engine, prunesid, reporting, runtime
    patch_ids(monkeypatch)
    monkeypatch.setattr(engine, 'EOS', 63)
    rows, cache = questions_on_two_frames()
    _patch(monkeypatch, rows, cache)
    original = bench.run_batch
    monkeypatch.setattr(bench, 'run_batch', lambda *a, **k: original(*a, **dict(k, max_new_tokens=3)))
    spec = [dict(method='prunesid', total_tokens=t) for t in (48, 24)]
    answers = {}
    for batch_size in (1, 4):  # rows of different length in one batch give the same answers as each row alone
        root, _ = runtime.prepare_benchmark(tmp_path / str(batch_size), configs=spec, batch_size=batch_size)
        names = read_json(root / 'requested.json')['configs']
        for name in names:
            bench.execute_config(root, name, tiny, Tok(), cache, update=lambda **k: None, check=lambda: None)
            predictions = read_jsonl(root / 'configs' / name / 'predictions.jsonl')
            answers[batch_size, name] = [(p['generated_ids'], p['kept_ids']) for p in predictions]
            assert len({len(p['kept_ids']['0']) for p in predictions}) == 2
    assert all(answers[1, n] == answers[4, n] for n in names)
    report = prunesid.check(root, names)
    assert [r['kept_mean_of_rows'] for r in report] == [r['split_tokens_mean'] for r in report]
    summary = reporting.score_benchmark(root, names=names, scorer=lambda rows: dict(metrics={'BLEU-1': 0.5}))
    assert [s['final_visual_tokens'] for s in summary] == [r['kept_mean_of_rows'] for r in report]
    import zipfile
    with zipfile.ZipFile(reporting.bundle(root, names)) as archive:
        assert f'configs/{names[0]}/selection.json' in archive.namelist()
    path = root / 'configs' / names[0] / 'predictions.jsonl'
    atomic_jsonl(path, [dict(p, kept_ids={'0': p['kept_ids']['0'][1:]}) for p in read_jsonl(path)])
    with pytest.raises(AssertionError, match='did not keep'):
        prunesid.check(root, names)
