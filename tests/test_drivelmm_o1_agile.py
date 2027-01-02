"""AgilePruner rule on the LLM scores (agile.py) and its measurement report (agile_report.py). CPU only, synthetic data."""
import hashlib
import json
import zipfile

import numpy as np
import pytest

from tests.conftest import ROOT

torch = pytest.importorskip('torch')

from drivelmm_o1_select import agile                                                       # noqa: E402
from drivelmm_o1_select.scores import top_k                                                # noqa: E402


def features(tokens=60, hidden=48, seed=0, groups=6, noise=0.05):
    """Groups of near-duplicate tokens."""
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(groups, hidden))[np.arange(tokens) % groups] + noise * rng.normal(size=(tokens, hidden))).astype(np.float32)


def reference_select(values, dist, keep, slope, cap, factor):
    """The rule written as plainly as possible."""
    order = [int(i) for i in np.argsort(-values, kind='stable')]
    removed, kept = set(), []
    for rank, token in enumerate(order, 1):
        if len(kept) == keep:
            break
        if token in removed:
            continue
        kept.append(token)
        tau = min(rank * slope * factor, cap)
        removed |= {j for j in order if j != token and dist[token, j] < tau}
    found = len(kept)
    kept += [t for t in order if t not in kept][:keep - found]
    return kept, found


@pytest.mark.parametrize('seed', range(5))
def test_select_equals_the_plain_rule(seed):
    x = features(seed=seed, noise=0.6)
    dist = agile.distances(x)
    values = np.random.default_rng(seed).random(len(x)).astype(np.float32)
    for slope, cap, factor in ((0.01, 0.25, 1.0), (0.05, 0.9, 1.3), (0.9 / 20, 0.9, 0.7)):
        got, found = agile.select(agile.ranking(values), dist, 20, slope, cap, factor)
        want, want_found = reference_select(values, dist, 20, slope, cap, factor)
        assert got.tolist() == want and found == want_found and len(set(got.tolist())) == 20


def test_threshold_zero_is_the_plain_top_k_even_with_duplicates():
    x = features(noise=0.0)                                           # exact duplicates: rounding must not remove them at tau = 0
    values = np.random.default_rng(1).random(len(x)).astype(np.float32)
    dist = agile.distances(x)
    assert dist.min() >= 0
    for slope, cap in ((0.0, 0.25), (0.01, 0.0)):
        got, found = agile.select(agile.ranking(values), dist, 10, slope, cap)
        assert found == 10 and sorted(got.tolist()) == top_k(values[None], 10)[0].tolist()


def test_too_few_survivors_are_filled_with_the_best_scored_rest():
    x = features(tokens=12, groups=3, noise=0.0)
    values = np.arange(12, 0, -1).astype(np.float32)                  # token 0 is the best, then 1, 2, ...
    got, found = agile.select(agile.ranking(values), agile.distances(x), 6, slope=1.0, cap=0.05)
    assert found == 3 and got.tolist() == [0, 1, 2, 3, 4, 5]


def test_ties_take_the_lower_id_first():
    assert agile.ranking(np.array([0.1, 0.5, 0.5, 0.1])).tolist() == [1, 2, 0, 3]


def test_select_rejects_bad_input():
    dist = agile.distances(features(tokens=8))
    for keep, slope in ((0, 0.01), (9, 0.01), (4, -1.0)):
        with pytest.raises(ValueError):
            agile.select(np.arange(8), dist, keep, slope, 0.25)


def test_effective_rank_against_svd():
    x = features(tokens=40, hidden=70, noise=0.4).astype(np.float64) + 2.0

    def by_svd(v):
        s = np.linalg.svd(v, compute_uv=False)
        p = s / s.sum()
        return float(np.exp(-(p * np.log(p + 1e-12)).sum()))

    assert agile.effective_rank(x, centre=False) == pytest.approx(by_svd(x), rel=1e-6)
    assert agile.effective_rank(x) == pytest.approx(by_svd(x - x.mean(0)), rel=1e-4)
    assert agile.effective_rank(x.T, centre=False) == pytest.approx(by_svd(x), rel=1e-6)


def test_factors():
    frames, slot = np.array([8.0, 10.0, 12.0]), np.array([0, 2, 2])
    entropy = np.array([1.0, 2.0, 3.0])
    out = agile.factors(frames, slot, entropy)
    assert set(out) == set(agile.VARIANTS) and out['same'].tolist() == [1, 1, 1]
    assert out['erank'].tolist() == [0.8, 1.2, 1.2]
    std = frames.std()
    assert out['erank_stretch'] == pytest.approx(1 + agile.STRETCH * np.array([-2, 2, 2]) / std)
    assert out['entropy'] == pytest.approx(entropy / 2) and out['exp_entropy'] == pytest.approx(np.exp(entropy) / np.exp(entropy).mean())
    assert agile.factors(frames, slot, entropy, entropy_all=[4.0])['entropy'] == pytest.approx(entropy / 4)
    assert agile.factors([9.0, 9.0], [0, 1, 1], entropy)['erank_stretch'].tolist() == [1, 1, 1]


def test_committed_hits_give_the_accuracy_of_the_finished_runs():
    from drivelmm_o1.data import load_samples
    from drivelmm_o1_select import agile_report as report
    with np.load(report.HITS) as data:
        assert data['ids'].tolist() == [s['id'] for s in load_samples() if s['is_mcq']]
        assert round(100 * data['qcts_mean_q_76'].mean(), 2) == 59.72 and round(100 * data['div_76'].mean(), 2) == 58.47


def small_inputs(tmp_path, layers=3):
    """8 questions on 4 frames of 2 scenes, real token count, tiny hidden size."""
    from drivelmm_o1.vision_cache.cache import FeatureStore
    rng = np.random.default_rng(0)
    frames = ['s1_a', 's1_b', 's2_a', 's2_b']
    samples = [dict(id=f'{frame}_{q}', frame=frame, qtype=q, is_mcq=q == 2) for frame in frames for q in (1, 2)]

    def attention(rows):
        raw = rng.random((rows, layers, 1536)).astype(np.float32) ** 4
        return raw / raw.sum(-1, keepdims=True) * 0.5

    attn = tmp_path / 'attn'
    attn.mkdir()
    np.save(attn / 'attn_mean_q.npy', attention(len(samples)))
    np.save(attn / 'ref_attention_mean.npy', attention(len(frames)))
    (attn / 'ref_meta_mean.json').write_text(json.dumps(dict(frames=frames)))
    digest = hashlib.sha256('\n'.join(s['id'] for s in samples).encode()).hexdigest()
    (attn / 'run.json').write_text(json.dumps(dict(ids_sha256=digest)))
    store = FeatureStore.create(tmp_path / 'data' / 'cache', frames, {}, tokens=1536, hidden=24)
    for i, frame in enumerate(frames):
        store.put(frame, (rng.normal(size=(1536, 24)) + 0.5 * i).astype(np.float16), {})
    store.checkpoint()
    mcq = [s['id'] for s in samples if s['is_mcq']]
    hits = tmp_path / 'hits.npz'
    np.savez(hits, ids=np.array(mcq), div_76=np.array([1, 0, 1, 1]), qcts_mean_q_76=np.array([0, 0, 1, 0]))
    return samples, attn, hits


def test_report_end_to_end(tmp_path):
    pytest.importorskip('matplotlib')
    from drivelmm_o1_select import agile_report as report
    samples, attn, hits = small_inputs(tmp_path)
    folder, zip_path, summary = report.run(attn, tmp_path / 'data', tmp_path / 'out', samples=samples, layers=3, hits_path=hits, log=lambda m: None)
    assert summary['questions'] == 8 and summary['frames'] == 4 and summary['scenes'] == 2 and summary['checks']['matches_finished_run'] is None
    assert summary['old_results']['all']['diff'] == pytest.approx(50.0)
    assert json.loads((folder / 'summary.json').read_text(encoding='utf-8'))['keep'] == 76
    with np.load(folder / 'per_question.npz') as data:
        top = data['top']
        for s in report.SLOPES:
            for cap in summary['levels'][s]['caps']:
                for variant in agile.VARIANTS:
                    ids = data[f'ids_{s}_{cap}_{variant}']
                    assert all(len(set(row.tolist())) == 76 for row in ids)
                    assert (data[f'replaced_{s}_{cap}_{variant}'] == [76 - len(np.intersect1d(a, b)) for a, b in zip(ids, top)]).all()
    for row in summary['choices']:
        if row['variant'] == 'same':
            assert row['differs_from_same']['quantiles']['1'] == 0 and row['share_identical_to_same'] == 1
    names = zipfile.ZipFile(zip_path).namelist()
    assert {'agile_report/summary.json', 'agile_report/per_frame.npz', 'agile_report/figures/distributions.png'} <= set(names)
    assert report.format_summary(summary)


def test_report_refuses_attention_of_other_questions(tmp_path):
    from drivelmm_o1_select import agile_report as report
    samples, attn, _ = small_inputs(tmp_path)
    with pytest.raises(ValueError, match='another question set'):
        report.load_scores(attn, samples[::-1], 3, 1536)


def test_notebook_clones_the_branch_and_calls_the_report():
    cells = json.loads((ROOT / 'notebooks' / 'agile_report_kaggle.ipynb').read_text(encoding='utf-8'))['cells']
    code = '\n'.join(''.join(c['source']) for c in cells if c['cell_type'] == 'code')
    compile(code.replace('\n!', '\n#'), 'notebook', 'exec')
    assert 'agile_report.run(' in code and "'drivelmm-o1'" in code
