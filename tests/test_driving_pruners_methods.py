"""Algorithm tests for Prune2Drive, MVPruner and MAP selection (no model needed)."""
import numpy as np
import pytest
import torch
from torch.nn import functional as F

from internvl_driving_pruners.common import allocate, question_positions


def official_farway_point_sampling(hidden_states, k):
    """Verbatim logic of Prune2Drive's modeling_llama.py farway_point_sampling (select_indices=None)."""
    def compute_distance_matrix(states):
        normalized = F.normalize(states, p=2, dim=1)
        distances = 1 - torch.matmul(normalized, normalized.T)
        distances.fill_diagonal_(float('inf'))
        return distances

    def find_most_isolated_point(dist_matrix, excluded_mask):
        available = dist_matrix.clone()
        available[:, excluded_mask] = float('-inf')
        row_mins, _ = available.min(dim=1)
        row_mins[excluded_mask] = float('-inf')
        return row_mins.argmax()

    def find_farthest_point(dist_matrix, selected_mask, excluded_mask):
        if selected_mask.sum() == 0:
            return find_most_isolated_point(dist_matrix, excluded_mask)
        mins, _ = dist_matrix[selected_mask, :].min(dim=0)
        mins[excluded_mask] = float('-inf')
        return mins.argmax()

    dist = compute_distance_matrix(hidden_states)
    selected = torch.zeros(dist.shape[0], dtype=torch.bool)
    result = []
    for _ in range(k):
        nxt = find_farthest_point(dist, selected, selected)
        selected[nxt] = True
        result.append(nxt.item())
    return torch.tensor(result)


@pytest.mark.parametrize('seed', range(5))
def test_tfps_matches_official_code(seed):
    from internvl_driving_pruners.prune2drive import farthest_point_sampling
    torch.manual_seed(seed)
    for dtype in (torch.float32, torch.float16):  # FP16 = the hidden dtype on GPU, as in the official code
        x = torch.randn(256, 64).to(dtype)
        for k in (1, 5, 17, 64, 256):
            assert farthest_point_sampling(x, k).tolist() == official_farway_point_sampling(x, k).tolist()


def test_allocate_sums_caps_and_is_proportional():
    assert allocate([1, 1, 1, 1, 1, 1], 384, 256) == [64] * 6
    counts = allocate([100, 1, 1, 1, 1, 1], 384, 256)  # view 0 would exceed 256
    assert sum(counts) == 384 and max(counts) == 256 and min(counts) >= 1
    assert allocate([0, 0, 1], 3, 5) == [1, 1, 1]
    with pytest.raises(ValueError):
        allocate([1, 1], 11, 5)


def test_question_positions_excludes_template_tokens():
    ids = [1, 92543, 7, 92544, 92546, 92546, 92545, 13, 30, 31, 92542, 92543, 40, 13]
    image = [4, 5]
    assert question_positions(ids, image) == [7, 8, 9]


def test_prune2drive_plan_counts_per_view():
    from internvl_driving_pruners.engine import PruneContext, TokenState
    from internvl_driving_pruners.prune2drive import make_plan, view_counts
    torch.manual_seed(0)
    views, per = 3, 8
    width = 2 + views * per
    hidden = torch.randn(1, width, 12)
    visual = torch.full((1, width), -1)
    visual[0, 1:1 + views * per] = torch.arange(views * per)
    state = TokenState(mask=torch.ones(1, width, dtype=torch.long), positions=torch.arange(width)[None],
                       visual=visual, question=torch.zeros(1, width, dtype=torch.bool))
    counts = view_counts([0.2, 0.5, 0.3], 12, tokens_per_view=per)
    assert sum(counts) == 12
    keep = make_plan(1, counts, tokens_per_view=per)[1](PruneContext(None, 1, hidden, state))[0]
    got = np.bincount((keep // per).numpy(), minlength=views).tolist()
    assert got == counts


def test_ccts_matches_bruteforce_greedy():
    from internvl_driving_pruners.mvpruner import ccts, uniqueness
    torch.manual_seed(3)
    x = torch.randn(20, 8)
    dist, u = uniqueness(x)
    r = torch.rand(20)
    got = ccts(dist, r, 7).tolist()
    expected = [int(r.argmax())]
    for _ in range(6):
        best, value = None, -1.0
        for j in range(20):
            if j in expected:
                continue
            score = min(float(dist[i, j]) for i in expected) * float(r[j])
            if score > value:
                best, value = j, score
        expected.append(best)
    assert got == expected
    assert torch.allclose(u, dist.min(1).values) and torch.isfinite(u).all()


def test_mvpruner_budgets():
    from internvl_driving_pruners.mvpruner import average_tokens, budget_from_average, stage1_counts, stage2_counts
    # Eq. 3: proportional to S^u_p, exact total K1.
    counts = stage1_counts([0.2, 0.2, 0.4, 0.2, 0.2, 0.2], 768, 256)
    assert counts == [110, 110, 218, 110, 110, 110]
    # Eq. 6 with normalised S^r, S^u: equal shares -> k2 proportional to k1.
    assert stage2_counts([1.0] * 2, [1.0] * 2, [100, 100], 50) == [25, 25]
    # View 0 more relevant than its diversity share -> more tokens; weights k1*(1+Sr-Su).
    got = stage2_counts([3.0, 1.0], [1.0, 1.0], [100, 100], 50)  # weights 100*1.25, 100*0.75
    assert got == [31, 19] or got == [32, 18]
    assert stage2_counts([0.0, 1.0], [1.0, 0.0], [10, 40], 12)[0] >= 1  # minimum one per view
    # Paper budget: average over 24 layers, stage ratios r and r^2.
    for total, expected in ((153, (261, 45)), (76, (139, 13))):
        k1, k2 = budget_from_average(total, 0, 12, layers=24, visual=1536)
        assert (k1, k2) == expected and average_tokens(k1, k2, 0, 12, layers=24, visual=1536) == total
        assert abs(k2 / k1 - k1 / 1536) < 0.01  # r2 ~= r1 = r


def test_mvpruner_relevance_is_mean_cosine_to_text_tokens():
    from internvl_driving_pruners.mvpruner import relevance
    torch.manual_seed(1)
    x, t = torch.randn(5, 7), torch.randn(3, 7)
    expected = torch.stack([torch.stack([torch.nn.functional.cosine_similarity(x[i], t[j], dim=0)
                                         for j in range(3)]).mean() for i in range(5)])
    assert torch.allclose(relevance(x, t), expected, atol=1e-6)


def test_mvpruner_plan_two_stages_on_tiny_context():
    from internvl_driving_pruners.engine import PruneContext, TokenState, compact
    from internvl_driving_pruners.mvpruner import make_plan
    torch.manual_seed(0)
    views, per, width = 2, 8, 20
    hidden = torch.randn(1, width, 12)
    visual = torch.full((1, width), -1)
    visual[0, 1:17] = torch.arange(16)
    question = torch.zeros(1, width, dtype=torch.bool)
    question[0, 17:19] = True
    state = TokenState(mask=torch.ones(1, width, dtype=torch.long), positions=torch.arange(width)[None],
                       visual=visual, question=question)
    log = []
    plan = make_plan(0, 2, 8, 4, tokens_per_view=per, log=log)
    keep1 = plan[0](PruneContext(None, 0, hidden, state))
    assert keep1[0].numel() == 8
    hidden2, state2 = compact(hidden, state, keep1)

    class FakeCtx(PruneContext):
        def attention(self, row, queries):
            t = self.hidden.shape[1]
            return torch.arange(t, dtype=torch.float32).expand(len(queries), t).softmax(-1)
    keep2 = plan[2](FakeCtx(None, 2, hidden2, state2))
    assert set(keep2[0].tolist()) <= set(keep1[0].tolist())
    assert sum(log[0]['k1']) == 8 and sum(log[0]['k2']) == keep2[0].numel() == 4
    assert all(1 <= b <= a for a, b in zip(log[0]['k1'], log[0]['k2']))
    assert 0 <= log[0]['relevance_negative_fraction'] <= 1


def test_map_select_matches_naive_projection():
    from internvl_driving_pruners.map_method import select
    torch.manual_seed(5)
    v = torch.randn(30, 10)
    p = torch.rand(30)
    got = select(p, v, 8, 3).tolist()
    chosen = torch.topk(p, 3).indices.tolist()
    for _ in range(5):
        basis = torch.linalg.qr(v[chosen].T, mode='reduced').Q
        residual = (v - (v @ basis) @ basis.T).norm(dim=-1)
        score = p * residual
        score[chosen] = -1
        chosen.append(int(score.argmax()))
    assert sorted(got) == sorted(chosen) and got[:3] == torch.topk(p, 3).indices.tolist()


def test_map_qcts_and_predictor_shapes():
    from internvl_driving_pruners.map_method import AttentionPredictor, js_divergence, kl_loss, qcts
    q = torch.softmax(torch.randn(4, 12), -1)
    ref = q.clone()
    ref[2] = torch.softmax(torch.randn(12), -1)
    teacher, best, js = qcts(q, ref)
    assert best == 2 and torch.allclose(teacher, q[2]) and js[0] < 1e-6
    assert float(js_divergence(q[0], q[0])) < 1e-6
    model = AttentionPredictor(input_dim=16, hidden_dim=8, proj_dim=4)
    log_p = model(torch.randn(2, 3, 16), torch.arange(3).expand(2, 3), torch.tensor([[1, 1, 0], [1, 1, 1]]).bool(),
                  torch.randn(2, 12, 16), torch.arange(10, 22).expand(2, 12))
    assert log_p.shape == (2, 12) and torch.allclose(log_p.exp().sum(-1), torch.ones(2), atol=1e-5)
    loss = kl_loss(q[:2], log_p)
    loss.backward()
    assert torch.isfinite(loss)


# --- Oracles ported from the team's internvl_map_qcts (origin/internvl2-5-2b-benchmark) -------------

def _team_l1(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float64)
    d = x.sum(-1, keepdims=True)
    return np.where(d > eps, x / np.where(d > eps, d, 1.0), 1.0 / x.shape[-1])


def _team_js(p_all, p_ref):
    p, q = _team_l1(p_all), _team_l1(p_ref)
    m = 0.5 * (p + q)
    rp = np.ones_like(p); np.divide(p, m, out=rp, where=p > 0)
    rq = np.ones_like(q); np.divide(q, m, out=rq, where=q > 0)
    kl_pm = np.sum(np.where(p > 0, p * np.log(rp), 0.0), axis=-1)
    kl_qm = np.sum(np.where(q > 0, q * np.log(rq), 0.0), axis=-1)
    return np.maximum(0.5 * (kl_pm + kl_qm), 0.0)


def _team_diversity(s, v, k, k0):
    s = np.asarray(s, dtype=np.float32); v = np.asarray(v, dtype=np.float32)
    r0 = np.argsort(-s, kind='stable')[:k0]
    q_mat, r_mat = np.linalg.qr(v[r0].T, mode='reduced')
    diag = np.abs(np.diag(r_mat))
    if not np.all(diag > 1e-7):
        u, sv, _ = np.linalg.svd(v[r0].T, full_matrices=False)
        q_mat = u[:, sv > 1e-7]
    residual = v - (v @ q_mat) @ q_mat.T
    res_sq = np.einsum('ij,ij->i', residual, residual)
    chosen = r0.tolist(); mask = np.zeros(len(s), dtype=bool); mask[r0] = True
    for _ in range(k - k0):
        cand = s * np.sqrt(np.maximum(res_sq, 0.0)); cand[mask] = -1.0
        nxt = int(np.argmax(cand)); chosen.append(nxt); mask[nxt] = True
        u_vec = residual[nxt]; n = float(np.linalg.norm(u_vec))
        if n > 1e-8:
            q = u_vec / n; proj = residual @ q
            residual = residual - proj[:, None] * q[None, :]
            res_sq = np.maximum(res_sq - proj * proj, 0.0)
    return sorted(chosen)


def test_qcts_js_matches_team_implementation():
    from internvl_driving_pruners.map_method import js_divergence, qcts
    rng = np.random.default_rng(5)
    for _ in range(20):
        p = rng.dirichlet(np.full(300, 0.3), size=24) * rng.uniform(0.2, 1.0, (24, 1))
        q = rng.dirichlet(np.full(300, 0.3), size=24) * 0.7
        p[3, :50] = 0.0  # exact zeros
        ours = js_divergence(torch.from_numpy(p), torch.from_numpy(q)).numpy()
        assert np.allclose(ours, _team_js(p, q), rtol=1e-12, atol=1e-15)
        teacher, best, _ = qcts(torch.from_numpy(p.astype(np.float32)), torch.from_numpy(q.astype(np.float32)))
        assert best == int(np.argmax(_team_js(p.astype(np.float32), q.astype(np.float32))))
        assert np.allclose(teacher.numpy(), _team_l1(p[best].astype(np.float32)), atol=1e-7)


def test_diversity_matches_team_implementation_incl_ties_and_duplicates():
    from internvl_driving_pruners.map_method import select
    rng = np.random.default_rng(6)
    for trial in range(6):
        v = rng.standard_normal((400, 128)).astype(np.float32)  # D > K, as in the real 2048-d embeddings
        s = rng.integers(1, 30, 400).astype(np.float32)  # many ties
        if trial % 2:
            v[10:20] = v[0]  # duplicated embeddings -> rank-deficient top-K0 basis
            s[0:20] = 100.0
        for k, k0 in ((40, 20), (60, 30), (25, 25)):
            ours = sorted(select(torch.from_numpy(s), torch.from_numpy(v), k, k0).tolist())
            if trial % 2 == 0:  # full-rank top-K0: identical to the team's implementation
                assert ours == _team_diversity(s, v, k, k0)
            else:  # duplicated embeddings: the exact Eq. 4 in FP64 with the true rank
                assert ours == _exact_eq4(s, v, k, k0)


def _exact_eq4(s, v, k, k0):
    v = v.astype(np.float64)
    chosen = list(np.argsort(-s, kind='stable')[:k0])
    for _ in range(k - k0):
        u, sv, _ = np.linalg.svd(v[chosen].T, full_matrices=False)
        basis = u[:, sv > sv.max() * 1e-9]
        residual = np.linalg.norm(v - (v @ basis) @ basis.T, axis=1)
        score = s * residual
        score[chosen] = -1
        chosen.append(int(np.argmax(score)))
    return sorted(int(i) for i in chosen)
