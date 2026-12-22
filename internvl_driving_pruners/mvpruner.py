"""MVPruner (ECCV 2026, arXiv 2606.27660 v2): two-stage view-adaptive pruning inside the LLM.

No official code was found, so this follows the paper's Sec. 3.4-3.6, Algorithm 1 and Sec. 4.1 as literally
as possible. Places the paper leaves open are marked `# CHOICE` and listed in docs/internvl_driving_pruners.md.

Notation: P views, M tokens per view, X^t_I instruction (question) tokens.
Stage 1 (before `stage1_layer`; paper: layer 0, i.e. on the input embeddings)
  DRA  Eq. 1-3: d(x_i, x_j) = 1 - cos(x_i, x_j);  S^u_{p,i} = min_{j!=i} d;  S^u_p = mean_i S^u_{p,i}
       k_{1,p} = r1 * P * Ŝ^u_p * M with Ŝ^u_p = S^u_p / sum_q S^u_q, so the mean retention is r1.
  CCTS Alg. 1 / Eq. 4: R_{p,i} = cos(x_{p,i}, X^t_I) (Fig. 3: cosine to the text tokens, then mean);
       S = {argmax R}; repeat j* = argmax_{j not in S} U_j * R_j with U_j = min_{i in S} d(x_i, x_j).
Stage 2 (before `stage2_layer`; paper: layer 16)
  IRA  Eq. 5-6: S^r_{p,i} = mean over instruction queries of the attention to token i;  S^r_p = mean_i
       k_{2,p} = r2 * (1 + Ŝ^r_p - Ŝ^u_p) * k_{1,p}, Ŝ normalised over views ("compensatory normalization").
  ITS  keep the top-k_{2,p} tokens of view p by S^r_{p,i}.
Budget (Sec. 4.1): "applied before layers 0 and 16, with average pruning ratios of r and r^2"; the reported
ratio is the average token reduction over all LLM layers. `budget_from_average` turns an average visual-token
count (e.g. 153 or 76 of 1536) into the two stage totals K1 = r*N and K2 = r^2*N.
"""
import math

import torch
from torch.nn import functional as F

from .common import TOKENS_PER_VIEW, allocate, view_count


def _views(ids, tokens_per_view):
    return ids // tokens_per_view


def budget_from_average(total_tokens, stage1_layer, stage2_layer, *, layers, visual):
    """(K1, K2) so that the visual tokens averaged over all `layers` equal `total_tokens`.

    Layers < stage1 see `visual` tokens, stage1..stage2-1 see K1, stage2.. see K2, with K1 = r*N, K2 = r^2*N
    (paper Sec. 4.1). r solves the quadratic; K1 is rounded and K2 is then set so the average is as close as an
    integer allows. CHOICE: rounding K1 first, then K2.
    """
    s1, s2, n, t = stage1_layer, stage2_layer, visual, total_tokens
    if not 0 <= s1 < s2 < layers:
        raise ValueError('need 0 <= stage1_layer < stage2_layer < layers')
    a, b, c = (layers - s2) * n, (s2 - s1) * n, s1 * n - layers * t
    r = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
    k1 = int(round(r * n))
    k2 = int(round((layers * t - s1 * n - (s2 - s1) * k1) / (layers - s2)))
    if not 0 < k2 <= k1 <= n:
        raise ValueError(f'total_tokens={t} gives an infeasible two-stage budget (K1={k1}, K2={k2})')
    return k1, k2


def average_tokens(k1, k2, stage1_layer, stage2_layer, *, layers, visual):
    s1, s2 = stage1_layer, stage2_layer
    return (s1 * visual + (s2 - s1) * k1 + (layers - s2) * k2) / layers


@torch.inference_mode()
def uniqueness(states):
    """Return (D, S^u_i): pairwise cosine distance (diag=+inf, Eq. 1 needs i != j) and per-token min (Eq. 2)."""
    x = F.normalize(states.float(), p=2, dim=-1)
    dist = 1 - x @ x.T
    dist.fill_diagonal_(float('inf'))
    return dist, dist.min(dim=1).values


@torch.inference_mode()
def relevance(states, text):
    """R_{p,i} = mean_j cos(x_i, t_j) over the instruction tokens (Alg. 1 line 3, Fig. 3 'cos -> mean')."""
    return (F.normalize(states.float(), dim=-1) @ F.normalize(text.float(), dim=-1).T).mean(1)


@torch.inference_mode()
def ccts(dist, relevance, k):
    """Algorithm 1: greedy argmax U*R, initialised with argmax R. Returns local indices.
    Ties go to the lowest index (torch.argmax returns the first maximum)."""
    n = dist.shape[0]
    if not 1 <= k <= n:
        raise ValueError(f'k={k} outside 1..{n}')
    selected = torch.zeros(n, dtype=torch.bool, device=dist.device)
    first = int(relevance.argmax())
    selected[first] = True
    order = [first]
    nearest = dist[first].clone()
    for _ in range(k - 1):
        score = nearest * relevance
        score[selected] = float('-inf')
        nxt = int(score.argmax())
        selected[nxt] = True
        order.append(nxt)
        nearest = torch.minimum(nearest, dist[nxt])
    return torch.tensor(order, dtype=torch.long, device=dist.device)


def _normalize_relevance(r, mode):
    if mode == 'raw':
        return r  # paper-literal: R is the cosine itself
    if mode == 'minmax':
        # Optional deviation: raw cosine can be negative, which makes argmax(U*R) prefer near-duplicates for
        # those tokens. Min-max to (0, 1] like CDPruner. Not in the paper.
        return (r - r.min() + 1e-6) / (r.max() - r.min() + 1e-6)
    raise ValueError("relevance_norm must be 'raw' or 'minmax'")


def _shares(values):
    """Normalise per-view scores to sum to 1 (uniform if all are zero)."""
    total = float(sum(values))
    return [v / total for v in values] if total > 0 else [1.0 / len(values)] * len(values)


def stage1_counts(diversity, k1_total, tokens_per_view):
    """Eq. 3: k_{1,p} proportional to S^u_p, summing exactly to K1 = r1*P*M.
    CHOICE: largest-remainder rounding; counts above M are capped and the overflow goes to the other views."""
    return allocate(diversity, k1_total, tokens_per_view, minimum=1)


def stage2_counts(relevance_views, diversity_views, k1, k2_total):
    """Eq. 6 with Ŝ^r_p, Ŝ^u_p normalised over views: k_{2,p} proportional to k_{1,p} * (1 + Ŝ^r_p - Ŝ^u_p).
    CHOICE: scaled to sum exactly to K2 (= r2 * K1), each count in [1, k_{1,p}]."""
    sr, su = _shares(relevance_views), _shares(diversity_views)
    weights = [k * max(1.0 + r - u, 0.0) for k, r, u in zip(k1, sr, su)]
    return allocate(weights, k2_total, list(k1), minimum=1)


def make_plan(stage1_layer, stage2_layer, k1_total, k2_total, *, tokens_per_view=TOKENS_PER_VIEW,
              relevance_norm='raw', log=None):
    """Two plan callbacks keeping K1 visual tokens before `stage1_layer` and K2 before `stage2_layer`.
    `log` (optional list) receives per-row budget diagnostics."""
    if not stage1_layer < stage2_layer:
        raise ValueError('stage1_layer must be smaller than stage2_layer')
    if not 1 <= k2_total <= k1_total:
        raise ValueError('need 1 <= K2 <= K1')
    shared = {}

    def stage1(ctx):
        keep, shared['diversity'], shared['k1'], shared['negative'] = [], [], [], []
        for row in range(ctx.batch):
            phys, ids = ctx.visual(row)
            views = view_count(int(ids.numel()), tokens_per_view)
            hidden = ctx.hidden[row]
            text = hidden[ctx.question(row)]
            per_view, raw_u, negative = [], [], 0
            for p in range(views):
                mine = _views(ids, tokens_per_view) == p
                states = hidden[phys[mine]]
                dist, u = uniqueness(states)
                r = relevance(states, text)
                negative += int((r < 0).sum())
                per_view.append((ids[mine], dist, r))
                raw_u.append(float(u.mean()))
            counts = stage1_counts(raw_u, k1_total, tokens_per_view)
            chosen = []
            for (view_ids, dist, r), k in zip(per_view, counts):
                local = ccts(dist, _normalize_relevance(r, relevance_norm), k)
                chosen.append(view_ids[local])
            keep.append(torch.cat(chosen))
            shared['diversity'].append(raw_u)
            shared['k1'].append(counts)
            shared['negative'].append(negative / int(ids.numel()))
        return keep

    def stage2(ctx):
        keep = []
        for row in range(ctx.batch):
            phys, ids = ctx.visual(row)
            # CHOICE: attention averaged over all heads of this layer (the paper does not say).
            attention = ctx.attention(row, ctx.question(row))  # [Nq, T]
            score = attention[:, phys].mean(0)  # S^r_{p,i}, Eq. 5
            k1 = shared['k1'][row]
            groups = [_views(ids, tokens_per_view) == p for p in range(len(k1))]
            if [int(g.sum()) for g in groups] != list(k1):
                raise RuntimeError('Stage-2 view sizes differ from stage-1 budgets')
            view_relevance = [float(score[g].mean()) for g in groups]  # S^r_p
            k2 = stage2_counts(view_relevance, shared['diversity'][row], k1, k2_total)
            chosen = []
            for g, k in zip(groups, k2):
                view_score = score[g]
                top = torch.sort(-view_score, stable=True).indices[:k]  # ITS, ties -> lower index
                chosen.append(ids[g][top])
            keep.append(torch.cat(chosen))
            if log is not None:
                log.append(dict(diversity=shared['diversity'][row], k1=list(k1), k2=list(k2),
                                view_relevance=view_relevance,
                                relevance_negative_fraction=shared['negative'][row]))
        return keep

    return {int(stage1_layer): stage1, int(stage2_layer): stage2}
