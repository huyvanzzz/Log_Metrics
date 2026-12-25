"""MAP: Middle-layer Attention Prediction (arXiv 2608.06411) -- the user's "MAPML".

No official code and no appendix. Paper-defined parts:
  * teacher (Eq. 1): per layer, text->vision attention averaged over heads and question
    tokens, L1-normalised over visual tokens;
  * QCTS (Eq. 2): reference question "What is shown in this image?"; teacher layer
    l* = argmax_l JS(p^l, p^l_ref);
  * predictor (Eq. 3): modality MLPs f_T, f_V, projections W_Q, W_K, RoPE, single softmax
    over visual tokens, averaged over question tokens; loss KL(p^{l*} || p_hat);
  * selection (Eq. 4): top-K0 by p_hat, then greedy argmax p_hat_i * ||v_i - B B^T v_i||
    with an orthonormal basis B; pruning before LLM layer 0, original positions.
Our choices (paper silent, all configurable): MLP sizes, d, RoPE base, optimiser,
learning rate, epochs, K0, multi-view budget mode ('global' or 'per_view').
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .common import TOKENS_PER_VIEW, view_count

REFERENCE_QUESTION = 'What is shown in this image?'

DEFAULT_PREDICTOR = dict(input_dim=2048, hidden_dim=1024, proj_dim=128, rope_base=1_000_000.0)


# ---------------------------------------------------------------- teacher (QCTS)

def layer_distribution(attention, visual_phys):
    """Eq. 1 for one layer: attention [Nq, T] (already head-averaged) -> p^l over visual tokens."""
    a = attention[:, visual_phys].mean(0)
    return a / a.sum().clamp_min(1e-12)


def l1_normalize(x, eps=1e-12):
    """FP64 L1 normalisation over the last dimension (uniform if the mass is ~0)."""
    x = x.double()
    total = x.sum(-1, keepdim=True)
    return torch.where(total > eps, x / total.clamp_min(eps), torch.full_like(x, 1.0 / x.shape[-1]))


def js_divergence(p, q):
    """Exact Jensen-Shannon divergence (natural log) in FP64 over the last dimension; 0*log0 terms are 0."""
    p, q = l1_normalize(p), l1_normalize(q)
    m = 0.5 * (p + q)

    def kl(a):
        ratio = torch.where(a > 0, a / m.clamp_min(1e-300), torch.ones_like(a))
        return torch.where(a > 0, a * ratio.log(), torch.zeros_like(a)).sum(-1)
    return (0.5 * (kl(p) + kl(q))).clamp_min(0.0)


def qcts(question_layers, reference_layers):
    """Eq. 2. Inputs [L, N] attention per layer (normalised here). Returns (teacher p^{l*} [N] FP32, l*, js [L])."""
    js = js_divergence(question_layers, reference_layers)
    best = int(js.argmax())
    return l1_normalize(question_layers[best]).float(), best, js.float()


def make_observer(store, raw=None):
    """Plan callbacks (no pruning) recording p^l at every layer for each row into `store`.
    `raw` (optional dict): also record the same head- and question-token-averaged attention to the visual tokens
    BEFORE the Eq. 1 renormalisation (used by the direct Sum24 'meanraw' ablation)."""
    def observe(ctx):
        for row in range(ctx.batch):
            phys, _ = ctx.visual(row)
            attention = ctx.attention(row, ctx.question(row))
            store.setdefault(row, []).append(layer_distribution(attention, phys).cpu())
            if raw is not None:
                raw.setdefault(row, []).append(attention[:, phys].mean(0).cpu())
        return None
    return observe


# ---------------------------------------------------------------- predictor

def _mlp(input_dim, hidden_dim):
    return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))


def _rope(x, positions, base):
    """Rotate-half RoPE (same convention as InternLM2) on [..., T, d] with positions [..., T]."""
    d = x.shape[-1]
    inv = 1.0 / (base ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
    freqs = positions.float()[..., None] * inv
    emb = torch.cat([freqs, freqs], dim=-1)
    cos, sin = emb.cos(), emb.sin()
    half = d // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin


class AttentionPredictor(nn.Module):
    """Eq. 3: p_hat_n = mean_m softmax_n(<W_Q f_T(t_m), W_K f_V(v_n)> / sqrt(d))."""

    def __init__(self, input_dim=2048, hidden_dim=1024, proj_dim=128, rope_base=1_000_000.0):
        super().__init__()
        self.config = dict(input_dim=input_dim, hidden_dim=hidden_dim, proj_dim=proj_dim, rope_base=rope_base)
        self.f_t = _mlp(input_dim, hidden_dim)
        self.f_v = _mlp(input_dim, hidden_dim)
        self.w_q = nn.Linear(hidden_dim, proj_dim, bias=False)
        self.w_k = nn.Linear(hidden_dim, proj_dim, bias=False)

    def forward(self, text, text_pos, text_mask, visual, visual_pos):
        """text [B, M, D], text_mask [B, M] bool, visual [B, N, D]. Returns log p_hat [B, N]."""
        q = _rope(self.w_q(self.f_t(text.float())), text_pos, self.config['rope_base'])
        k = _rope(self.w_k(self.f_v(visual.float())), visual_pos, self.config['rope_base'])
        logits = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])  # [B, M, N]
        probs = logits.softmax(-1) * text_mask[..., None].float()
        p = probs.sum(1) / text_mask.float().sum(1, keepdim=True).clamp_min(1)
        return p.clamp_min(1e-12).log()


def kl_loss(target, log_pred):
    """KL(target || pred), averaged over the batch."""
    target = target.float().clamp_min(1e-12)
    return (target * (target.log() - log_pred)).sum(-1).mean()


# ---------------------------------------------------------------- selection (Eq. 4)

@torch.inference_mode()
def _orthonormal_basis(columns):
    """Orthonormal basis of span(columns) [D, M]: QR, or SVD when the columns are (nearly) dependent.

    Rank uses a relative tolerance (numpy.matrix_rank convention): an absolute 1e-7 would keep FP32 noise
    directions of duplicated embeddings in the basis.
    """
    eps = torch.finfo(columns.dtype).eps * max(columns.shape)
    q, r = torch.linalg.qr(columns, mode='reduced')
    diag = r.diagonal().abs()
    if diag.numel() == 0 or bool((diag > diag.max() * eps * 10).all()):
        return q
    u, s, _ = torch.linalg.svd(columns, full_matrices=False)
    return u[:, s > s.max() * eps]


def select(importance, embeddings, k, k0):
    """Top-K0 by importance, then greedy argmax p_i * ||v_i - B B^T v_i||. Returns indices."""
    n = importance.numel()
    if not 1 <= k <= n or not 0 <= k0 <= k:
        raise ValueError(f'need 0 <= k0 <= k <= n, got k0={k0}, k={k}, n={n}')
    p = importance.float()
    v = embeddings.float()
    chosen = torch.zeros(n, dtype=torch.bool, device=v.device)
    order = []
    if k0:
        top = torch.sort(-p, stable=True).indices[:k0]  # stable on ties, like the top-K selection
        chosen[top] = True
        order.extend(int(i) for i in top)
    residual = v.clone()
    if k0:
        residual = residual - (residual @ (basis := _orthonormal_basis(v[top].T))) @ basis.T
    for _ in range(k - k0):
        norms = residual.norm(dim=-1)
        score = p * norms
        score[chosen] = float('-inf')
        nxt = int(score.argmax())
        chosen[nxt] = True
        order.append(nxt)
        direction = residual[nxt]
        length = direction.norm()
        if length > 1e-8:
            b = direction / length
            residual = residual - (residual @ b)[:, None] * b[None, :]
    return torch.tensor(order, dtype=torch.long, device=v.device)


def predictor_inputs(hidden, state):
    """Predictor inputs from the LLM input embeddings (layer-0 hidden) and token roles.

    Text = question-token embeddings, visual = projected visual tokens, both with their
    original RoPE positions. Used identically for training and for pruning.
    """
    texts, tpos, visual, vpos = [], [], [], []
    for row in range(hidden.shape[0]):
        q = torch.nonzero(state.question[row]).flatten()
        v = torch.nonzero(state.visual[row] >= 0).flatten()
        texts.append(hidden[row, q])
        tpos.append(state.positions[row, q])
        visual.append(hidden[row, v])
        vpos.append(state.positions[row, v])
    m = max(t.shape[0] for t in texts)
    b, d = hidden.shape[0], hidden.shape[-1]
    text = torch.zeros((b, m, d), dtype=hidden.dtype, device=hidden.device)
    text_pos = torch.zeros((b, m), dtype=torch.long, device=hidden.device)
    text_mask = torch.zeros((b, m), dtype=torch.bool, device=hidden.device)
    for i, (t, p) in enumerate(zip(texts, tpos)):
        text[i, :t.shape[0]], text_pos[i, :t.shape[0]], text_mask[i, :t.shape[0]] = t, p, True
    return text, text_pos, text_mask, torch.stack(visual), torch.stack(vpos)


def make_plan(predictor, tokens_per_view_kept, *, mode='global', k0_ratio=0.5, tokens_per_view=TOKENS_PER_VIEW,
              total_tokens=None, views_full=6):
    """Plan callback pruning before layer 0 with predicted importance + diversity.

    total_tokens (global mode only) keeps that many tokens over all cameras of a full sample;
    a sample with fewer cameras gets a proportional share. k0_ratio=1.0 is plain top-K.
    """
    if total_tokens is not None and mode != 'global':
        raise ValueError('total_tokens needs global mode')
    if mode not in ('global', 'per_view'):
        raise ValueError("mode must be 'global' or 'per_view'")
    if not 0 <= k0_ratio <= 1:
        raise ValueError('k0_ratio must be in [0, 1]')

    def selector(ctx):
        if ctx.layer != 0:
            raise ValueError('MAP prunes before LLM layer 0')
        with torch.inference_mode():
            log_p = predictor(*predictor_inputs(ctx.hidden, ctx.state))
        keep = []
        for row in range(ctx.batch):
            phys, ids = ctx.visual(row)
            views = view_count(int(ids.numel()), tokens_per_view)
            p = log_p[row].exp()
            v = ctx.hidden[row, phys]  # layer-0 input == projected visual embeddings
            if mode == 'global':
                if total_tokens is None:
                    k = tokens_per_view_kept * views
                else:
                    k = max(1, min(int(ids.numel()), round(total_tokens * views / views_full)))
                local = select(p, v, k, int(k0_ratio * k))
                keep.append(ids[local])
            else:
                parts = []
                for view in range(views):
                    mine = torch.nonzero(ids // tokens_per_view == view).flatten()
                    k = tokens_per_view_kept
                    local = select(p[mine], v[mine], k, int(k0_ratio * k))
                    parts.append(ids[mine[local]])
                keep.append(torch.cat(parts))
        return keep

    return {0: selector}


def save_predictor(path, predictor, meta):
    torch.save(dict(config=predictor.config, state_dict=predictor.state_dict(), meta=meta), path)


def load_predictor(path, device):
    blob = torch.load(path, map_location='cpu', weights_only=False)
    predictor = AttentionPredictor(**blob['config'])
    predictor.load_state_dict(blob['state_dict'])
    return predictor.to(device).eval(), blob['meta']
