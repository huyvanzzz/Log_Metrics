"""Token choice after AgilePruner (ICLR 2026, Sec. 4.3) with the LLM attention scores, on the projected features of one frame. CPU.

Tokens are visited from the highest score down; a kept token removes every later one closer to it than
tau = min(rank * slope * factor, cap), cosine distance on the features, rank = the kept token's own 1-based rank by score.
If fewer than `keep` survive, the best-scored tokens not kept yet fill the rest (also removed ones), as in the authors' code.

Paper / code: slope 0.01, cap 0.25, factor = erank of the image / 90. Here the three are arguments, and the factor can also
come from the entropy of the question's scores (`factors`). The scores are not the [CLS] attention of the paper.
"""
import numpy as np
import torch

STRETCH = 0.2        # erank_stretch: one std of erank over the frames moves the factor by this much (our choice, not in the paper)
VARIANTS = ('same', 'erank', 'erank_stretch', 'entropy', 'exp_entropy')      # 'same' = no adaptation (factor 1)


def effective_rank(features, centre=True, views=1):
    """exp of the entropy of the singular values (each divided by their sum) of [tokens, hidden].
    `centre`: subtract the mean token first, as the authors' code does; the paper's formula does not.
    `views`: the tokens are that many images in a row, and each one loses its own mean token (1: one mean over all of them)."""
    x = torch.as_tensor(np.asarray(features)).double()
    if len(x) % views:
        raise ValueError(f'{len(x)} tokens are not {views} images of the same size')
    if centre:
        x = x.reshape(views, -1, x.shape[1])
        x = (x - x.mean(1, keepdim=True)).flatten(0, 1)
    gram = x @ x.T if x.shape[0] <= x.shape[1] else x.T @ x
    values = torch.linalg.eigvalsh(gram).clamp(min=1e-12).sqrt()
    p = values / values.sum()
    return float(torch.exp(-(p * (p + 1e-12).log()).sum()))


def entropy(scores):
    """[questions] Shannon entropy (nats) of every row of the non-negative [questions, tokens] scores, divided by its sum."""
    p = np.asarray(scores, dtype=np.float64)
    p = p / p.sum(1, keepdims=True)
    return -(p * np.log(np.where(p > 0, p, 1))).sum(1)


def distances(features):
    """[tokens, tokens] float32 cosine distances, never below 0 (rounding would otherwise remove duplicates at tau = 0)."""
    x = torch.as_tensor(np.asarray(features)).float()
    unit = x / (x.norm(dim=-1, keepdim=True) + 1e-8)
    return (1.0 - unit @ unit.T).clamp(min=0).numpy()


def ranking(scores):
    """Token ids from the highest score down (ties: lower id first, as scores.top_k)."""
    return np.argsort(-np.asarray(scores), kind='stable')


def select(order, dist, keep, slope, cap, factor=1.0):
    """(ids in the order they are chosen, number chosen before the fill). `order`: `ranking(scores)`; `dist`: `distances`."""
    order = np.asarray(order)
    tokens = len(order)
    if not 1 <= keep <= tokens or dist.shape != (tokens, tokens) or min(slope, cap, factor) < 0:
        raise ValueError('need 1 <= keep <= tokens, a [tokens, tokens] distance matrix and non-negative slope, cap and factor')
    alive = np.ones(tokens, dtype=bool)         # by rank
    chosen, rank = [], 0
    while len(chosen) < keep and rank < tokens:
        rest = alive[rank:]
        step = int(rest.argmax())
        if not rest[step]:
            break
        rank += step
        chosen.append(rank)
        alive[rank] = False
        alive &= dist[order[rank]].take(order) >= min((rank + 1) * (slope * factor), cap)
        rank += 1
    found = len(chosen)
    if found < keep:
        used = np.zeros(tokens, dtype=bool)
        used[chosen] = True
        chosen += np.flatnonzero(~used)[:keep - found].tolist()
    return order[chosen], found


def factors(erank_frames, slot, entropy, entropy_all=None):
    """{variant: factor [questions]}. `erank_frames` [frames]: their mean and std are the reference; `slot[n]`: frame of question n.
    `entropy` [questions]: entropy of the normalised scores; `entropy_all`: the questions whose mean is the reference (default: these)."""
    erank_frames, slot = np.asarray(erank_frames, dtype=np.float64), np.asarray(slot)
    entropy = np.asarray(entropy, dtype=np.float64)
    entropy_all = entropy if entropy_all is None else np.asarray(entropy_all, dtype=np.float64)
    if slot.shape != entropy.shape:
        raise ValueError('one frame slot and one entropy per question')
    mean, std = erank_frames.mean(), erank_frames.std()
    erank = erank_frames[slot]
    stretched = np.ones_like(erank) if std == 0 else np.maximum(0.0, 1.0 + STRETCH * (erank - mean) / std)
    return dict(same=np.ones_like(erank), erank=erank / mean, erank_stretch=stretched,
                entropy=entropy / entropy_all.mean(), exp_entropy=np.exp(entropy) / np.exp(entropy_all).mean())
