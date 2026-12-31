"""PruneSID-Dyn (ICLR 2026, arXiv 2603.09480; official code github.com/ZhengyaoFang/PruneSID, commit 4ef17d9).

User decision (2026-12-31): do it as the team's 8B branch does. The token choice below is taken from
origin/drivelmm-o1 (commit 98b7769), drivelmm_o1_select/prunesid.py, which follows the official Qwen2-VL variant
(prunesid_qwen/modeling_qwen2_vl.py). Input: the projected features of one frame, all six cameras together (1536 tokens).
  1. PCA of sigmoid(features), the tokens as variables; a token joins the component with its largest |loading|;
     max(N // 4, 4) components. torch.pca_lowrank centres every token over its own features (official code), not the
     features over the tokens (paper Eq. 1).
  2. Inside a group, from the largest |loading| down, tokens more similar than max(18 N / 1536, 1) * rho to a kept
     one are dropped (official factor; paper: N / 32).
  3. Every group gets 1 token + a share in proportion to its survivors, at most 5 * ceil(N / 64) while that allows N.
  4. Survivors are taken in the order of step 2, then (only when they run out) dropped tokens by |loading|.
Not as the official code, as in the 8B branch: rho is paper Eq. 4 (the code averages the upper triangle with its zero
half, about half of it); kept tokens always stay in image order (the code: only for N > 150); a fixed PCA seed; and the
budget per frame of paper Sec. 3.4 (N' in proportion to 1 - rho), which the official code does not contain.

The question is not used, so tokens are chosen once per frame on the CPU when the run is prepared, and stored in
configs/<name>/selection.json. The budgets are scaled on ALL test questions, also in a smoke run (as the 8B branch).
"""
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from internvl_benchmark.store import atomic_json, digest, read_json, read_jsonl

from .common import TOKENS_PER_VIEW
from .config import VIEWS

VISUAL = VIEWS * TOKENS_PER_VIEW


# ------------------------------------------------------------------ token choice (8B branch)

def similarity_mean(features):
    """Eq. 4: mean cosine similarity over all pairs i < j."""
    unit = F.normalize(torch.as_tensor(features).double(), dim=-1)
    count, total = len(unit), unit.sum(0)
    return float((total @ total - unit.square().sum()) / (count * (count - 1)))


def dynamic_budgets(similarities, questions, target):
    """N' = round(scale * (1 - rho)) per frame; the scale brings the mean over the questions closest to `target`.
    `questions`: number of questions of every frame. Returns (budgets, scale)."""
    varied = 1.0 - np.asarray(similarities, dtype=np.float64)
    if not (np.isfinite(varied) & (varied > 0)).all():
        raise ValueError('the mean similarities must be below 1')

    def budgets(scale):
        return np.rint(scale * varied).astype(np.int64)

    def mean(scale):
        return float(np.average(budgets(scale), weights=questions))
    low, high = 0.0, 2.0 * (target + 1) / varied.min()
    for _ in range(100):
        middle = (low + high) / 2
        low, high = (middle, high) if mean(middle) < target else (low, middle)
    scale = min((low, high), key=lambda s: abs(mean(s) - target))
    return budgets(scale), scale


def components(features, count, seed):
    """|loadings| [tokens, count] of the randomised PCA with its own seed; the global random state is left as it was."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return torch.pca_lowrank(torch.sigmoid(features).T, q=count)[2].abs()


def suppress(similarity, strength, threshold):
    """Positions kept in a group, strongest first; a kept token removes those more similar to it than `threshold`."""
    left, kept = strength.copy(), []
    while left.max(initial=0) > 0:
        best = int(left.argmax())
        kept.append(best)
        left[similarity[best] > threshold] = 0
        left[best] = 0
    return kept


def quotas(members, survivors, budget):
    """Tokens per group, `budget` in total."""
    if int(members.sum()) < budget:
        raise ValueError(f'{int(members.sum())} tokens cannot fill a budget of {budget}')
    lower = members.clamp(max=1)
    upper = torch.minimum(survivors, members).clamp(max=5 * math.ceil(budget / 64))
    while int(upper.sum()) < budget:
        upper = torch.minimum(upper + 1, members)
    share = ((survivors / survivors.sum()).cumsum(0) * (budget - int(lower.sum()))).round().long()
    counts = torch.minimum(share.diff(prepend=share.new_zeros(1)) + lower, upper)
    for group in survivors.argsort(descending=True, stable=True).tolist():
        counts[group] += min(int(upper[group] - counts[group]), budget - int(counts.sum()))
    return counts


def select_frame(features, budget, seed, similarity=None):
    """`budget` token ids of one frame, increasing. `features` [tokens, hidden]; `similarity`: its rho if known."""
    x = torch.as_tensor(features).float()
    similarity = similarity_mean(x) if similarity is None else similarity
    loadings = components(x, max(budget // 4, 4), seed)
    group = loadings.argmax(1)
    unit = F.normalize(x, dim=-1)
    cosine = (unit @ unit.T).numpy()
    threshold = max(budget / (len(x) / 18), 1) * similarity
    order, members, survivors = [], [], []
    for g in range(loadings.shape[1]):
        ids = torch.where(group == g)[0].numpy()
        strength = loadings[ids, g].numpy()
        kept = suppress(cosine[np.ix_(ids, ids)], strength, threshold)
        chosen = set(kept)
        rest = [i for i in np.argsort(-strength, kind='stable') if i not in chosen]
        order.append(ids[kept + rest])
        members.append(len(ids))
        survivors.append(len(kept))
    counts = quotas(torch.tensor(members), torch.tensor(survivors), budget).tolist()
    return np.sort(np.concatenate([ids[:count] for ids, count in zip(order, counts)]))


# ------------------------------------------------------------------ one choice per frame, stored with the config

def select_all(rows, features, target, seed):
    """{feature_key: ids} for every frame of `rows` (the whole test split) and statistics over the questions."""
    index, questions = {}, {}
    for row in rows:
        key = row['feature_key']
        index[key] = row['feature_index']
        questions[key] = questions.get(key, 0) + 1

    def tokens(key):
        x = np.array(features[index[key]])
        if x.shape[:-1] != (VIEWS, TOKENS_PER_VIEW) or not np.isfinite(x).all():
            raise ValueError(f'Invalid projected features of frame {key}: shape {x.shape}')
        return torch.from_numpy(x.reshape(VISUAL, -1)).float()
    started = time.perf_counter()
    similarity = {key: similarity_mean(tokens(key)) for key in index}
    budgets, scale = dynamic_budgets(list(similarity.values()), list(questions.values()), target)
    if not 0 < budgets.min() <= budgets.max() <= VISUAL:
        raise ValueError(f'budgets {budgets.min()}..{budgets.max()} are outside 1..{VISUAL}')
    frames = {key: select_frame(tokens(key), n, seed, similarity[key]).tolist() for key, n in zip(index, budgets.tolist())}
    weights = list(questions.values())
    per_view = [np.bincount(np.asarray(ids) // TOKENS_PER_VIEW, minlength=VIEWS) for ids in frames.values()]
    stats = dict(frames=len(frames), questions=len(rows), scale=scale,
                 tokens_min=int(budgets.min()), tokens_mean=float(np.average(budgets, weights=weights)),
                 tokens_max=int(budgets.max()), tokens_per_view=np.average(per_view, axis=0, weights=weights).tolist(),
                 similarity_mean=float(np.average(list(similarity.values()), weights=weights)),
                 seconds=time.perf_counter() - started)
    return frames, stats


def freeze(config, folder, rows, open_features):
    """Config + the sha256 of its selection.json. An existing selection is reused, never computed again.
    `rows`: all test questions; `open_features()` -> array-like [frame, 6, 256, hidden]."""
    folder = Path(folder)
    path = folder / 'selection.json'
    if (folder / 'config.json').exists():
        saved = read_json(folder / 'config.json')
        if {k: saved.get(k) for k in config} != config:
            raise ValueError(f"Config {config['name']} already exists with different settings; rename it or use a new OUTPUT")
        load_selection(folder.parent.parent, saved)
        return saved
    frames, stats = select_all(rows, open_features(), config['total_tokens'], config['seed'])
    atomic_json(path, dict(stats=stats, frames=frames))
    return dict(config, selection_sha256=digest(path))


def load_selection(root, config):
    path = Path(root) / 'configs' / config['name'] / 'selection.json'
    if not path.exists() or digest(path) != config['selection_sha256']:
        raise ValueError(f'{path} is missing or changed; use a new OUTPUT')
    return read_json(path)


def make_plan(frames):
    """Prune before layer 0 with the tokens chosen for the frame of every row (their number differs between frames)."""
    def selector(ctx):
        if ctx.layer != 0 or ctx.rows is None:
            raise ValueError('PruneSID prunes before layer 0 and needs the batch rows')
        return [torch.tensor(frames[row['feature_key']], dtype=torch.long) for row in ctx.rows]
    return {0: selector}


def check(root, names):
    """Every generated row kept exactly the tokens chosen for its frame. One summary row per PruneSID config."""
    root, report = Path(root), []
    rows = {r['eval_id']: r for r in read_jsonl(root / 'inputs.jsonl')}
    for name in names:
        config = read_json(root / 'configs' / name / 'config.json')
        if config['method'] != 'prunesid':
            continue
        selection = load_selection(root, config)
        predictions = read_jsonl(root / 'configs' / name / 'predictions.jsonl')
        for p in predictions:
            if p['kept_ids'] != {'0': selection['frames'][rows[p['eval_id']]['feature_key']]}:
                raise AssertionError(f"{name}: eval_id {p['eval_id']} did not keep the tokens chosen for its frame")
        report.append(dict(config=name, rows=len(predictions), matches_selection=True,
                           kept_mean_of_rows=float(np.mean([len(p['kept_ids']['0']) for p in predictions])),
                           **{f'split_{k}': v for k, v in selection['stats'].items()}))
    return report
