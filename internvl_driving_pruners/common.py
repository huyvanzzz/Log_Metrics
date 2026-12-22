"""Shared helpers: token roles, per-view geometry and integer budget allocation."""
import numpy as np

EOS, PAD = 92542, 2
IMAGE_TOKEN = 92546
# <s>, </s>, <|im_end|>, <|im_start|>, <img>, </img>, <IMG_CONTEXT>
SPECIAL_TOKEN_IDS = frozenset({1, 2, 92542, 92543, 92544, 92545, 92546})
TOKENS_PER_VIEW = 256
LLM_LAYERS = 24


def question_positions(input_ids, image_positions):
    """Positions of the user-question tokens: after the last image, before <|im_end|>.

    Template tokens (`</img>`, `<|im_end|>`, `<|im_start|>assistant`) are excluded so
    "instruction"/"question" means the question text only.
    """
    ids = [int(x) for x in input_ids]
    start = int(image_positions[-1]) + 1
    if start >= len(ids):
        raise ValueError('No text tokens after image_positions')
    end = next((j for j in range(start, len(ids)) if ids[j] == EOS), len(ids))
    content = [j for j in range(start, end) if ids[j] not in SPECIAL_TOKEN_IDS]
    if content:
        return content
    content = [j for j in range(start, len(ids)) if ids[j] not in SPECIAL_TOKEN_IDS]
    return content if content else list(range(start, len(ids)))


def view_count(visual_count, tokens_per_view=TOKENS_PER_VIEW):
    if visual_count % tokens_per_view:
        raise ValueError('Visual token count must be a multiple of tokens_per_view')
    return visual_count // tokens_per_view


def allocate(weights, total, cap, minimum=1):
    """Integer counts proportional to `weights`, summing exactly to `total`.

    Each count lies in [minimum, cap]; `cap` is one integer or one per view. Overflow above
    `cap` is redistributed to the other views (water-filling), then largest-remainder rounding
    fixes the sum.
    """
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    n = w.size
    if n == 0 or not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError('weights must be finite and non-negative')
    cap = np.broadcast_to(np.asarray(cap, dtype=np.int64), (n,))
    if np.any(cap < minimum) or not (minimum * n <= total <= int(cap.sum())):
        raise ValueError(f'total={total} outside [{minimum * n}, {int(cap.sum())}]')
    if w.sum() <= 0:
        w = np.ones(n)
    counts = np.full(n, float(minimum))
    free = np.ones(n, dtype=bool)
    remaining = float(total - minimum * n)
    room = (cap - minimum).astype(np.float64)
    # Water-filling of the amount above the minimum.
    while remaining > 1e-9 and free.any():
        share = w * free
        if share.sum() <= 0:
            share = free.astype(np.float64)
        add = remaining * share / share.sum()
        over = add > room + 1e-12
        if not over.any():
            counts += add
            room -= add
            remaining = 0.0
            break
        counts[over] += room[over]
        remaining -= room[over].sum()
        room[over] = 0.0
        free &= ~over
    floor = np.floor(counts + 1e-9).astype(np.int64)
    missing = int(total - floor.sum())
    order = np.argsort(-(counts - floor), kind='stable')
    for j in order:
        if missing <= 0:
            break
        if floor[j] < cap[j]:
            floor[j] += 1
            missing -= 1
    if floor.sum() != total or floor.min() < minimum or np.any(floor > cap):
        raise RuntimeError('Budget allocation failed')
    return floor.tolist()
