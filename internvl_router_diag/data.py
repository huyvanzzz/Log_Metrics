"""The prepared run2 data: identity check, row groups and the diverse question selection (numpy only)."""
from pathlib import Path
import numpy as np
from internvl_benchmark.store import read_json
from .config import GROUP_PREFIX_TOKENS, RUN2_FILES, RUN2_META, RUN2_SPLIT_SIZES, RUN2_TEST_FRAMES, SEED


def check_prepared(folder):
    """The prepared folder must be the run2 data: content identities of the manifest and the split sizes. Returns a receipt that also
    says whether `dataset.npz` matched byte for byte (reported only)."""
    folder = Path(folder)
    manifest = read_json(folder / 'manifest.json')
    meta = manifest['meta']
    wrong = {k: (meta.get(k), v) for k, v in RUN2_META.items() if meta.get(k) != v}
    wrong.update({n: (manifest['files'].get(n), v) for n, v in RUN2_FILES['required'].items() if manifest['files'].get(n) != v})
    if wrong:
        raise ValueError('Prepared data differs from run2 (diagnostics are only valid on the run2 data): ' + repr(wrong))
    return dict(identity='run2', meta={k: meta[k] for k in RUN2_META},
                bytes_equal={n: manifest['files'].get(n) == v for n, v in RUN2_FILES['reported'].items()})


def check_arrays(arrays):
    """Split sizes and the number of test frames of the labelled table."""
    sizes = tuple(int((arrays['split'] == s).sum()) for s in range(3))
    frames = len(np.unique(arrays['frame_row'][arrays['split'] == 2]))
    if sizes != RUN2_SPLIT_SIZES or frames != RUN2_TEST_FRAMES:
        raise ValueError(f'Split sizes {sizes} / test frames {frames} differ from run2 {RUN2_SPLIT_SIZES} / {RUN2_TEST_FRAMES}')
    return dict(split_sizes=list(sizes), test_frames=frames)


def question_tokens(arrays, rows):
    offsets, tokens = arrays['q_offsets'], arrays['q_tokens']
    return [tokens[offsets[r]:offsets[r + 1]] for r in rows]


def question_keys(arrays, rows):
    """One hashable key per row: the exact question token sequence."""
    return [t.tobytes() for t in question_tokens(arrays, rows)]


def diverse_rows(arrays, rows, count, *, seed=SEED, prefix=GROUP_PREFIX_TOKENS):
    """`count` of `rows` spread over the question groups, deterministic for a seed (a design call of this package).

    A row's group is (question type, first `prefix` question tokens): the diagnostic needs the questions to differ in kind, and this
    needs nothing about the dataset beyond the stored type id and tokens. Questions with the same token sequence count once while an
    unused one remains. Rounds over the groups (in a seeded random order) each take one more row from every group that still has one,
    until `count` rows are chosen. Returns the chosen row ids sorted ascending."""
    rows = np.asarray(rows)
    if count > len(rows):
        raise ValueError('Not enough rows to select from')
    rng = np.random.Generator(np.random.PCG64(seed))
    tokens = question_tokens(arrays, rows)
    groups = {}
    for position, (row, ids) in enumerate(zip(rows, tokens)):
        groups.setdefault((int(arrays['qtype'][row]), tuple(int(x) for x in ids[:prefix])), []).append(position)
    queues = []
    for key in sorted(groups):
        members = rng.permutation(groups[key])
        seen, fresh, repeated = set(), [], []
        for position in members:
            question = tokens[position].tobytes()
            (repeated if question in seen else fresh).append(int(position))
            seen.add(question)
        queues.append(fresh + repeated)
    order = rng.permutation(len(queues))
    chosen = []
    depth = 0
    while len(chosen) < count:
        progressed = False
        for index in order:
            if depth < len(queues[index]):
                chosen.append(queues[index][depth])
                progressed = True
                if len(chosen) == count:
                    break
        if not progressed:
            raise ValueError('Not enough rows to select from')
        depth += 1
    return np.sort(rows[np.asarray(chosen)])
