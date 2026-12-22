"""Select a shared DriveLM latency workload. Run with python -m drivelm_analysis.latency_sampling."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .router_oracle import choose_oracle

TYPES = ("perception", "prediction", "planning", "behavior")
TARGETS = (64, 76, 163, 256)
LEVELS = np.array([8, 16, 32, 64, 128, 256, 512])
LIMITS = dict(frame_tvd=.05, question_mean=.02, answer_mean=.02,
              question_ks=.05, answer_ks=.05, answer_p95=.05,
              **{f"k_error_{b}": .01 for b in TARGETS}, avg_k_error=.005,
              **{f"k_tvd_{b}": .03 for b in TARGETS})


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frame(cameras):
    return tuple(sorted((cam, Path(p).name) for cam, p in cameras.items()))


def metadata(rows, scenes):
    lookup = {frame(f["image_paths"]): scene for scene, info in scenes.items()
              for f in info["key_frames"].values()}
    keys = [frame(c) for _, c in rows]
    ids = {key: i for i, key in enumerate(dict.fromkeys(keys))}
    frames = np.array([ids[k] for k in keys])
    scene_ids = np.array([lookup[k] for k in keys])
    types = np.array([TYPES.index(q["question_type"]) for q, _ in rows])
    if (len(rows), len(ids), len(set(scene_ids))) != (16817, 189, 35):
        raise ValueError("Expected official test with 16817 QA, 189 frames and 35 scenes")
    return frames, scene_ids, types


def load_delta(path, rows):
    if path.suffix.lower() == ".jsonl":
        by_id = {}
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            score = json.loads(line)
            if score["id"] in by_id:
                raise ValueError("Duplicate NLL ID")
            by_id[score["id"]] = score
        ids = [f"test-{i}" for i in range(len(rows))]
        if set(by_id) != set(ids):
            raise ValueError("Expected exactly the official test-i IDs")
        scores = [by_id[i] for i in ids]
    else:
        scores = []
        for i, ((q, cams), (score, paths)) in enumerate(zip(rows, read(path), strict=True)):
            if cams != paths or any(q[k] != score[k] for k in ("Q", "A", "question_type")):
                raise ValueError(f"NLL QA/camera mismatch at test-{i}")
            scores.append(score)
    values = np.array([[s[f"nll_{k}"] for k in LEVELS] + [s["nll_ref"]] for s in scores],
                      dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite NLL")
    return values[:, :-1] - values[:, -1:]


def lengths(rows, tokenizer):
    def count(key):
        texts = list(dict.fromkeys(q[key] for q, _ in rows))
        encoded = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
        sizes = dict(zip(texts, map(len, encoded), strict=True))
        return [sizes[q[key]] for q, _ in rows]
    return np.column_stack([count("Q"), count("A")])


def counts(x, size):
    return np.bincount(x, minlength=size)


def p95(x):
    return int(np.quantile(x, .95, method="inverted_cdf"))


class Population:
    def __init__(self, frames, scenes, types, tokens, k, n):
        self.frames, self.scenes, self.types = frames, scenes, types
        self.tokens, self.k, self.n = tokens, k, n
        self.size = len(types)
        self.nframes = int(frames.max()) + 1
        if not self.nframes <= n <= self.size:
            raise ValueError("Sample size must cover every frame without replacement")
        self.nscenes = len(set(scenes))
        self.cells = frames * len(TYPES) + types
        self.groups = np.argsort(self.cells, kind="stable")
        sizes = counts(self.cells, self.nframes * len(TYPES)).reshape(-1, len(TYPES))
        self.starts = sizes.ravel().cumsum() - sizes.ravel()
        totals = sizes.sum(axis=0)
        expected = n * totals / self.size
        self.quota = np.floor(expected).astype(int)
        order = np.argsort(self.quota - expected, kind="stable")
        self.quota[order[:n - self.quota.sum()]] += 1
        self.expected = sizes * self.quota / totals
        self.ref = self.stats(np.arange(self.size))
        self.denoms = np.array(list(LIMITS.values()))

    def sample(self, rng):
        # Systematic rounding with random frame order and offset per question type.
        order = rng.permutation(self.nframes)
        cumulative = self.expected[order].cumsum(axis=0)
        cumulative[-1] = self.quota
        rounded = np.floor(cumulative + rng.random(len(TYPES))).astype(int)
        quotas = np.empty_like(rounded)
        quotas[order] = np.diff(rounded, axis=0, prepend=0)
        # Stable grouping after shuffling gives a random permutation within every cell.
        perm = rng.permutation(self.size)
        perm = perm[np.argsort(self.cells[perm], kind="stable")]
        cell = self.cells[self.groups]
        return perm[np.arange(self.size) - self.starts[cell] < quotas.ravel()[cell]]

    def stats(self, ids):
        tokens, k = self.tokens[ids], self.k[ids]
        return dict(frame=counts(self.frames[ids], self.nframes) / len(ids),
                    means=tokens.mean(axis=0), p95=p95(tokens[:, 1]),
                    cdf=[counts(col, int(full.max()) + 1).cumsum() / len(ids)
                         for col, full in zip(tokens.T, self.tokens.T)],
                    mean_k=k.mean(axis=0),
                    hist=np.array([counts(np.searchsorted(LEVELS, col), len(LEVELS))
                                   for col in k.T]) / len(ids))

    def structure(self, ids):
        by_type = counts(self.types[ids], len(TYPES))
        return dict(size=len(ids), frames=len(np.unique(self.frames[ids])),
                    scenes=len(np.unique(self.scenes[ids])),
                    **dict(zip(TYPES, by_type.tolist())), duplicates=len(ids)-len(set(ids)))

    def required(self):
        return dict(size=self.n, frames=self.nframes, scenes=self.nscenes,
                    **dict(zip(TYPES, self.quota.tolist())), duplicates=0)

    def errors(self, ids):
        s, r = self.stats(ids), self.ref
        means = abs(s["means"] - r["means"]) / np.maximum(r["means"], 1e-12)
        ks = [abs(a-b).max() for a, b in zip(s["cdf"], r["cdf"])]
        kerr = abs(s["mean_k"] / r["mean_k"] - 1)
        tvd = abs(s["hist"] - r["hist"]).sum(axis=1) / 2
        return np.array([abs(s["frame"] - r["frame"]).sum()/2, *means, *ks,
                         abs(s["p95"]-r["p95"])/max(1, r["p95"]),
                         *kerr, kerr.mean(), *tvd])

    def rank(self, ids):
        errors = self.errors(ids)
        z = errors / self.denoms
        return (float(np.square(np.maximum(z-1, 0)).sum()), float(np.mean(z*z))), errors


def improve(pop, ids, rng, iterations):
    ids = ids.copy()
    rank, _ = pop.rank(ids)
    chosen = np.zeros(pop.size, dtype=bool)
    chosen[ids] = True
    groups = [g for g in np.split(pop.groups, pop.starts[1:])]
    by_type = [np.flatnonzero(pop.types == t) for t in range(len(TYPES))]
    frame_counts = counts(pop.frames[ids], pop.nframes)
    for step in range(iterations):
        if not rank[0]:
            break
        # Single or paired moves. Cross-frame replacements retain type totals.
        positions = rng.choice(pop.n, size=2 if step % 5 == 4 else 1, replace=False)
        old = ids[positions]
        new = []
        for i in old:
            group = groups[pop.cells[i]] if step % 3 else by_type[pop.types[i]]
            new.append(group[rng.integers(len(group))])
        if chosen[new].any() or len(set(new)) != len(new):
            continue
        after = frame_counts + counts(pop.frames[new], pop.nframes) - counts(pop.frames[old], pop.nframes)
        if after.min() == 0:
            continue
        ids[positions] = new
        trial, _ = pop.rank(ids)
        if trial < rank:
            rank, frame_counts = trial, after
            chosen[old], chosen[new] = False, True
        else:
            ids[positions] = old
    return rank, ids


def search(pop, args, out):
    top = []
    with (out / "candidate_scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "violation", "quality", *LIMITS])
        for seed in range(args.seed, args.seed + args.candidates):
            ids = pop.sample(np.random.default_rng(seed))
            if pop.structure(ids) != pop.required():
                continue
            rank, errors = pop.rank(ids)
            writer.writerow([seed, *rank, *errors])
            top.append((rank, seed, ids))
            top.sort(key=lambda item: item[0])
            del top[args.top:]
    best = None
    for rank, seed, ids in top:
        rank, ids = improve(pop, ids, np.random.default_rng(seed), args.swaps)
        if best is None or rank < best[0]:
            best = rank, seed, ids
        if rank[0] == 0:
            return np.sort(ids), dict(method="sampling_and_swap", seed=seed)
    if best:
        save(out / "closest_errors.json", dict(zip(LIMITS, pop.errors(best[2]).tolist())))
    return solve(pop, args.time_limit), dict(method="milp")


def solve(pop, seconds):
    """Feasibility MILP. Each row variable is binary, auxiliary deviations continuous."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    n, m = pop.n, pop.size
    row, col, data, lower, upper = [], [], [], [], []
    variables = m

    def add(indices, lo, hi, weights=1., extra=()):
        indices = np.asarray(indices)
        row.extend([len(lower)] * (len(indices) + len(extra)))
        col.extend(indices)
        data.extend(np.broadcast_to(weights, len(indices)))
        for j, weight in extra:
            col.append(j)
            data.append(weight)
        lower.append(lo)
        upper.append(hi)

    def deviation(indices, target, weights=1.):
        nonlocal variables
        v = variables
        variables += 1
        add(indices, -np.inf, target, weights, [(v, -1)])
        add(indices, target, np.inf, weights, [(v, 1)])
        return v

    def distribution(labels, levels, limit):
        deviations = []
        for level in levels:
            ids = np.flatnonzero(labels == level)
            deviations.append(deviation(ids, len(ids)*n/m))
        add(deviations, 0, 2*n*limit)

    all_ids = np.arange(m)
    for t, quota in enumerate(pop.quota):
        add(np.flatnonzero(pop.types == t), quota, quota)
    for f in range(pop.nframes):
        add(np.flatnonzero(pop.frames == f), 1, n)
    distribution(pop.frames, range(pop.nframes), LIMITS["frame_tvd"])
    for name, values in zip(("question", "answer"), pop.tokens.T):
        target = n * values.mean()
        tol = LIMITS[name+"_mean"] * target
        add(all_ids, target-tol, target+tol, values)
        # Prefix counts keep the KS constraint matrix sparse even for long answers.
        previous = None
        cumulative = 0
        for length in np.unique(values):
            ids = np.flatnonzero(values == length)
            cumulative += len(ids)
            ref, tol = n*cumulative/m, n*LIMITS[name+"_ks"]
            current = variables
            variables += 1
            extra = [(current, -1)]
            if previous is not None:
                extra.append((previous, 1))
            add(ids, 0, 0, extra=extra)
            add([current], ref-tol, ref+tol)
            previous = current
    rank = int(np.ceil(.95*n))
    p = pop.ref["p95"]
    tol = LIMITS["answer_p95"] * max(p, 1)
    add(np.flatnonzero(pop.tokens[:, 1] < p-tol), 0, rank-1)
    add(np.flatnonzero(pop.tokens[:, 1] <= p+tol), rank, n)
    errors = []
    for b, values in zip(TARGETS, pop.k.T):
        v = deviation(all_ids, 1, values/(n*values.mean()))
        errors.append(v)
        add([v], 0, LIMITS[f"k_error_{b}"])
        distribution(values, LEVELS, LIMITS[f"k_tvd_{b}"])
    add(errors, 0, LIMITS["avg_k_error"]*len(errors))
    matrix = coo_matrix((data, (row, col)), shape=(len(lower), variables)).tocsc()
    binary = np.arange(variables) < m
    result = milp(np.zeros(variables), integrality=binary.astype(int),
                  bounds=Bounds(0, np.where(binary, 1., np.inf)),
                  constraints=LinearConstraint(matrix, lower, upper),
                  options={"time_limit": seconds})
    if result.x is None:
        raise RuntimeError(f"No validated sample. MILP status {result.status}: {result.message}")
    return np.flatnonzero(result.x[:m] > .5)


def validate(pop, ids, directory):
    if ids.ndim != 1 or len(ids) == 0 or ids.min() < 0 or ids.max() >= pop.size:
        raise ValueError("Invalid official row indices")
    actual, required = pop.structure(ids), pop.required()
    checks = {name: dict(actual=value, expected=required[name], passed=value == required[name])
              for name, value in actual.items()}
    for (name, limit), error in zip(LIMITS.items(), pop.errors(ids).tolist(), strict=True):
        checks[name] = dict(actual=error, limit=limit, passed=error <= limit + 1e-12)
    failed = [name for name, check in checks.items() if not check["passed"]]
    report = dict(checks=checks, failed=failed)
    for name, indices in (("original", np.arange(pop.size)), ("subset", ids)):
        stats = pop.stats(indices)
        report[name] = {k: np.asarray(v).tolist() for k, v in stats.items() if k != "cdf"}
        report[name]["structure"] = pop.structure(indices)
    save(directory / "validation.json", report)
    if failed:
        raise ValueError(f"Validation failed: {failed}")


def main(args):
    from transformers import AutoTokenizer

    out = args.output
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose a new or empty output directory")
    if min(args.candidates, args.top, args.time_limit) <= 0 or args.swaps < 0:
        raise ValueError("Invalid search parameters")
    rows = read(args.test)
    frames, scenes, types = metadata(rows, read(args.scenes))
    if args.nll:
        delta = load_delta(args.nll, rows)
    if args.internvl_tokenizer:
        # Only execute the pinned native tokenizer from the verified local bundle.
        folder = Path(args.tokenizer)
        code = folder / "tokenization_internlm2.py"
        if digest(code) != "e548dc777a1def2f5339cfe12de8da2d12500d664e3dafa5c585c407e4b806fa":
            raise ValueError("Unexpected InternVL2_5-2B tokenizer code")
        from importlib.util import module_from_spec, spec_from_file_location
        spec = spec_from_file_location("tokenization_internlm2", code)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        tokenizer = module.InternLM2Tokenizer.from_pretrained(folder, local_files_only=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision)
    tokens = lengths(rows, tokenizer)
    out.mkdir(parents=True, exist_ok=True)
    inputs = {name: digest(path) for name, path in
              (("test", args.test), ("scenes", args.scenes), ("nll", args.nll)) if path}
    if args.internvl_tokenizer:
        inputs["tokenizer"] = {name: digest(folder / name) for name in (
            "tokenizer.model", "tokenizer_config.json", "added_tokens.json",
            "special_tokens_map.json", "tokenization_internlm2.py")}
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(sha256=inputs, limits=LIMITS, levels=LEVELS.tolist(), budgets=list(TARGETS),
                  tokenizer_commit=tokenizer.init_kwargs.get("_commit_hash"),
                  percentile="inverted_cdf")
    save(out / "config.json", config)
    with (out / "features.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "frame", "scene", "type", "question_tokens", "answer_tokens"])
        for i, (q, _) in enumerate(rows):
            writer.writerow([f"test-{i}", frames[i], scenes[i], q["question_type"], *tokens[i]])
    if not args.nll:
        print("Features only. Supply --nll and a new output directory to select a sample.")
        return

    columns, calibration = [], {}
    for b in TARGETS:
        values, stats = choose_oracle(delta, b, LEVELS)
        columns.append(values)
        calibration[str(b)] = stats
        print(f"target={b} tau={stats['tau']:.12g} achieved={stats['mean_k']:.6f}")
        if abs(stats["mean_k"] / b - 1) > .01:
            print(f"Warning: closest full-test mean differs from {b} by over 1%. "
                  "Validation uses the achieved mean.")
    save(out / "thresholds.json", calibration)
    pop = Population(frames, scenes, types, tokens, np.column_stack(columns), args.size)
    ids, source = search(pop, args, out)
    save(out / "candidate_indices.json", ids.tolist())

    # Rebuild from the source files and serialized cutoffs, without using search statistics.
    original = read(args.test)
    f, s, t = metadata(original, read(args.scenes))
    delta = load_delta(args.nll, original)
    frozen = read(out / "thresholds.json")
    columns = []
    for b in TARGETS:
        passed = delta <= -np.log(frozen[str(b)]["tau"])
        columns.append(np.where(passed, LEVELS, LEVELS[-1]).min(axis=1))
    audit = Population(f, s, t, lengths(original, tokenizer), np.column_stack(columns), args.size)
    if not np.array_equal(pop.k, audit.k) or not np.array_equal(pop.tokens, audit.tokens):
        raise ValueError("Features changed during independent verification")
    ids = np.array(read(out / "candidate_indices.json"))
    validate(audit, ids, out)
    save(out / "selected_test.json", [original[i] for i in ids])
    save(out / "selected_manifest.json",
         dict(config=config, source=source, thresholds=frozen, sample_size=len(ids),
              sample_ids=[f"test-{i}" for i in ids], indices=ids.tolist(),
              selected_sha256=digest(out / "selected_test.json")))
    print(f"Validated {len(ids)} QA in {out}")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test", type=Path, default=Path("data/multi_frame/multi_frame_test.json"))
    p.add_argument("--scenes", type=Path, default=Path("data/QA_dataset_nus/v1_0_train_nus.json"))
    p.add_argument("--nll", type=Path, help="Official router_nll.json or router_nll.jsonl")
    p.add_argument("--tokenizer", required=True, help="Model ID or local tokenizer folder")
    p.add_argument("--internvl-tokenizer", action="store_true",
                   help="Use the local native InternVL2_5-2B tokenizer (revision 573169ee)")
    p.add_argument("--revision", help="Hugging Face tokenizer revision")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--size", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--candidates", type=int, default=1000)
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--swaps", type=int, default=10000)
    p.add_argument("--time-limit", type=int, default=120, help="MILP seconds")
    return p


if __name__ == "__main__":
    main(parser().parse_args())
