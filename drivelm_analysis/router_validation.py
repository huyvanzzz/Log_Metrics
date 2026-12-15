"""DriveLM validation: compare GT likelihood with free-generation quality."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from filelock import FileLock

from internvl_benchmark.cache import CAMERAS, frame_key, open_cache
from internvl_benchmark.config import IMAGE_ID, IMAGE_REVISION, EOS_TOKEN_ID, PAD_TOKEN_ID
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from router_kaggle import COLUMNS, LEVELS, TOKENS, encode, features_for, fuse, launch_workers, partition_frames

VAL_FILE = "multi_frame/multi_frame_val.json"
VAL_SHA256 = "1541369e943a96b7343d524d5c9da5831ab559f2f4ae3b85b6bc2c401fc8e3a4"
VAL_COUNT, VAL_FRAMES = 19785, 210
EMPTY_REFERENCE_IDS = ("val-10049",)
THRESHOLDS = (0.950, 0.980, 0.988, 0.995)
BUDGETS = (*LEVELS[1:], TOKENS)
PROBE_LEVELS = (64, 128, 256)
RATIO_BINS = (0.0, 0.9, 0.95, 0.98, 0.988, 0.995, 1.0, float("inf"))


def stratified_indices(rows, limit, seed):
    """Sample task proportionally and return sorted indices for a stable comparison."""
    if type(limit) is not int or not 0 <= limit <= len(rows):
        raise ValueError("Sample count must be in the validation row range")
    if limit in (0, len(rows)):
        return np.arange(len(rows))
    by_task = defaultdict(list)
    for i, row in enumerate(rows):
        by_task[row["task"]].append(i)
    tasks = sorted(by_task)
    shares = np.array([len(by_task[task]) * limit / len(rows) for task in tasks])
    count = np.floor(shares).astype(int)
    remainder = limit - count.sum()
    count[np.argsort(-(shares - count), kind="stable")[:remainder]] += 1
    rng = np.random.default_rng(seed)
    choices = [rng.choice(by_task[task], size=n, replace=False) for task, n in zip(tasks, count, strict=True)]
    return np.sort(np.concatenate(choices)).astype(int)


def read_validation(local="", *, limit=0, seed=42):
    from huggingface_hub import hf_hub_download

    path = Path(local or hf_hub_download(IMAGE_ID, VAL_FILE, repo_type="dataset", revision=IMAGE_REVISION))
    if digest(path) != VAL_SHA256:
        raise ValueError("Expected the pinned, unmodified DriveLM validation split")
    fields = [f"CAM_{name.upper().replace('-', '_')}" for name in CAMERAS]
    rows, frames, excluded = [], {}, []
    raw = read_json(path)
    for index, (qa, cameras) in enumerate(raw):
        if (set(cameras) != set(fields) or not isinstance(qa["A"], str)
                or not all(isinstance(qa[key], str) and qa[key].strip() for key in ("Q", "question_type"))):
            raise ValueError(f"Invalid validation row {index}")
        sample_id = f"val-{index}"
        if not qa["A"].strip():
            excluded.append(sample_id)
            continue
        paths = [cameras[name] for name in fields]
        key = frame_key(paths)
        frames.setdefault(key, paths)
        rows.append(dict(sample_id=sample_id, frame_key=key, question=qa["Q"], answer=qa["A"],
                         task=qa["question_type"]))
    if len(raw) != VAL_COUNT or len(frames) != VAL_FRAMES or tuple(excluded) != EMPTY_REFERENCE_IDS:
        raise ValueError("Unexpected pinned validation sample count, empty references or frame count")
    if limit:
        rows = [rows[i] for i in stratified_indices(rows, limit, seed)]
        used = {row["frame_key"] for row in rows}
        frames = {key: paths for key, paths in frames.items() if key in used}
    return rows, frames, identity(rows)


def make_choices(rows, nll_path, *, probe_count=2048, seed=42):
    """Select the first passing budget, with one reusable generation per (QA, k)."""
    nll = read_jsonl(nll_path)
    if [row["id"] for row in nll] != [row["sample_id"] for row in rows]:
        raise ValueError("NLL order does not match validation inputs")
    matrix = np.array([[row[col] for col in COLUMNS] for row in nll], dtype=np.float64)
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("Invalid NLL")
    delta = matrix[:, 1:] - matrix[:, :1]
    budgets = np.asarray(LEVELS[1:])
    policies = {}
    for tau in THRESHOLDS:
        passes = delta <= -np.log(tau)
        found = passes.any(axis=1)
        first = np.where(found, passes.argmax(axis=1), len(budgets) - 1)
        policies[f"{tau:.3f}"] = dict(k=budgets[first].tolist(), passed=found.tolist(),
                                     ratio=np.exp(-delta[np.arange(len(rows)), first]).tolist())
    probe = [] if probe_count == 0 else stratified_indices(rows, min(len(rows), probe_count), seed).tolist()
    levels_per_row = [{TOKENS, *(p["k"][i] for p in policies.values())} for i in range(len(rows))]
    for i in probe:
        levels_per_row[i].update(PROBE_LEVELS)
    return dict(policies=policies, probe=probe, levels=[sorted(ks) for ks in levels_per_row],
                delta=delta.tolist())


def ordered_pairs(indices, rows, cache_index, levels):
    return sorted(((i, k) for i in indices for k in levels[i]),
                  key=lambda pair: (pair[1], cache_index[rows[pair[0]]["frame_key"]], pair[0]))


def generate_batch(model, tokenizer, prompts, features, scores, k, max_new_tokens):
    import torch
    from internvl_sum24.data import topk_indices
    from transformers import GenerationConfig

    if k != TOKENS:
        prompts = [dict(prompt, selection=selection) for prompt, selection in
                   zip(prompts, topk_indices(scores, k), strict=True)]
    config = GenerationConfig(do_sample=False, num_beams=1, use_cache=True, max_new_tokens=max_new_tokens,
                              repetition_penalty=1.0, eos_token_id=EOS_TOKEN_ID, pad_token_id=PAD_TOKEN_ID)
    with torch.inference_mode():
        fused = fuse(model, prompts, features)
        width = fused["input_ids"].shape[1]
        generated = model.generate(**fused, generation_config=config)[:, width:].cpu().tolist()
    predictions = []
    for ids in generated:
        eos = EOS_TOKEN_ID in ids
        if eos:
            ids = ids[:ids.index(EOS_TOKEN_ID) + 1]
        predictions.append(dict(prediction=tokenizer.decode(ids, skip_special_tokens=True),
                                generated_length=len(ids), stop_reason="eos" if eos else "length"))
    return predictions


def read_batch(path, pairs, rows):
    payload = read_json(path)
    records = payload["records"]
    expected = [(i, k, rows[i]["sample_id"]) for i, k in pairs]
    actual = [(record["row"], record["k"], record["sample_id"]) for record in records]
    if (expected != actual or identity(records) != payload["digest"]
            or any(not isinstance(row["prediction"], str) or row["stop_reason"] not in ("eos", "length")
                   for row in records)):
        raise ValueError(f"Invalid generation journal: {path}")
    return records


def generation_worker(request, rank):
    from itertools import groupby
    from internvl_analysis.checkpoint import load_merged
    from transformers import AutoTokenizer

    job = read_json(request)
    spec = job["policy"]
    root = Path(job["root"])
    status = root / f"rank_{rank}.status.json"
    shard = root / f"rank_{rank}"
    rows = read_jsonl(job["rows"])
    levels = read_json(job["choices"])["levels"]
    if identity(rows) != spec["rows_id"] or identity(levels) != spec["levels_id"]:
        raise ValueError("Validation rows or selected budgets changed")
    if read_json(Path(job["merged"]) / "manifest.json")["identity"] != spec["model"]:
        raise ValueError("Unexpected checkpoint")
    reader = open_cache(job["receipt"])
    indices = spec["shards"][rank]
    pairs = ordered_pairs(indices, rows, reader.index, levels)
    shard.mkdir(parents=True, exist_ok=True)
    with FileLock(str(shard) + ".lock"):
        atomic_json(status, dict(done=0, phase="loading model"))
        model = load_merged(job["merged"], "cuda:0").eval()
        model.model.config.output_hidden_states = False
        tokenizer = AutoTokenizer.from_pretrained(job["base"], trust_remote_code=True, use_fast=False,
                                                   local_files_only=True)
        atomic_json(status, dict(done=0, phase="tokenizing"))
        prompts = dict(zip(indices, encode([rows[i] for i in indices], job["base"]), strict=True))
        target = np.load(Path(job["target"]) / "targets.npy", mmap_mode="r", allow_pickle=False)
        done = 0
        for k, group in groupby(pairs, key=lambda pair: pair[1]):
            values = list(group)
            size = spec["batch_sizes"][str(k)]
            for start in range(0, len(values), size):
                batch = values[start:start + size]
                path = shard / f"k{k:04d}_{start:06d}.json"
                if path.exists():
                    read_batch(path, batch, rows)
                else:
                    batch_ids = [i for i, _ in batch]
                    features = features_for(batch_ids, rows, reader)
                    outputs = generate_batch(model, tokenizer, [prompts[i] for i in batch_ids],
                                             features, target[batch_ids], k, spec["max_new_tokens"])
                    records = [dict(row=i, k=k, sample_id=rows[i]["sample_id"], **output)
                               for i, output in zip(batch_ids, outputs, strict=True)]
                    atomic_json(path, dict(records=records, digest=identity(records)))
                done += len(batch)
                atomic_json(status, dict(done=done, phase="generating"))
        atomic_json(shard / "complete.json", dict(count=done, policy_id=identity(spec)))


def run_generation(rows, choices, receipt, base, merged, target, root, policy, devices,
                   *, batch_sizes, max_new_tokens):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    sizes = {str(k): n for k, n in batch_sizes.items()}
    if (set(sizes) != {str(k) for k in BUDGETS}
            or any(type(n) is not int or n < 1 for n in sizes.values())
            or type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 512):
        raise ValueError("Set one positive batch size per budget and generation cap in [1, 512]")
    spec = dict(policy, rows_id=identity(rows), levels_id=identity(choices["levels"]),
                choices_id=identity(choices), batch_sizes=sizes, max_new_tokens=max_new_tokens,
                decode="native greedy, natural EOS, preserve original RoPE positions",
                shards=partition_frames(rows, len(devices)))
    artifact = root / "generations.jsonl"
    with FileLock(str(root) + ".lock"):
        plan = root / "plan.json"
        if plan.exists() and read_json(plan) != spec:
            raise ValueError("Generation identity changed. Use original settings or another OUTPUT.")
        atomic_json(plan, spec)
        total = sum(map(len, choices["levels"]))
        if (root / "manifest.json").exists():
            if read_json(root / "manifest.json") != dict(policy=spec, count=total, sha256=digest(artifact)):
                raise ValueError("Completed generation failed verification")
            return artifact
        atomic_jsonl(root / "rows.jsonl", rows)
        atomic_json(root / "choices.json", choices)
        request = root / "request.json"
        atomic_json(request, dict(policy=spec, root=str(root), rows=str(root / "rows.jsonl"),
                                  choices=str(root / "choices.json"), receipt=receipt, base=str(base),
                                  merged=str(merged), target=str(target)))
        workers = []
        for rank, indices in enumerate(spec["shards"]):
            size = sum(len(choices["levels"][i]) for i in indices)
            complete = root / f"rank_{rank}" / "complete.json"
            expected = dict(count=size, policy_id=identity(spec))
            done = size if complete.exists() and read_json(complete) == expected else 0
            workers.append((["-m", "router_validation", str(request), str(rank)],
                            root / f"rank_{rank}.status.json", root / f"rank_{rank}.log", size, done))
        launch_workers(workers, devices, "Validation generations (QA × budget)")
        records = []
        from itertools import groupby
        for rank, indices in enumerate(spec["shards"]):
            pairs = ordered_pairs(indices, rows, receipt["index"], choices["levels"])
            if read_json(root / f"rank_{rank}" / "complete.json") != dict(count=len(pairs), policy_id=identity(spec)):
                raise ValueError("Incomplete generation shard")
            for k, group in groupby(pairs, key=lambda pair: pair[1]):
                batch = list(group)
                size = sizes[str(k)]
                for start in range(0, len(batch), size):
                    records.extend(read_batch(root / f"rank_{rank}" / f"k{k:04d}_{start:06d}.json",
                                              batch[start:start + size], rows))
        records.sort(key=lambda row: (row["row"], row["k"]))
        expected = [(i, k) for i, ks in enumerate(choices["levels"]) for k in ks]
        if [(row["row"], row["k"]) for row in records] != expected:
            raise ValueError("Missing or duplicate (QA, budget) generation")
        atomic_jsonl(artifact, records)
        atomic_json(root / "manifest.json", dict(policy=spec, count=total, sha256=digest(artifact)))
    return artifact


def caption_metrics(rows, predictions, indices, scoring, *, full, spice=False):
    """Apply the pinned branch's caption metrics over the same reference IDs."""
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    gts = {i: [rows[i]["answer"]] for i in indices}
    res = {i: [predictions[i]["prediction"]] for i in indices}
    rouge, rouge_per_qa = Rouge().compute_score(gts, res)
    cider, cider_per_qa = Cider().compute_score(gts, res)
    corpus = {"ROUGE-L": float(rouge), "CIDEr": float(cider)}
    if full:
        from pycocoevalcap.bleu.bleu import Bleu
        from internvl_benchmark.scoring import _meteor
        bleu, _ = Bleu(4).compute_score(gts, res)
        corpus.update({f"BLEU-{i+1}": float(v) for i, v in enumerate(bleu)})
        corpus["METEOR"] = _meteor(gts, res, scoring)
        if spice:
            from pycocoevalcap.spice.spice import Spice
            corpus["SPICE"] = float(Spice().compute_score(gts, res)[0])
    if not all(np.isfinite(v) for v in corpus.values()):
        raise ValueError("Caption scorer returned a nonfinite metric")
    return corpus, {"ROUGE-L": np.asarray(rouge_per_qa), "CIDEr": np.asarray(cider_per_qa)}


def summarize_proxy(ratios, deltas, threshold=None):
    from scipy.stats import spearmanr

    ratios = np.asarray(ratios)
    result = {}
    for metric, change in deltas.items():
        rho = None
        if len(ratios) > 1 and np.ptp(ratios) > 0 and np.ptp(change) > 0:
            rho = float(spearmanr(ratios, change).statistic)
        bins = []
        for lo, hi in zip(RATIO_BINS, RATIO_BINS[1:]):
            mask = (ratios >= lo) & (ratios < hi)
            if mask.any():
                bins.append(dict(low=lo, high=hi if np.isfinite(hi) else None, n=int(mask.sum()),
                                 mean_change=float(change[mask].mean()),
                                 lower_than_full_rate=float(np.mean(change[mask] < -1e-12))))
        result[metric] = dict(spearman=rho, mean_change=float(change.mean()), bins=bins)
        if threshold is not None:
            passed = ratios >= threshold
            result[metric]["pass_count"] = int(passed.sum())
            result[metric]["pass_and_worse_count"] = int(np.sum(passed & (change < -1e-12)))
            result[metric]["worse_given_pass_rate"] = (float(np.mean(change[passed] < -1e-12))
                                                      if passed.any() else None)
            result[metric]["mean_change_given_pass"] = float(change[passed].mean()) if passed.any() else None
    return result


def evaluate_generation(rows, choices, file, output, *, include_spice=False):
    from internvl_benchmark.scoring import _identity
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    predictions = {}
    records = read_jsonl(file)
    expected = [(i, k) for i, ks in enumerate(choices["levels"]) for k in ks]
    if [(r["row"], r["k"]) for r in records] != expected or any(
        r["sample_id"] != rows[r["row"]]["sample_id"] for r in records
    ):
        raise ValueError("Prediction coverage does not match the approved validation plan")
    for item in records:
        predictions[item["row"], item["k"]] = item

    scoring = _identity()
    indices = list(range(len(rows)))
    full = {i: predictions[i, TOKENS] for i in indices}
    base, baseline = caption_metrics(rows, full, indices, scoring, full=True, spice=include_spice)
    tasks = np.array([r["task"] for r in rows])
    result = dict(split="validation", questions=len(rows), source_questions=VAL_COUNT,
                  excluded_empty_reference_ids=list(EMPTY_REFERENCE_IDS), source_sha256=VAL_SHA256,
                  unique_generations=len(records), generation_sha256=digest(file), scoring=scoring,
                  full=dict(metrics=base, mean_k=TOKENS, length_stop_count=sum(r["stop_reason"] == "length"
                                                                            for r in full.values())),
                  thresholds={}, fixed_probe={})
    for tau, policy in choices["policies"].items():
        selected = {i: predictions[i, k] for i, k in enumerate(policy["k"])}
        metrics, per_qa = caption_metrics(rows, selected, indices, scoring, full=True, spice=include_spice)
        changes = {key: values - baseline[key] for key, values in per_qa.items()}
        counts = dict(zip(map(str, BUDGETS[:-1]), np.bincount(
            np.searchsorted(np.array(BUDGETS[:-1]), policy["k"]), minlength=len(BUDGETS) - 1).tolist(), strict=True))
        result["thresholds"][tau] = dict(metrics=metrics, delta_vs_full={k: metrics[k] - base[k] for k in base},
            mean_k=float(np.mean(policy["k"])), counts=counts,
            fallback_count=len(rows) - sum(policy["passed"]),
            prediction_change_rate=float(np.mean([selected[i]["prediction"] != full[i]["prediction"] for i in indices])),
            length_stop_count=sum(r["stop_reason"] == "length" for r in selected.values()),
            ratio_summary=summarize_proxy(policy["ratio"], changes, float(tau)),
            per_task={str(task): {key: float(np.mean(change[tasks == task])) for key, change in changes.items()}
                      for task in sorted(set(tasks))})
        print(f"tau={tau}: mean k={result['thresholds'][tau]['mean_k']:.2f}; corpus metrics {metrics}", flush=True)
    probe = choices["probe"]
    if probe:
        _, full_probe = caption_metrics(rows, full, probe, scoring, full=False)
        delta = np.asarray(choices["delta"])
        for k in PROBE_LEVELS:
            selected = {i: predictions[i, k] for i in probe}
            metrics, per_qa = caption_metrics(rows, selected, probe, scoring, full=False)
            changes = {key: values - full_probe[key] for key, values in per_qa.items()}
            ratios = np.exp(-delta[probe, LEVELS[1:].index(k)])
            result["fixed_probe"][str(k)] = dict(questions=len(probe), metrics=metrics,
                ratio_summary=summarize_proxy(ratios, changes),
                thresholds={f"{tau:.3f}": {key: summary["worse_given_pass_rate"] for key, summary in
                    summarize_proxy(ratios, changes, tau).items()} for tau in THRESHOLDS})
    atomic_json(output / "validation_report.json", result)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("rank", type=int)
    args = parser.parse_args()
    generation_worker(args.request, args.rank)
