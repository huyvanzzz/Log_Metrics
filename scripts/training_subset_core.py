"""Embedded verbatim into the standalone Kaggle training-subset notebook."""
from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict
from bisect import bisect_left
import csv
import hashlib
import json
import math
import random
import re
import shutil


MAP_TASKS = ("SCN", "QLT", "LAN", "INT")
DRIVE_RULES = [
    ("important_objects", "perception", r"^describe the 3 most important objects"),
    ("avoid_collision", "planning", r"^what is the best way to avoid a collision"),
    ("safe_behavior", "planning", r"^what behavior is least likely to cause a traffic incident"),
    ("safest_action", "planning", r"^what is the safest action for the ego vehicle"),
    ("ego_behavior", "prediction", r"^what is the ego vehicle's likely behavior"),
    ("object_action", "planning", r"^what actions could the ego vehicle take based on object"),
    ("moving_direction", "perception", r"^is the object .* moving in the same direction"),
    ("future_state", "prediction", r"^what is the future state of object"),
    ("decision_relevance", "perception", r"^for which object is the object .* most relevant"),
    ("traffic_signal", "perception", r"^what is the traffic signal"),
]


def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def load_records(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data or not all(isinstance(x, dict) for x in data):
        raise ValueError(f"Expected a nonempty JSON array of records: {path}")
    return data


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalized_question(text):
    # Do not erase object IDs/coordinates: two object-specific questions differ.
    return re.sub(r"\s+", " ", str(text)).strip().casefold()


def proportional_quota(counts, total, seed=42):
    """Hamilton rounding: exact total, each task within <1 QA of its ideal."""
    counts = {str(k): int(v) for k, v in counts.items() if v > 0}
    population = sum(counts.values())
    if not isinstance(total, int) or not 0 <= total <= population:
        raise ValueError(f"Target {total} must be an integer in [0, {population}]")
    if not population:
        return {}
    keys = sorted(counts)
    random.Random(seed).shuffle(keys)
    # Integer arithmetic avoids float rounding and quota overflow at full size.
    quota = {k: total * counts[k] // population for k in keys}
    order = sorted(keys, key=lambda k: -(total * counts[k] % population))
    for k in order[:total - sum(quota.values())]:
        quota[k] += 1
    assert sum(quota.values()) == total
    return quota


def coverage_quota(capacities, total, seed=42):
    """Capped equal allocation; cover min(total, scenes) scenes first."""
    capacities = {k: int(v) for k, v in capacities.items() if v > 0}
    if not 0 <= total <= sum(capacities.values()):
        raise ValueError("Quota exceeds available scene capacity")
    keys = sorted(capacities)
    random.Random(seed).shuffle(keys)
    result = dict.fromkeys(keys, 0)
    active = keys[:]
    remaining = total
    while remaining:
        share = max(1, remaining // len(active))
        for key in active:
            take = min(share, capacities[key] - result[key], remaining)
            result[key] += take
            remaining -= take
            if remaining == 0:
                break
        active = [k for k in active if result[k] < capacities[k]]
    return result


def temporal_pick(frames, count, times):
    """Nearest unique frames to equally spaced time targets, including endpoints.

    `times` must be actual time/order metadata, or explicitly disclosed proxies.
    This is a spacing heuristic, not a guarantee of a hard minimum time gap.
    """
    ordered = sorted(frames, key=lambda f: (times[f], f))
    if not 0 <= count <= len(ordered):
        raise ValueError("Invalid frame quota")
    if count == len(ordered):
        return ordered
    if not count:
        return []
    lo, hi = times[ordered[0]], times[ordered[-1]]
    targets = [(lo + hi) / 2] if count == 1 else [
        lo + (hi - lo) * i / (count - 1) for i in range(count)
    ]
    available = ordered[:]
    available_times = [times[f] for f in available]
    selected = []
    for target in targets:
        pos = bisect_left(available_times, target)
        options = [i for i in (pos - 1, pos) if 0 <= i < len(available)]
        best = min(options, key=lambda i: (abs(available_times[i] - target), available[i]))
        selected.append(available.pop(best))
        available_times.pop(best)
    return sorted(selected, key=lambda f: (times[f], f))


def read_map_metadata(path):
    if not path:
        return {}
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"frame_id", "scene_id", "time_value"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError("MAP metadata CSV needs frame_id,scene_id,time_value")
        result = {}
        for row in reader:
            frame, scene = row["frame_id"].strip(), row["scene_id"].strip()
            time = float(row["time_value"])
            if not frame or not scene or not math.isfinite(time) or frame in result:
                raise ValueError(f"Invalid/duplicate MAP metadata: {row}")
            result[frame] = (scene, time)
    return result


def map_index(records, metadata=None, require_metadata=False):
    metadata = metadata or {}
    if require_metadata and not metadata:
        raise ValueError("True scene/time sampling requires MAP_METADATA_CSV.")
    index, invalid = [], []
    seen = set()
    for i, record in enumerate(records):
        frame = str(record["frame_id"])
        if frame in seen:
            raise ValueError(f"Duplicate MAP frame_id: {frame}")
        seen.add(frame)
        conversations = record["conversations"]
        counts = Counter(c["question_type"] for c in conversations)
        if any(counts[t] != 1 for t in MAP_TASKS):
            invalid.append(frame)
            continue
        if not isinstance(record["images"], list) or not record["images"]:
            raise ValueError(f"No MAP images: {frame}")
        if metadata:
            if frame not in metadata:
                raise ValueError(f"Missing MAP metadata for {frame}; no mixed proxy/true metadata")
            scene, time = metadata[frame]
            mode = "provided_scene_time"
        else:
            scn = next(c for c in conversations if c["question_type"] == "SCN")
            answer = scn["answer"]
            if isinstance(answer, int) and not isinstance(answer, bool):
                scene = str(scn["options"][answer])
            else:
                raise ValueError("Proxy SCN grouping expects an integer answer index")
            match = re.fullmatch(r"FR(\d+)", frame)
            if not match:
                raise ValueError(f"No numeric FR proxy for {frame}; provide metadata")
            time, mode = float(match[1]), "SCN_category_and_FR_number_PROXY"
        index.append({"source_index": i, "frame": frame, "scene": scene,
                      "time": time, "metadata_mode": mode})
    return index, invalid


def select_map(records, target_frames, seed=42, metadata=None, require_metadata=False,
               eligible_frames=None):
    index, invalid = map_index(records, metadata, require_metadata)
    complete_count = len(index)
    excluded = []
    if eligible_frames is not None:
        excluded = [x["frame"] for x in index if x["frame"] not in eligible_frames]
        index = [x for x in index if x["frame"] in eligible_frames]
    if not isinstance(target_frames, int) or not 1 <= target_frames <= len(index):
        raise ValueError(f"MAP target {target_frames} requires enough complete, media-eligible frames; "
                         f"available={len(index)}. Attach missing images or explicitly change TRAIN_FRACTION. "
                         "The original-train 10% quota is not automatically reduced.")
    groups = defaultdict(list)
    lookup = {x["frame"]: x for x in index}
    times = {x["frame"]: x["time"] for x in index}
    for x in index:
        groups[x["scene"]].append(x["frame"])
    quotas = coverage_quota({s: len(v) for s, v in groups.items()}, target_frames, seed)
    chosen = {f for s, q in quotas.items() for f in temporal_pick(groups[s], q, times)}
    selected_meta = sorted((lookup[f] for f in chosen), key=lambda x: x["source_index"])
    # Preserve original frame fields and QA fields/types/order. Only remove other tasks.
    subset = []
    for x in selected_meta:
        source = records[x["source_index"]]
        copy = dict(source)
        copy["conversations"] = [c for c in source["conversations"] if c["question_type"] in MAP_TASKS]
        subset.append(copy)
    assert len(subset) == target_frames
    assert all(Counter(c["question_type"] for c in r["conversations"]) == Counter(MAP_TASKS)
               for r in subset)
    return subset, selected_meta, index, {"scene_quota": quotas, "incomplete_frames": invalid,
        "source_complete_frames": complete_count, "eligible_complete_frames": len(index),
        "excluded_media_frame_ids": excluded}


def drive_task(record, overrides=None):
    question = normalized_question(record["question"])
    for template, inferred_task, pattern in DRIVE_RULES:
        if re.search(pattern, question):
            return template, (overrides or {}).get(template, inferred_task)
    raise ValueError(f"Unmapped Drive question (update DRIVE_RULES): {record['question']}")


def drive_index(records, stratify="template", overrides=None):
    if stratify not in {"template", "task"}:
        raise ValueError("DRIVE_STRATIFY must be template or task")
    index, frame_info = [], {}
    for i, record in enumerate(records):
        # Verified format: scene token_sample token_QA sequence. Sequence is NOT task.
        match = re.fullmatch(r"([0-9a-f]{32})_([0-9a-f]{32})_(\d+)", record["idx"])
        if not match:
            raise ValueError(f"Unsupported Drive idx: {record['idx']}")
        scene, sample, _ = match.groups()
        frame = scene + "_" + sample
        images = record["image"]
        if not isinstance(images, list) or not images:
            raise ValueError(f"Expected multiview image list: {record['idx']}")
        # LiDAR gives one canonical time per multi-camera frame; timestamps are microseconds.
        stamp = re.search(r"__(\d+)\.pcd\.bin$", record.get("lidar", ""))
        if not stamp:
            raise ValueError(f"Missing canonical LiDAR timestamp: {record['idx']}")
        time = int(stamp[1]) / 1_000_000
        info = (scene, time, tuple(images))
        if frame in frame_info and frame_info[frame] != info:
            raise ValueError(f"Inconsistent scene/time/images for frame {frame}")
        frame_info[frame] = info
        template, task = drive_task(record, overrides)
        if not isinstance(record["answer"], str):
            raise ValueError("Expected original TRAIN answer field; do not load TEST")
        duplicate_key = json.dumps([frame, images, normalized_question(record["question"]),
                                    record["answer"]], ensure_ascii=False)
        index.append({"source_index": i, "frame": frame, "scene": scene, "time": time,
                      "task": task, "template": template,
                      "stratum": template if stratify == "template" else task,
                      "question_key": normalized_question(record["question"]),
                      "duplicate_key": duplicate_key})
    return index


def select_drive(records, target_qa, seed=42, stratify="template", overrides=None):
    index = drive_index(records, stratify, overrides)
    if not isinstance(target_qa, int) or not 1 <= target_qa <= len(index):
        raise ValueError(f"Drive target must be in [1, {len(index)}] QA")
    original_counts = Counter(x["stratum"] for x in index)
    quotas = proportional_quota(original_counts, target_qa, seed)
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    seen, duplicates = set(), []
    for x in index:
        if x["duplicate_key"] in seen:
            duplicates.append(x["source_index"])
            continue
        seen.add(x["duplicate_key"])
        groups[x["stratum"]][x["scene"]][x["frame"]].append(x)
    # Keep quotas based on RAW source distribution; fail if exact dedup makes them infeasible.
    for task, quota in quotas.items():
        capacity = sum(len(v) for fs in groups[task].values() for v in fs.values())
        if quota > capacity:
            raise ValueError(f"{task}: quota {quota} exceeds unique QA capacity {capacity}; reduce target")
    rng, selected, question_use = random.Random(seed), [], Counter()
    globally_used_frames = set()
    scene_quotas = {}
    times = {x["frame"]: x["time"] for x in index}
    for task in sorted(quotas):
        scenes = groups[task]
        sq = coverage_quota({s: sum(map(len, fs.values())) for s, fs in scenes.items()}, quotas[task], seed)
        scene_quotas[task] = sq
        for scene in sorted(sq):
            quota = sq[scene]
            frames = scenes[scene]
            # Use as many distinct frames as quota permits before taking a second QA/frame.
            frame_count = min(quota, len(frames))
            # Across strata, favor unseen frames. Spread each pool in time before
            # reusing frames already selected for a different task/template.
            unused = [f for f in frames if f not in globally_used_frames]
            reused = [f for f in frames if f in globally_used_frames]
            chosen_frames = temporal_pick(unused, min(frame_count, len(unused)), times)
            chosen_frames += temporal_pick(reused, frame_count - len(chosen_frames), times)
            globally_used_frames.update(chosen_frames)
            pools = {f: frames[f][:] for f in chosen_frames}
            while quota:
                frame_round = [f for f in chosen_frames if pools[f]]
                rng.shuffle(frame_round)
                for frame in frame_round:
                    pool = pools[frame]
                    # Random among least-repeated exact question strings. Never globally
                    # delete common templates, which would destroy the task distribution.
                    least = min(question_use[x["question_key"]] for x in pool)
                    candidates = [x for x in pool if question_use[x["question_key"]] == least]
                    x = rng.choice(candidates)
                    pool.remove(x)
                    selected.append(x)
                    question_use[x["question_key"]] += 1
                    quota -= 1
                    if quota == 0:
                        break
    selected.sort(key=lambda x: x["source_index"])
    subset = [records[x["source_index"]] for x in selected]
    assert len(subset) == target_qa
    assert Counter(x["stratum"] for x in selected) == Counter({k: v for k, v in quotas.items() if v})
    assert len({x["source_index"] for x in selected}) == target_qa
    return subset, selected, index, {"stratum_quota": quotas, "scene_quota": scene_quotas,
                                   "exact_duplicate_source_indices": duplicates}


def sampling_report(original, selected):
    def summary(rows):
        by_scene, frame_times = defaultdict(dict), {}
        for x in rows:
            by_scene[x["scene"]][x["frame"]] = x["time"]
            frame_times[x["frame"]] = x["time"]
        gaps = []
        for fs in by_scene.values():
            values = sorted(fs.values())
            gaps.extend(b - a for a, b in zip(values, values[1:]))
        gaps.sort()
        return {"rows": len(rows), "scenes": len(by_scene), "frames": len(frame_times),
                "rows_per_frame": len(rows) / max(1, len(frame_times)),
                "gap_min": gaps[0] if gaps else None,
                "gap_median": gaps[len(gaps) // 2] if gaps else None}
    report = {"original": summary(original), "selected": summary(selected)}
    for column in ("stratum", "task", "template"):
        if not original or column not in original[0]:
            continue
        before, after = Counter(x[column] for x in original), Counter(x[column] for x in selected)
        report[column + "_distribution"] = [
            {"label": k, "original": before[k], "selected": after[k],
             "original_fraction": before[k] / len(original),
             "selected_fraction": after[k] / max(1, len(selected)),
             "difference_pp": 100 * (after[k] / max(1, len(selected)) - before[k] / len(original))}
            for k in sorted(before)
        ]
    if original and "question_key" in original[0]:
        for name, rows in (("original", original), ("selected", selected)):
            counts = Counter(x["question_key"] for x in rows)
            report[name]["unique_exact_questions"] = len(counts)
            report[name]["question_repeat_fraction"] = 1 - len(counts) / max(1, len(rows))
            report[name]["same_frame_question_repeats"] = len(rows) - len({
                (x["frame"], x["question_key"]) for x in rows})
        by_stratum = {}
        for label in sorted({x["stratum"] for x in original}):
            a = [x for x in original if x["stratum"] == label]
            b = [x for x in selected if x["stratum"] == label]
            by_stratum[label] = {"available_scenes": len({x["scene"] for x in a}),
                                  "selected_scenes": len({x["scene"] for x in b}),
                                  "max_possible_scenes": min(len(b), len({x["scene"] for x in a})),
                                  "available_frames": len({x["frame"] for x in a}),
                                  "selected_frames": len({x["frame"] for x in b}),
                                  "original_gap_median": summary(a)["gap_median"],
                                  "selected_gap_median": summary(b)["gap_median"]}
        report["coverage_by_stratum"] = by_stratum
    return report


def write_manifest(path, metadata):
    # Keep derived fields out of the original training JSON.
    fields = ["source_index", "frame", "scene", "time", "metadata_mode", "task", "template", "stratum"]
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(metadata)


def safe_relative(raw):
    relative = PurePosixPath(str(raw).replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts or not relative.parts or ":" in str(relative):
        raise ValueError(f"Expected safe relative media path: {raw}")
    return Path(*relative.parts)


def map_media_eligibility(records, roots):
    """Scan before sampling; reject entire frames with any unavailable image.

    Match original relative paths only. Never substitute val/test images or guess
    by basename, and never rewrite annotations to hide missing files.
    """
    roots = [Path(r) for r in roots if r]
    eligible, excluded, references = set(), [], set()
    found_references = set()
    for record in records:
        missing = []
        images = record["images"]
        if not images:
            raise ValueError(f"No MAP image references: {record['frame_id']}")
        for raw in images:
            relative = safe_relative(raw)
            references.add(raw)
            if any((root / relative).is_file() for root in roots):
                found_references.add(raw)
            else:
                missing.append(raw)
        if missing:
            excluded.append({"frame_id": str(record["frame_id"]), "missing_images": missing})
        else:
            eligible.add(str(record["frame_id"]))
    audit = {"roots": [str(r) for r in roots], "source_frames": len(records),
             "frames_with_all_images": len(eligible), "frames_with_missing_images": len(excluded),
             "unique_image_references": len(references),
             "found_images": len(found_references),
             "missing_images": len(references - found_references),
             "excluded_frames": excluded}
    if not eligible:
        raise FileNotFoundError(f"No MAP frame has all images under roots {roots}. "
                                "Check MAP_MEDIA_ROOTS or attach the image dataset.")
    return eligible, audit


def media_plan(records, kind, roots, destination, copy_media=False, include_lidar=False):
    """Resolve exact relative paths. No basename guessing or rewriting source JSON."""
    field = "images" if kind == "maplm" else "image"
    refs = {raw for r in records for raw in r[field]}
    if include_lidar and kind == "drive":
        refs.update(r["lidar"] for r in records)
    roots = [Path(r) for r in roots if r]
    destination = Path(destination)
    plan, missing = [], []
    for raw in sorted(refs):
        relative = safe_relative(raw)
        matches = [root / relative for root in roots if (root / relative).is_file()]
        source = matches[0] if matches else None
        plan.append((raw, source, destination / relative))
        if source is None:
            missing.append(raw)
    if copy_media and missing:
        raise FileNotFoundError(f"Missing {len(missing)}/{len(refs)} media. Attach correct root. Examples: {missing[:5]}")
    bytes_needed = sum(source.stat().st_size for _, source, _ in plan if source) if copy_media else 0
    if copy_media and shutil.disk_usage(destination.parent).free < bytes_needed + 100_000_000:
        raise OSError(f"Not enough working space for {bytes_needed / 1e9:.2f} GB media")
    # Never rely on symlinks back to /kaggle/input for an uploadable subset.
    for _, source, target in plan:
        if copy_media:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    return {"mode": "copied" if copy_media else "annotations_only",
            "referenced_files": len(refs), "missing_files": missing,
            "copied_bytes": bytes_needed, "lidar_included": include_lidar}


def verify_roundtrip(path, expected):
    actual = load_records(path)
    assert actual == expected, "JSON values changed during export"
    return {"records": len(actual), "sha256": digest(path), "roundtrip_equal": True}
