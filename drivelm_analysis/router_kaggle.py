"""Generate InternVL last-prompt targets and teacher-forced Router NLL."""

from collections import Counter, defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np
from filelock import FileLock
from tqdm.auto import tqdm

from internvl_benchmark.artifacts import IMAGE_ID, IMAGE_REVISION, MODEL_ID, MODEL_REVISION, model_identity
from internvl_benchmark.cache import CAMERAS, PREPROCESS, _signature, frame_key
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl

SUBSET_FILE = "multi_frame/data-input-data-generation-router.json"
ADAPTER = "huyvanzzz/internvl2_5-2b-drivelm-lora-ep1"
ADAPTER_REVISION = "adde5155af54600fceacecf17c2ae2f4543b6bd3"
TASKS = {"behavior": 367, "perception": 14668, "planning": 7948, "prediction": 11155}
FRAME_SHAPE = (6, 256, 2048)
TOKENS = 1536
LEVELS = (None, 8, 16, 32, 64, 128, 256, 512)
COLUMNS = ("nll_ref", *(f"nll_{k}" for k in LEVELS[1:]))
CACHE_SCHEMA = "internvl-router-projected-v1"
TARGET_LAYER = 17
TARGET_DIRECTORY = f"target_last_layer{TARGET_LAYER}"
TARGET_POLICY = dict(schema="internvl-router-last-single-layer-v1", query="last-valid-native-prompt",
                     layers=[TARGET_LAYER], reduction="mean-heads")


def read_subset(path, revision, *, include_source=False):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError
    if not path:
        try:
            path = hf_hub_download(IMAGE_ID, SUBSET_FILE, repo_type="dataset", revision=revision)
        except EntryNotFoundError as exc:
            raise FileNotFoundError(f"Upload {SUBSET_FILE} to {IMAGE_ID}, or set SUBSET_INPUT.") from exc
    rows, frames, occurrences = [], {}, Counter()
    fields = [f"CAM_{cam.upper().replace('-', '_')}" for cam in CAMERAS]
    source = read_json(path)
    for qa, cameras in source:
        question, answer, task = qa["Q"], qa["A"], qa["question_type"]
        if set(cameras) != set(fields) or not all(isinstance(v, str) and v.strip()
                                                 for v in (question, answer, task)):
            raise ValueError("Expected nonempty QA and six canonical cameras per sample")
        images = [cameras[name].replace("\\", "/") for name in fields]
        key = frame_key(images)
        frames.setdefault(key, images)
        row_key = identity([key, task, question, answer])
        occurrence = occurrences[row_key]
        occurrences[row_key] += 1
        rows.append(dict(sample_id=f"{row_key}:{occurrence}", frame_key=key,
                         question=question, answer=answer, task=task))
    if len(rows) != 34138 or len(frames) != 3673 or Counter(r["task"] for r in rows) != TASKS:
        raise ValueError("Expected the alpha=0.7 export: 34,138 QA, 3,673 keyframes and the original task quotas")
    indexed = rows, frames, identity(rows)
    return (*indexed, source) if include_source else indexed


def get_base(local=""):
    from huggingface_hub import snapshot_download
    path = Path(local or snapshot_download(MODEL_ID, revision=MODEL_REVISION,
                                           allow_patterns=["*.json", "*.py", "*.safetensors", "*.model", "*.txt", "*.tiktoken"]))
    return path, model_identity(path)


def cache_id(receipt):
    manifest = receipt["manifest"]
    return identity({k: manifest[k] for k in ("model_identity", "shape", "camera_order", "index_sha256", "payload_sha256")})


def check_cache(path, base_identity):
    path = Path(path).resolve()
    manifest = read_json(path / "manifest.json")
    if manifest.get("sources", {}).get("schema") != CACHE_SCHEMA:
        from internvl_analysis.cache import validate_analysis_cache
        return validate_analysis_cache(path, model_identity=base_identity)
    index = read_json(path / "index.json")
    array = np.load(path / "projected.npy", mmap_mode="r", allow_pickle=False)
    parity = manifest["native_parity"]
    if (not manifest.get("complete") or manifest["model_identity"] != base_identity
            or manifest["preprocessing"] != PREPROCESS or manifest["camera_order"] != list(CAMERAS)
            or manifest["sources"]["image_revision"] != IMAGE_REVISION
            or manifest["sources"]["image_id"] != IMAGE_ID
            or parity.get("native_extract_feature") != "bitwise_equal"
            or parity.get("preprocessing") != "official_torchvision_equal" or parity.get("frame_key") not in index
            or parity.get("source_sha256") != base_identity["config_code_tokenizer_hashes"]["modeling_internvl_chat.py"]
            or array.shape != (len(index), *FRAME_SHAPE) or list(array.shape) != manifest["shape"]
            or array.dtype != np.float16 or sorted(index.values()) != list(range(len(index)))
            or digest(path / "index.json") != manifest["index_sha256"]
            or digest(path / "projected.npy", progress=True) != manifest["payload_sha256"]):
        raise ValueError("Invalid cache layout, provenance or checksum")
    return dict(path=str(path), manifest=manifest, index=index,
                signatures={n: _signature(path / n) for n in ("index.json", "manifest.json", "projected.npy")})


def find_cache(explicit, frames, base_identity, *, required_id=None, local=None):
    roots = [Path(explicit)] if explicit else [
        *([Path(local)] if local else []),
        *sorted({p.parent for p in Path("/kaggle/input").rglob("projected.npy")}),
    ]
    for path in roots:
        if not (path / "manifest.json").is_file():
            continue
        try:
            missing = frames.keys() - read_json(path / "index.json").keys()
            if missing:
                raise ValueError(f"{len(missing):,} of {len(frames):,} subset frames are missing")
            receipt = check_cache(path, base_identity)
            if required_id is not None and cache_id(receipt) != required_id:
                raise ValueError("Cache ID differs from the one used to measure attention")
        except (OSError, ValueError, KeyError) as exc:
            print(f"Skipping {path}: {exc}")
        else:
            print(f"Selected cache {path} ({len(frames):,} subset frames covered)")
            return receipt
    if explicit:
        raise ValueError("The requested PROJECTED_CACHE_INPUT is incomplete or incompatible; clear it for auto discovery")
    return None


def build_cache(path, frames, base, base_identity, image_input, image_workdir, *, devices):
    from internvl_lora.cache import _committed, initialize_cache
    from internvl_lora.cache_worker import resolve_images
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if (path / "manifest.json").exists():
        return find_cache(path, frames, base_identity)
    with FileLock(str(path) + ".lock"):
        if (path / "manifest.json").exists():
            return find_cache(path, frames, base_identity)
        groups = list(frames.values())
        sources = dict(schema=CACHE_SCHEMA, image_id=IMAGE_ID, image_revision=IMAGE_REVISION)
        config_path = initialize_cache(path, groups, base_identity, geometry=FRAME_SHAPE,
                                       source_identity=sources, shards=len(devices))
        payload = path / "projected.npy"
        blocks = getattr(payload.stat(), "st_blocks", 0) if payload.exists() else 0
        required = max(0, len(frames) * int(np.prod(FRAME_SHAPE)) * 2 - blocks * 512)
        images = resolve_images(groups, image_input, image_workdir, 8,
                                feature_bytes=required, feature_directory=path)
        config = read_json(config_path)
        config["model_dir"] = str(base)
        atomic_json(config_path, config)
        atomic_json(path / "images.json", {key: str(value) for key, value in images.items()})
        counts = [len(range(rank, len(groups), len(devices))) for rank in range(len(devices))]
        committed = _committed(config)
        complete = [sum(i % len(devices) == rank for i in committed) for rank in range(len(devices))]
        workers = [(["-m", "internvl_lora.cache_worker", "--config", str(config_path), "--shard", str(rank)],
                     path / f"worker-{rank}.json", path / f"worker-{rank}.log", count, complete[rank])
                    for rank, count in enumerate(counts)]
        if len(committed) < len(groups):
            launch_workers(workers, devices, "Projected keyframes")
            committed = _committed(config)
        if set(committed) != set(range(len(groups))):
            raise ValueError("Cache projection did not cover every keyframe")
        profiles = [read_json(path / f"profile-{rank}.json") for rank in range(len(devices))]
        manifest = dict(complete=True, model_identity=base_identity, shape=config["shape"], sources=sources,
                        camera_order=list(CAMERAS), preprocessing=PREPROCESS, profiles=profiles,
                        native_parity=profiles[0]["native_parity"], frame_sha256=[committed[i] for i in range(len(groups))],
                        payload_sha256=digest(payload, progress=True), index_sha256=digest(path / "index.json"))
        (path / "README.md").write_text("InternVL frozen projected features for the DriveLM alpha=0.7 train subset.\n",
                                        encoding="utf-8")
        atomic_json(path / "manifest.json", manifest)
        return check_cache(path, base_identity)


def clear_gpu():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def prepare_llm(base, temporary):
    from internvl_analysis.checkpoint import prepare_model
    path = Path(temporary) / "merged"
    merged = prepare_model(base, ADAPTER, ADAPTER_REVISION, path)
    return path, merged["identity"]


def encode(rows, base, *, with_answers=False):
    from transformers import AutoTokenizer
    from internvl_benchmark.config import IMAGE_TOKEN_ID
    from internvl_benchmark.inputs import conversation_factory, render_prompt
    from internvl_lora.inputs import _fast, _training_text

    native = AutoTokenizer.from_pretrained(str(base), trust_remote_code=True, use_fast=False, local_files_only=True)
    fast = _fast(Path(base)) if with_answers else None
    factory = conversation_factory(base)
    prepared = []
    for row in tqdm(rows, desc="Tokenize native prompts"):
        prompt = render_prompt(row["question"], factory)
        prompt_ids = native(prompt, add_special_tokens=True, truncation=False)["input_ids"]
        positions = np.flatnonzero(np.asarray(prompt_ids) == IMAGE_TOKEN_ID).astype(np.int32)
        sample_id = row["sample_id"]
        if len(positions) != TOKENS or positions[-1] == len(prompt_ids) - 1:
            raise ValueError(f"Invalid visual token layout: {sample_id}")
        ids, n = prompt_ids, 0
        if with_answers:
            _, full = _training_text(row["question"], row["answer"], factory)
            encoded = fast(full, add_special_tokens=True, truncation=False, return_offsets_mapping=True)
            all_ids = native(full, add_special_tokens=True, truncation=False)["input_ids"]
            if encoded["input_ids"] != all_ids or all_ids[:len(prompt_ids)] != prompt_ids:
                raise ValueError(f"Tokenizers or native assistant prefix disagree: {sample_id}")
            first, last = len(prompt), len(prompt) + len(row["answer"])
            keep = []
            for j, (a, b) in enumerate(encoded["offset_mapping"]):
                if a < first < b or a < last < b:
                    raise ValueError(f"A token crosses the GT answer boundary: {sample_id}")
                if first <= a < b <= last:
                    keep.append(j)
            if not keep or keep != list(range(len(prompt_ids), keep[-1] + 1)):
                raise ValueError(f"Expected a nonempty contiguous GT token span: {sample_id}")
            ids, n = all_ids[:keep[-1] + 1], len(keep)
        if len(ids) > 4096:
            raise ValueError(f"Context exceeds 4096 tokens: {sample_id}")
        prepared.append(dict(input_ids=np.asarray(ids, dtype=np.int32), image_positions=positions, answer_len=n))
    return prepared


def mapping_for(rows):
    return [{k: row[k] for k in ("sample_id", "frame_key")} for row in rows]


def features_for(indices, rows, reader):
    by_key, features = {}, []
    for i in indices:
        key = rows[i]["frame_key"]
        if key not in by_key:
            by_key[key] = np.array(reader[reader.index[key]], copy=True)
        features.append(by_key[key])
    return features


def fuse(model, batch, features):
    from internvl_benchmark.adapter import fuse_and_compact
    return fuse_and_compact(model, batch, features, topk="selection" in batch[0])


def target_spec(count, policy):
    return dict(TARGET_POLICY, **policy, shape=[count, TOKENS])


def read_target_meta(path, count, subset_id):
    manifest = read_json(Path(path) / "manifest.json")
    expected = target_spec(count, {"subset_id": subset_id})
    if any(manifest["policy"].get(k) != v for k, v in expected.items()):
        raise ValueError("Target uses another subset or attention policy")
    return manifest


def find_target(explicit, count, subset_id):
    candidates = [Path(explicit)] if explicit else sorted({p.parent for p in Path("/kaggle/input").rglob("targets.npy")})
    valid = []
    for path in candidates:
        try:
            manifest = read_target_meta(path, count, subset_id)
            if "shard_id" in manifest["policy"]:
                raise ValueError("Expected the merged target directory, not a worker shard")
            valid.append((path, manifest))
        except (OSError, ValueError, KeyError) as exc:
            print(f"Skipping target {path}: {exc}")
    if len(valid) != 1:
        raise ValueError("Attach Notebook 1 output and set TARGET_INPUT to its target directory if needed")
    return valid[0]


def open_target(root, rows, policy):
    root = Path(root)
    manifest = read_target_meta(root, len(rows), policy["subset_id"])
    if (any(manifest["policy"].get(k) != v for k, v in policy.items())
            or digest(root / "samples.jsonl") != manifest["samples_sha256"]
            or read_jsonl(root / "samples.jsonl") != mapping_for(rows)
            or digest(root / "targets.npy", progress=True) != manifest["targets_sha256"]):
        raise ValueError("Target and scoring model, cache, or QA mapping disagree")
    array = np.load(root / "targets.npy", mmap_mode="r", allow_pickle=False)
    if array.shape != (len(rows), TOKENS) or array.dtype != np.float32:
        raise ValueError("Target has the wrong shape or dtype")
    for i in range(0, len(array), 256):
        scores = array[i:i + 256]
        if (not np.isfinite(scores).all() or (scores < 0).any()
                or (scores.sum(axis=-1, dtype=np.float64) > 1.0001).any()):
            raise ValueError("Target must contain valid single-layer attention probabilities")
    return array


def fsync(path):
    with Path(path).open("r+b") as stream:
        os.fsync(stream.fileno())


def tail_hash(array, order, end):
    return hashlib.sha256(array[order[max(0, end-16):end]].tobytes()).hexdigest()


def run_target(model, rows, prepared, reader, root, policy, *, batch_size, on_progress=lambda done: None):
    import torch
    from internvl_analysis.collector import collect_prompt_attention
    if batch_size < 1:
        raise ValueError("Target batch size must be positive")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    spec = target_spec(len(rows), policy)
    mapping = mapping_for(rows)
    order = sorted(range(len(rows)), key=lambda i: (reader.index[rows[i]["frame_key"]], i))
    with FileLock(str(root) + ".lock"), torch.inference_mode():
        if (root / "manifest.json").exists():
            return open_target(root, rows, policy)
        payload, progress = root / "targets.npy", root / "progress.json"
        state_policy = dict(spec, batch_size=batch_size, order="cache-index-then-sample", order_id=identity(order))
        if progress.exists():
            state = read_json(progress)
            start = state["done"]
            array = np.load(payload, mmap_mode="r+", allow_pickle=False)
            if (state["policy"] != state_policy or array.shape != (len(rows), TOKENS)
                    or array.dtype != np.float32 or not 0 <= start <= len(rows)
                    or read_jsonl(root / "samples.jsonl") != mapping or state["tail"] != tail_hash(array, order, start)):
                raise ValueError("Cannot resume this target with different or corrupt inputs")
        else:
            atomic_jsonl(root / "samples.jsonl", mapping)
            array = np.lib.format.open_memmap(payload, mode="w+", dtype=np.float32, shape=(len(rows), TOKENS))
            start = 0
            atomic_json(progress, dict(policy=state_policy, done=0, tail=tail_hash(array, order, 0)))
        on_progress(start)
        for left in tqdm(range(start, len(rows), batch_size), desc=f"Last-prompt layer {TARGET_LAYER}"):
            right = min(left + batch_size, len(rows))
            indices = order[left:right]
            batch = [prepared[i] for i in indices]
            inputs = fuse(model, batch, features_for(indices, rows, reader))
            width = inputs["input_ids"].shape[1]
            inputs["image_positions"] = [(r["image_positions"] + width - len(r["input_ids"])).tolist() for r in batch]
            values = collect_prompt_attention(model, inputs, layer_ids=[TARGET_LAYER])
            array[indices] = values[:, 0].numpy()
            array.flush()
            fsync(payload)
            atomic_json(progress, dict(policy=state_policy, done=right, tail=tail_hash(array, order, right)))
            on_progress(right)
        del array
        atomic_json(root / "manifest.json", dict(policy=spec, targets_sha256=digest(payload, progress=True),
                                                 samples_sha256=digest(root / "samples.jsonl")))
    return open_target(root, rows, policy)


def nll_batch(model, inputs, batch, *, oracle=False):
    import torch
    from internvl_analysis.collector import _decoder_args, score_fixed_answer
    ids = inputs["input_ids"]
    labels = torch.full_like(ids, -100)
    for i, row in enumerate(batch):
        n = row["answer_len"]
        if n < 1:
            raise ValueError("Every example must have GT answer tokens")
        labels[i, -n:] = ids[i, -n:]
    if not oracle:
        return -score_fixed_answer(model, inputs, labels, chunk_size=64).numpy()
    hidden = model.model(**_decoder_args(inputs)).last_hidden_state
    logits = model.output(hidden).float()
    losses = torch.nn.functional.cross_entropy(logits[:, :-1].transpose(1, 2), labels[:, 1:],
                                               reduction="none", ignore_index=-100)
    return (losses.sum(-1) / labels.ne(-100).sum(-1)).cpu().numpy()


def nll_preflight(model, rows, prepared, reader, target):
    from internvl_sum24.data import topk_indices
    probe = sorted(range(min(128, len(rows))), key=lambda i: len(prepared[i]["input_ids"]))
    ids = [probe[0], probe[-1]]
    features = features_for(ids, rows, reader)
    for k in (None, 8, 512):
        batch = [prepared[i] for i in ids]
        if k is not None:
            batch = [dict(row, selection=selection)
                     for row, selection in zip(batch, topk_indices(target[ids], k), strict=True)]
        inputs = fuse(model, batch, features)
        fast = nll_batch(model, inputs, batch)
        oracle = nll_batch(model, inputs, batch, oracle=True)
        singles = [nll_batch(model, fuse(model, [row], [feature]), [row])[0]
                   for row, feature in zip(batch, features, strict=True)]
        np.testing.assert_allclose(fast, oracle, rtol=1e-4, atol=2e-3)
        np.testing.assert_allclose(fast, singles, rtol=2e-3, atol=2e-2)
        print(f"NLL parity passed for k={k} (full logits and singleton batch)")


def nll_spec(policy, chunk_rows, batch_sizes):
    return dict(schema="internvl-router-nll-v1", **policy, chunk_rows=chunk_rows, batch_sizes=batch_sizes,
                columns=list(COLUMNS), answer_policy="mean GT answer only; excludes EOS",
                position_policy="original RoPE positions")


def run_nll(model, rows, prepared, reader, target, root, policy, *, chunk_rows, batch_sizes,
            on_progress=lambda done: None):
    import torch
    from internvl_sum24.data import topk_indices
    if chunk_rows < 1 or set(batch_sizes) != set(COLUMNS) or min(batch_sizes.values()) < 1:
        raise ValueError("Chunk size and all eight batch sizes must be positive")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    spec = nll_spec(policy, chunk_rows, batch_sizes)
    order = sorted(range(len(rows)), key=lambda i: (reader.index[rows[i]["frame_key"]], i))
    with FileLock(str(root) + ".lock"), torch.inference_mode():
        config = root / "run.json"
        if config.exists() and read_json(config) != spec:
            raise ValueError("Existing NLL run uses a different configuration")
        atomic_json(config, spec)
        parts = root / "chunks"
        parts.mkdir(exist_ok=True)
        nll_preflight(model, rows, prepared, reader, target)
        output = [None] * len(rows)
        for left in tqdm(range(0, len(order), chunk_rows), desc="NLL data chunks"):
            ids = order[left:left + chunk_rows]
            path = parts / f"{left:06d}.json"
            if path.exists():
                saved = read_json(path)
                data = saved["values"]
                if (saved["ids"] != ids or identity(data) != saved["digest"] or np.shape(data) != (len(ids), 8)
                        or not np.isfinite(data).all() or np.min(data) < 0):
                    raise ValueError("Invalid or corrupted committed NLL chunk")
            else:
                features, score = features_for(ids, rows, reader), target[ids]
                matrix = np.empty((len(ids), len(LEVELS)), dtype=np.float32)
                for col, (k, name) in enumerate(zip(LEVELS, COLUMNS, strict=True)):
                    selections = None if k is None else topk_indices(score, k)
                    size = batch_sizes[name]
                    for start in range(0, len(ids), size):
                        end = min(start + size, len(ids))
                        batch = [prepared[ids[i]] if selections is None
                                 else dict(prepared[ids[i]], selection=selections[i]) for i in range(start, end)]
                        fused = fuse(model, batch, features[start:end])
                        matrix[start:end, col] = nll_batch(model, fused, batch)
                if not np.isfinite(matrix).all() or (matrix < 0).any():
                    raise ValueError("Invalid NLL")
                data = matrix.tolist()
                atomic_json(path, dict(ids=ids, values=data, digest=identity(data)))
            for i, values in zip(ids, data, strict=True):
                output[i] = dict(id=rows[i]["sample_id"], **dict(zip(COLUMNS, values, strict=True)))
            on_progress(left + len(ids))
        artifact = root / "router_nll.jsonl"
        atomic_jsonl(artifact, output)
        atomic_json(root / "manifest.json", dict(policy=spec, count=len(output), sha256=digest(artifact)))
        return artifact


def gpu_devices(requested):
    import torch
    count = torch.cuda.device_count()
    slots = os.environ.get("CUDA_VISIBLE_DEVICES")
    names = slots.split(",") if slots else [str(i) for i in range(count)]
    wanted = min(2, count) if requested == "auto" else requested
    if type(wanted) is not int or not 1 <= wanted <= min(2, count, len(names)):
        raise ValueError("Set GPU_COUNT to 'auto', or select a GPU accelerator with the requested 1 or 2 devices")
    print(f"Using {wanted} GPU worker(s): " + ", ".join(torch.cuda.get_device_name(i) for i in range(wanted)))
    return names[:wanted]


def partition_frames(rows, count):
    """Keep each image group on one device and balance by number of QAs."""
    if count < 1:
        raise ValueError("Worker count must be positive")
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["frame_key"]].append(i)
    if len(groups) < count:
        raise ValueError("Every GPU must receive at least one frame")
    shards = [[] for _ in range(count)]
    for key in sorted(groups, key=lambda k: (-len(groups[k]), k)):
        rank = min(range(count), key=lambda i: (len(shards[i]), i))
        shards[rank].extend(groups[key])
    return [sorted(shard) for shard in shards]


def launch_workers(workers, devices, description):
    """Run one isolated process per visible GPU and report aggregate progress."""
    if len(workers) != len(devices):
        raise ValueError("Expected one job per GPU")
    import internvl_benchmark
    paths = [Path(__file__).resolve().parent, Path(internvl_benchmark.__file__).resolve().parent.parent]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([*(str(p) for p in paths), os.environ.get("PYTHONPATH", "")]),
               OMP_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    processes = {}
    try:
        for rank, (command, status, log, size, already_done) in enumerate(workers):
            if already_done == size:
                continue
            status.unlink(missing_ok=True)
            with log.open("ab") as stream:
                processes[rank] = subprocess.Popen([sys.executable, *command], stdout=stream, stderr=subprocess.STDOUT,
                                                   env=dict(env, CUDA_VISIBLE_DEVICES=str(devices[rank])))
        total = sum(job[3] for job in workers)
        with tqdm(total=total, desc=description, unit="item") as bar:
            while True:
                counts, phases = [], []
                for rank, (_, status, log, size, already_done) in enumerate(workers):
                    process = processes.get(rank)
                    code = None if process is None else process.poll()
                    if code not in (None, 0):
                        with log.open("rb") as stream:
                            stream.seek(max(0, log.stat().st_size - 4000))
                            tail = stream.read().decode("utf-8", errors="replace")
                        raise RuntimeError(f"GPU worker {rank} failed ({code}). Log: {log}\n{tail}")
                    progress = read_json(status) if status.exists() else {}
                    done = (size if process is None or code == 0 else
                            min(size, progress.get("done", already_done + progress.get("completed", 0))))
                    counts.append(done)
                    phases.append(progress.get("phase"))
                bar.update(sum(counts) - bar.n)
                bar.set_postfix_str(" | ".join(
                    f"GPU{i}: {n}/{workers[i][3]}" + (f" {phases[i]}" if phases[i] and n < workers[i][3] else "")
                    for i, n in enumerate(counts)))
                if all(p.poll() == 0 for p in processes.values()):
                    break
                time.sleep(2)
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
        for process in processes.values():
            if process.poll() is None:
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def shard_policy(policy, indices):
    return dict(policy, shard_id=identity(indices))


def finish_targets(root, parts, shards, rows, policy):
    root = Path(root)
    if (root / "manifest.json").exists():
        return open_target(root, rows, policy)
    root.mkdir(parents=True, exist_ok=True)
    pending = root / "targets.pending.npy"
    array = np.lib.format.open_memmap(pending, mode="w+", dtype=np.float32, shape=(len(rows), TOKENS))
    for part, indices in zip(parts, shards, strict=True):
        target = open_target(part, [rows[i] for i in indices], shard_policy(policy, indices))
        array[indices] = target
    array.flush()
    del array
    fsync(pending)
    pending.replace(root / "targets.npy")
    atomic_jsonl(root / "samples.jsonl", mapping_for(rows))
    atomic_json(root / "manifest.json", dict(policy=target_spec(len(rows), policy),
                                             targets_sha256=digest(root / "targets.npy", progress=True),
                                             samples_sha256=digest(root / "samples.jsonl")))
    return open_target(root, rows, policy)


def read_nll(root, rows, spec):
    root = Path(root)
    artifact = root / "router_nll.jsonl"
    expected = dict(policy=spec, count=len(rows), sha256=digest(artifact))
    if read_json(root / "manifest.json") != expected:
        raise ValueError("NLL shard checksum, count or policy mismatch")
    records = read_jsonl(artifact)
    if len(records) != len(rows) or any(record.get("id") != row["sample_id"]
                                       or set(record) != {"id", *COLUMNS}
                                       or not np.isfinite([record[k] for k in COLUMNS]).all()
                                       for record, row in zip(records, rows, strict=True)):
        raise ValueError("NLL shard ID/order/scores mismatch")
    return records


def finish_nll(output, parts, shards, rows, policy, options):
    output = Path(output)
    spec = nll_spec(policy, **options)
    if (output / "manifest.json").exists():
        read_nll(output, rows, spec)
        return output / "router_nll.jsonl"
    records = [None] * len(rows)
    for part, ids in zip(parts, shards, strict=True):
        values = read_nll(part, [rows[i] for i in ids], nll_spec(shard_policy(policy, ids), **options))
        for i, record in zip(ids, values, strict=True):
            records[i] = record
    if any(record is None for record in records):
        raise ValueError("Incomplete NLL shard coverage")
    artifact = atomic_jsonl(output / "router_nll.jsonl", records)
    atomic_json(output / "manifest.json", dict(policy=spec, count=len(rows), sha256=digest(artifact)))
    return artifact


def export_train_nll(nll_path, rows, source):
    """Write train-format QA and camera records with the finished NLL scores."""
    root = Path(nll_path).parent
    spec = read_json(root / "manifest.json")["policy"]
    records = read_nll(root, rows, spec)
    output = root / "router_nll.json"
    enriched = [({**qa, **{name: record[name] for name in COLUMNS}}, cameras)
                for (qa, cameras), record in zip(source, records, strict=True)]
    for qa, _ in enriched:
        qa.pop("id", None)
    pending = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=root,
                                prefix="router_nll.", suffix=".tmp", delete=False) as stream:
            pending = Path(stream.name)
            json.dump(enriched, stream, ensure_ascii=False, allow_nan=False, indent=6)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(output)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
    return output


def run_parallel(kind, rows, receipt, base, merged, output, policy, devices, *, options, target_dir=None):
    if kind not in ("target", "nll"):
        raise ValueError("Unknown Router stage")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if kind == "target":
        final = output / TARGET_DIRECTORY
    else:
        final = output / "nll"
    if (final / "manifest.json").exists():
        return (open_target(final, rows, policy) if kind == "target"
                else finish_nll(final, [], [], rows, policy, options))
    root = output / "work_shards"
    root.mkdir(exist_ok=True)
    with FileLock(str(root) + ".lock"):
        shards = partition_frames(rows, len(devices))
        plan = dict(kind=kind, mapping_id=identity(mapping_for(rows)), policy=policy, options=options,
                    shards=shards)
        plan_path = root / "plan.json"
        if plan_path.exists() and read_json(plan_path) != plan:
            raise ValueError("Shard count, measurement policy or options differ; use the same run settings or a fresh OUTPUT")
        atomic_json(plan_path, plan)
        atomic_jsonl(root / "inputs.jsonl", rows)
        request = dict(rows=str(root / "inputs.jsonl"), base=str(base), merged=str(merged),
                       target=str(target_dir) if target_dir is not None else None,
                       cache=receipt, plan=str(plan_path), root=str(root))
        request_path = root / "request.json"
        atomic_json(request_path, request)
        parts = [root / f"rank_{rank}" for rank in range(len(shards))]
        jobs = []
        for rank, (part, indices) in enumerate(zip(parts, shards, strict=True)):
            count = len(indices)
            already_done = count if (part / "manifest.json").exists() else 0
            jobs.append((["-m", "router_kaggle", "--worker", str(request_path), "--rank", str(rank)],
                         root / f"rank_{rank}.status.json", root / f"rank_{rank}.log", count, already_done))
        launch_workers(jobs, devices,
                       f"Last-prompt layer {TARGET_LAYER} QA" if kind == "target" else "Teacher-forced NLL QA")
        if sorted(i for shard in shards for i in shard) != list(range(len(rows))):
            raise ValueError("Shard membership must partition all QAs")
        return (finish_targets(final, parts, shards, rows, policy) if kind == "target"
                else finish_nll(final, parts, shards, rows, policy, options))


def worker(request_path, rank):
    from internvl_analysis.checkpoint import load_merged
    from internvl_benchmark.cache import open_cache

    request = read_json(request_path)
    plan = read_json(request["plan"])
    rows = read_jsonl(request["rows"])
    if plan["mapping_id"] != identity(mapping_for(rows)) or plan["policy"]["subset_id"] != identity(rows):
        raise ValueError("Worker QA mapping changed after sharding")
    if cache_id(request["cache"]) != plan["policy"]["cache_id"]:
        raise ValueError("Worker cache differs from validated cache")
    if read_json(Path(request["merged"]) / "manifest.json")["identity"] != plan["policy"]["model"]:
        raise ValueError("Worker model differs from the model recorded for this run")
    indices = plan["shards"][rank]
    selected = [rows[i] for i in indices]
    root = Path(request["root"])
    status = root / f"rank_{rank}.status.json"
    output = root / f"rank_{rank}"
    policy = shard_policy(plan["policy"], indices)
    kind = plan["kind"]
    with FileLock(str(output) + ".worker.lock"):
        atomic_json(status, dict(done=0, phase="loading model"))
        model = load_merged(request["merged"], "cuda:0").eval()
        model.model.config.output_hidden_states = False
        reader = open_cache(request["cache"])
        base = Path(request["base"])
        atomic_json(status, dict(done=0, phase="tokenizing"))
        prepared = encode(selected, base, with_answers=kind == "nll")

        def progress(done):
            atomic_json(status, dict(done=done))

        if kind == "target":
            run_target(model, selected, prepared, reader, output, policy, on_progress=progress, **plan["options"])
        else:
            atomic_json(status, dict(done=0, phase="NLL preflight"))
            target = np.load(Path(request["target"]) / "targets.npy", mmap_mode="r", allow_pickle=False)
            run_nll(model, selected, prepared, reader, target[indices], output, policy, on_progress=progress,
                    **plan["options"])
        progress(len(selected))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--rank", type=int, required=True)
    args = parser.parse_args()
    worker(args.worker, args.rank)
