"""Parity of a finished cache against the official DriveMM model, loaded with the official `llava` package.

The official path is: load_pretrained_model(<DriveMM>, None, 'llama', multimodal=True) (fp16), process_images(...),
then model.encode_images(images of one frame). Only the LLM attention implementation is changed (T4 has no
flash-attention 2); the vision tower and projector code is the official one.
"""
import json
from pathlib import Path
import random

import numpy as np

from internvl_benchmark.cache import _json
from .cache import CacheReader
from .images import load_frame, resolve_images
from .sources import MODEL_ID, MODEL_REVISION, read_frames, resolve_prepared, sha256


def download_model(model_input=''):
    """The full checkpoint folder (all shards + tokenizer) at the pinned revision, or a local copy of it."""
    if model_input:
        return Path(model_input)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION))


def load_official(model_dir, attn_implementation='sdpa'):
    from llava.model.builder import load_pretrained_model
    tokenizer, model, image_processor, _ = load_pretrained_model(
        str(model_dir), None, 'llama', device_map='auto', attn_implementation=attn_implementation, multimodal=True)
    model.eval()
    return model, image_processor


def pick_rows(count, frames=5, seed=42):
    return sorted(random.Random(seed).sample(range(count), frames))


def compare(cache_dir, image_input, *, model_input='', prepared_input='', frames=5, seed=42, output=None):
    """Encode `frames` cache rows with the official model and compare bit for bit. Writes parity_report.json."""
    import torch
    from llava.mm_utils import process_images
    from . import vendored
    reader = CacheReader(cache_dir)
    cache_frames = read_frames(resolve_prepared(prepared_input))
    resolved = resolve_images(cache_frames, image_input)
    for raw, digest in reader.manifest['images']['sha256'].items():
        if sha256(resolved[raw]) != digest:
            raise ValueError(f'Image {raw} differs from the one the cache was built from')
    model, image_processor = load_official(download_model(model_input))
    tower = model.get_vision_tower()
    siglip, _ = vendored.load()
    vendored_processor = siglip.SigLipImageProcessor()
    results = []
    for row in pick_rows(len(reader), frames, seed):
        paths = cache_frames[row]
        if reader.row(paths) != row:
            raise ValueError('Cache index does not match the prepared frame order')
        images = load_frame(paths, resolved)
        official_pixels = process_images(images, image_processor, model.config)
        ours_pixels = vendored_processor.preprocess(images, return_tensors='pt')['pixel_values']
        pixels_equal = bool(torch.equal(official_pixels, ours_pixels))
        # As the official generate() does: each image to fp16, unsqueezed and concatenated, one encode_images call.
        batch = torch.cat([image.to(device=tower.device, dtype=torch.float16).unsqueeze(0) for image in official_pixels])
        with torch.inference_mode():
            official = model.encode_images(batch).float().cpu().numpy()
        cached = np.asarray(reader[paths], dtype=np.float32)
        diff = np.abs(official - cached)
        results.append(dict(row=row, pixels_equal=pixels_equal, bit_equal=bool(np.array_equal(official, cached)),
                            max_abs_diff=float(diff.max()), max_rel_diff=float((diff / np.maximum(np.abs(official), 1e-3)).max()),
                            mean_abs_diff=float(diff.mean())))
        print(results[-1], flush=True)
    import importlib.metadata
    report = dict(
        passed=all(r['bit_equal'] and r['pixels_equal'] for r in results), frames=results,
        cache_manifest_fingerprint=reader.manifest['fingerprint'], cache_features_sha256=reader.manifest['features_sha256'],
        official_path=dict(loader='llava.model.builder.load_pretrained_model', model_name='llama', torch_dtype='float16',
                           device_map='auto', attn_implementation='sdpa', vision_tower_dtype=str(tower.dtype),
                           vision_tower_device=str(tower.device)),
        versions={n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'accelerate')},
        gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    if output is not None:
        Path(output).mkdir(parents=True, exist_ok=True)
        _json(Path(output) / 'parity_report.json', report)
    print(json.dumps({k: report[k] for k in ('passed', 'official_path', 'versions', 'gpus')}, indent=1))
    return report
