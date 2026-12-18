"""Parity of a finished cache against the official DriveMM model classes, up to (not including) the LLM.

The official `llava` classes build the model the way `load_pretrained_model` does for a multimodal checkpoint:
`LlavaLlamaForCausalLM(config)` creates the vision tower (Google weights, last layer removed) and `mm_projector`
from the DriveMM config; the checkpoint's own tensors for them (the same names `from_pretrained` would map) are then
loaded over it, in fp16. Only the Llama-3 language model is made tiny (it is never run: `encode_images` stops before
it), so no 16 GB of LLM weights are downloaded. Preprocessing is the official `process_images`.
"""
import json
from pathlib import Path
import random

import numpy as np

from internvl_benchmark.cache import _json
from .cache import CacheReader
from .images import load_frame, resolve_images
from .sources import VISION_SHARD, read_frames, resolve_model_files, resolve_prepared, sha256


def load_official(model_input='', device='cuda:0'):
    """Official model object with the DriveMM vision tower and projector, fp16 on `device` (the first GPU by default); the LLM is a stub."""
    import torch
    from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
    from .encoder import read_vision_tensors
    files = resolve_model_files(model_input)
    config = LlavaLlamaForCausalLM.config_class.from_pretrained(str(files['config.json'].parent))
    # Only the language model shrinks; hidden_size stays 4096 because the projector maps into it.
    config.num_hidden_layers, config.intermediate_size, config.vocab_size = 1, 64, 32
    config.pad_token_id = None
    config.delay_load = False
    model = LlavaLlamaForCausalLM(config)
    tensors = read_vision_tensors(files['model.safetensors.index.json'], files[VISION_SHARD])
    result = model.load_state_dict(tensors, strict=False)
    unexpected = list(result.unexpected_keys)
    missing = [k for k in result.missing_keys if k.startswith(tuple(p for p in ('model.vision_tower.', 'model.mm_projector.')))]
    if unexpected or missing:
        raise ValueError(f'Official classes disagree with the checkpoint: unexpected={unexpected[:3]} missing={missing[:3]}')
    model.to(device=device, dtype=torch.float16).eval()
    return model, model.get_vision_tower().image_processor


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
    model, image_processor = load_official(model_input)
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
        official_path=dict(loader='llava LlavaLlamaForCausalLM(config) + checkpoint vision/projector tensors (LLM stubbed)',
                           torch_dtype='float16', vision_tower_dtype=str(tower.dtype),
                           vision_tower_device=str(tower.device)),
        versions={n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'accelerate')},
        gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    if output is not None:
        Path(output).mkdir(parents=True, exist_ok=True)
        _json(Path(output) / 'parity_report.json', report)
    print(json.dumps({k: report[k] for k in ('passed', 'official_path', 'versions', 'gpus')}, indent=1))
    return report
