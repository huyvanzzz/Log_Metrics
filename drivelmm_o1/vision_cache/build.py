"""Part A driver: frames -> fp16 features, resumable. Runs on a Kaggle T4 (fp16 compute) or any CUDA/CPU device."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import torch

from ..data import ImageResolver, frames_of
from ..images import load_pixel_values
from ..monitor import measured
from ..sources import REPO, REVISION
from .cache import FeatureStore
from .encoder import load_tower


def frame_stats(features, fallback):
    return dict(absmax=float(features.float().abs().max()), fp32_fallback=bool(fallback))


def encode_frame(tower, tower32, pixel_values, device, compute_dtype):
    """[6,3,448,448] -> fp16 [1536,4096] on CPU. fp16 compute that is not finite is redone in fp32 (flagged in the stats)."""
    pixels = pixel_values.to(device=device, dtype=compute_dtype)
    out = tower(pixels)
    fallback = False
    if not bool(torch.isfinite(out).all()):
        if tower32 is None:
            raise FloatingPointError('non-finite features and no fp32 tower to retry with')
        out, fallback = tower32(pixel_values.to(device=device, dtype=torch.float32)), True
    out16 = out.reshape(-1, out.shape[-1]).to(torch.float16)
    if not bool(torch.isfinite(out16).all()):
        raise FloatingPointError('features overflow fp16')
    return out16.cpu(), fallback


def build_cache(checkpoint_dir, image_root, out_dir, samples, monitor, device='cuda', compute_dtype=torch.float16,
                limit_frames=None, stop_after=None, checkpoint_every=8, workers=2, log=print, env=None):
    config = json.loads((Path(checkpoint_dir) / 'config.json').read_text(encoding='utf-8'))
    size = config['force_image_size'] or config['vision_config']['image_size']
    per_view = int((size // config['vision_config']['patch_size']) ** 2 * config['downsample_ratio'] ** 2)
    tokens, hidden = 6 * per_view, config['llm_config']['hidden_size']
    frames = frames_of(samples)
    if limit_frames:
        frames = frames[:limit_frames]
    resolver = ImageResolver(image_root)
    mapping, problems = resolver.check([dict(images=paths) for _, paths in frames])
    if problems:
        raise FileNotFoundError(f'{len(problems)} images missing, e.g. {problems[:3]}')
    with measured(monitor, out_dir, 'load_vision', env):
        tower = load_tower(checkpoint_dir, dtype=compute_dtype, device=device)
        tower32 = None if compute_dtype == torch.float32 else load_tower(checkpoint_dir, dtype=torch.float32, device=device)
    store = FeatureStore.create(out_dir, [frame for frame, _ in frames],
                                dict(model=dict(repo=REPO, revision=REVISION), compute_dtype=str(compute_dtype).replace('torch.', ''),
                                     camera_order='CAM_FRONT_LEFT,CAM_FRONT,CAM_FRONT_RIGHT,CAM_BACK_RIGHT,CAM_BACK,CAM_BACK_LEFT'),
                                tokens=tokens, hidden=hidden)
    todo = [(frame, paths) for frame, paths in frames if store.rows[frame] not in store.done]
    if stop_after:  # time-budgeted session: encode this many, the next call resumes
        todo = todo[:stop_after]
    log(f'{len(frames) - len(todo)}/{len(frames)} frames already cached; encoding {len(todo)}')
    began = time.time()
    with measured(monitor, out_dir, 'build_cache', env), ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(load_pixel_values, [mapping[p] for p in paths], size) for _, paths in todo[:workers + 1]]
        for index, (frame, _) in enumerate(todo):
            pixel_values = futures[index].result()
            nxt = index + workers + 1
            if nxt < len(todo):
                futures.append(pool.submit(load_pixel_values, [mapping[p] for p in todo[nxt][1]], size))
            futures[index] = None
            features, fallback = encode_frame(tower, tower32, pixel_values, device, compute_dtype)
            store.put(frame, features.numpy(), frame_stats(features, fallback))
            if (index + 1) % checkpoint_every == 0 or index + 1 == len(todo):
                store.checkpoint()
                log(f'{index + 1}/{len(todo)} frames, {(time.time() - began) / (index + 1):.2f}s/frame')
    if store.complete:
        with measured(monitor, out_dir, 'finalize_hash', env):
            store.finalize()
    return store
