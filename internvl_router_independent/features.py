"""Frozen torchvision B0 extraction, frame-addressed and resumable offline."""
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from internvl_benchmark.cache import CAMERAS, frame_key
from internvl_benchmark.store import atomic_json, digest, identity, read_json

FEATURE_SCHEMA = 'efficientnet-b0-frame-cache-v1'
PREPROCESS = dict(rgb=True, resize_short_edge=256, center_crop=[224, 224],
                  interpolation='bicubic', mean=[.485, .456, .406], std=[.229, .224, .225])


class FrozenEfficientNet(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1
        model = efficientnet_b0(weights=weights)
        self.features = model.features
        self.transform = weights.transforms()
        self.provenance = dict(weights='EfficientNet_B0_Weights.IMAGENET1K_V1',
                               weights_url=weights.url, torchvision=torchvision.__version__,
                               torch=torch.__version__, preprocessing=PREPROCESS)
        self.requires_grad_(False)
        self.eval()
        if sum(p.numel() for p in self.parameters()) != 4007548:
            raise ValueError('Unexpected EfficientNet-B0 feature geometry')

    def train(self, mode=True):
        # Parent training transitions must never update frozen BN statistics.
        return super().train(False)

    def forward(self, images):
        return self.features(images)


def pool_features(maps):
    """NCHW -> global NC and row-major spatial N,16,C; pool independently."""
    if maps.ndim != 4 or maps.shape[1:] != (1280, 7, 7):
        raise ValueError('Expected EfficientNet maps [N,1280,7,7]')
    return (maps.mean((-2, -1)),
            F.adaptive_avg_pool2d(maps, (4, 4)).permute(0, 2, 3, 1).reshape(len(maps), 16, 1280))


def validate_features(work, *, verify_payload=True):
    work = Path(work)
    receipt = read_json(work/'efficientnet.json')
    spec = receipt['identity']
    if not receipt.get('complete') or spec.get('schema') != FEATURE_SCHEMA:
        raise ValueError('Incomplete or incompatible EfficientNet cache')
    layout = read_json(work/'pooled.json')['identity']
    if (spec['frame_keys'] != layout['frame_keys'] or spec['camera_order'] != list(CAMERAS) or
            spec['dataset'] != digest(work/'manifest.json') or spec['preprocessing'] != PREPROCESS or
            spec['weights'] != 'EfficientNet_B0_Weights.IMAGENET1K_V1' or
            spec.get('spatial_order') != 'camera,row,column,channel'):
        raise ValueError('EfficientNet frame mapping, text dataset or preprocessing mismatch')
    frames = len(spec['frame_keys'])
    for filename, shape in [('efficientnet_global.npy', (frames, 6, 1280)),
                            ('efficientnet_spatial.npy', (frames, 6, 16, 1280))]:
        array = np.load(work/filename, mmap_mode='r', allow_pickle=False)
        if array.shape != shape or array.dtype != np.float16:
            raise ValueError('Invalid EfficientNet cache geometry: '+filename)
        if verify_payload and digest(work/filename) != receipt['files'][filename]:
            raise ValueError('EfficientNet feature checksum mismatch: '+filename)
    if receipt['fingerprint'] != identity(dict(identity=spec, files=receipt['files'])):
        raise ValueError('EfficientNet receipt fingerprint mismatch')
    return receipt


def extract(work, groups, image_paths, *, device='cuda:0', batch_frames=8):
    """Extract each distinct frame/camera once; global+spatial share one forward."""
    from PIL import Image
    from filelock import FileLock
    work = Path(work)
    if type(batch_frames) is not int or batch_frames < 1:
        raise ValueError('batch_frames must be positive')
    with FileLock(str(work/'efficientnet.lock'), timeout=0):
        if (work/'efficientnet.json').exists():
            return validate_features(work)
        keys = read_json(work/'pooled.json')['identity']['frame_keys']
        ordered = []
        for key in keys:
            paths = groups[key]
            paths = [paths[c] for c in CAMERAS] if isinstance(paths, dict) else list(paths)
            if len(paths) != 6 or frame_key(paths) != key:
                raise ValueError('Images do not match the canonical frame key: '+key)
            ordered.append(paths)
        source_files = {str(raw): digest(image_paths[raw]) for paths in ordered for raw in paths}
        model = FrozenEfficientNet().to(device)
        gpu = torch.device(device).type == 'cuda'
        spec = dict(schema=FEATURE_SCHEMA, **model.provenance, camera_order=list(CAMERAS),
                    frame_keys=keys, camera_paths=ordered, image_sha256=source_files,
                    spatial_order='camera,row,column,channel', dataset=digest(work/'manifest.json'))
        state_path = work/'efficientnet_progress.json'
        hashes, elapsed, committed = [], 0., 0
        if state_path.exists():
            saved = read_json(state_path)
            if saved['identity'] != spec:
                raise ValueError('Partial EfficientNet cache source changed; choose a new output')
            hashes = saved['frame_hashes']
            committed, elapsed = len(hashes), saved['extraction_seconds']
        arrays = {}
        for kind, shape in [('global', (len(keys), 6, 1280)), ('spatial', (len(keys), 6, 16, 1280))]:
            path = work/f'efficientnet_{kind}.npy'
            if state_path.exists():
                arrays[kind] = np.load(path, mmap_mode='r+', allow_pickle=False)
                if arrays[kind].shape != shape or arrays[kind].dtype != np.float16:
                    raise ValueError('Partial feature cache shape mismatch')
            else:
                if path.exists():
                    raise ValueError('Orphan EfficientNet cache without progress receipt')
                arrays[kind] = np.lib.format.open_memmap(path, mode='w+', dtype=np.float16, shape=shape)
        # Persist identity before extraction so a fresh session can resume at frame boundaries.
        def commit():
            atomic_json(state_path, dict(identity=spec, frame_hashes=hashes, extraction_seconds=elapsed))

        for i, saved_hash in enumerate(hashes):
            if any(identity(arrays[k][i].tobytes().hex()) != saved_hash[k] for k in arrays):
                raise ValueError('Corrupt committed EfficientNet frame')
        commit()
        with torch.inference_mode():
            model(torch.zeros(6, 3, 224, 224, device=device))  # synthetic warmup
            if gpu:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            for start in range(committed, len(keys), batch_frames):
                stop = min(start+batch_frames, len(keys))
                began = time.perf_counter()
                images = []
                for paths in ordered[start:stop]:
                    for raw in paths:
                        with Image.open(image_paths[raw]) as image:
                            images.append(model.transform(image.convert('RGB')))
                maps = model(torch.stack(images).to(device))
                global_, spatial = pool_features(maps)
                values = dict(global_=global_, spatial=spatial)
                for kind in arrays:
                    value = values['global_' if kind == 'global' else kind]
                    value = value.reshape(stop-start, *arrays[kind].shape[1:]).cpu().numpy().astype(np.float16)
                    if not np.isfinite(value).all():
                        raise ValueError('Nonfinite EfficientNet features')
                    arrays[kind][start:stop] = value
                    arrays[kind].flush()
                if gpu:
                    torch.cuda.synchronize(device)
                elapsed += time.perf_counter()-began
                for i in range(start, stop):
                    hashes.append({k: identity(arrays[k][i].tobytes().hex()) for k in arrays})
                commit()
                print(f'EfficientNet frames {stop}/{len(keys)}', flush=True)
        peak = dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if gpu else None,
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if gpu else None)
        files = {f'efficientnet_{k}.npy': digest(work/f'efficientnet_{k}.npy') for k in arrays}
        receipt = dict(identity=spec, files=files, complete=True,
                       fingerprint=identity(dict(identity=spec, files=files)),
                       frozen_parameters=sum(p.numel() for p in model.parameters()),
                       profile=dict(extraction_ms_per_frame=elapsed*1000/max(1, len(keys)), **peak,
                                    timing_scope='six views: image IO, preprocessing, H2D, features, pooling, D2H and cache writes; excludes downloads/warmup'))
        atomic_json(work/'efficientnet.json', receipt)
        return receipt

