"""Crash-resumable FP16 projected visual feature cache for DriveLM Official Val."""
import gc
import os
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from internvl_benchmark.store import atomic_json, read_json
from .data import CAMERAS

FRAME_SHAPE = (6, 256, 2048)


def _fsync_path(path: Path) -> None:
    """Best-effort fsync for memmap-backed files (POSIX-safe, Windows-safe)."""
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _validate_projected_npy(npy_path: Path, expected_frames: int) -> None:
    if not npy_path.is_file():
        raise FileNotFoundError(f'Missing projected visual cache file: {npy_path}')
    arr = np.load(str(npy_path), mmap_mode='r')
    try:
        expected_shape = (expected_frames, *FRAME_SHAPE)
        if tuple(arr.shape) != expected_shape:
            raise ValueError(
                f'projected.npy shape mismatch: expected {expected_shape}, got {tuple(arr.shape)}'
            )
        if arr.dtype != np.float16:
            raise ValueError(f'projected.npy dtype mismatch: expected float16, got {arr.dtype}')
        chunk = 64
        for start in range(0, expected_frames, chunk):
            if not np.isfinite(arr[start:start + chunk]).all():
                raise ValueError(f'Non-finite values detected in projected.npy near frame {start}')
    finally:
        del arr


def _locate_external_projected(val_cache_input: str) -> Path:
    root = Path(val_cache_input)
    if not root.exists():
        raise FileNotFoundError(f'val_cache_input does not exist: {root}')
    if root.is_file():
        if root.name != 'projected.npy':
            raise ValueError(f'Expected projected.npy file, got: {root}')
        return root.resolve()
    for candidate in (root / 'projected.npy', root / 'val_projected_cache' / 'projected.npy'):
        if candidate.is_file():
            return candidate.resolve()
    matches = sorted(root.rglob('projected.npy'))
    if len(matches) == 1:
        return matches[0].resolve()
    if len(matches) > 1:
        raise ValueError(f'Ambiguous projected.npy under {root}: {[str(m) for m in matches]}')
    raise FileNotFoundError(f'Could not locate projected.npy under {root}')


def build_or_load_val_cache(
    cache_dir: Path,
    unique_frame_abs_paths: list[list[str]],
    model_dir: str,
    *,
    val_cache_input: str = '',
    extractor_fn=None,
) -> Path:
    """Load an external FP16 projected cache or build/resume one crash-resumably in `cache_dir`."""
    num_frames = len(unique_frame_abs_paths)
    if num_frames == 0:
        raise ValueError('unique_frame_abs_paths must be non-empty')
    for idx, frame in enumerate(unique_frame_abs_paths):
        if len(frame) != len(CAMERAS):
            raise ValueError(f'Frame {idx} has {len(frame)} camera paths; expected {len(CAMERAS)}')

    frame_names = [[Path(p).name for p in frame] for frame in unique_frame_abs_paths]

    if val_cache_input and str(val_cache_input).strip():
        npy_path = _locate_external_projected(val_cache_input)
        _validate_projected_npy(npy_path, num_frames)
        meta_path = npy_path.parent / 'cache_meta.json'
        if meta_path.is_file():
            meta = read_json(meta_path)
            if meta.get('frame_names') is not None and meta['frame_names'] != frame_names:
                raise ValueError('External projected cache frame_names do not match current val frames')
        return npy_path.parent

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    npy_path = cache_dir / 'projected.npy'
    meta_path = cache_dir / 'cache_meta.json'
    index_path = cache_dir / 'index.json'
    progress_path = cache_dir / 'progress.json'

    if meta_path.is_file():
        meta = read_json(meta_path)
        if meta.get('complete') is True:
            if meta.get('num_frames') != num_frames or meta.get('frame_names') != frame_names:
                raise ValueError(
                    'Existing cache_meta.json does not match current val frames; use a new cache_dir'
                )
            _validate_projected_npy(npy_path, num_frames)
            return cache_dir

    expected_shape = (num_frames, *FRAME_SHAPE)
    completed = 0
    if progress_path.is_file() and npy_path.is_file():
        prog = read_json(progress_path)
        if prog.get('num_frames') != num_frames or prog.get('frame_names') != frame_names:
            raise ValueError(
                'Existing incomplete progress.json does not match current val frames; clear cache_dir'
            )
        completed = int(prog.get('completed', 0))
        if completed < 0 or completed > num_frames:
            raise ValueError(f'Invalid completed frame count in progress.json: {completed}')
        existing = np.load(str(npy_path), mmap_mode='r')
        try:
            if tuple(existing.shape) != expected_shape or existing.dtype != np.float16:
                raise ValueError('Existing incomplete projected.npy has incompatible shape or dtype')
        finally:
            del existing
        arr = np.lib.format.open_memmap(
            str(npy_path), mode='r+', dtype=np.float16, shape=expected_shape
        )
    else:
        arr = np.lib.format.open_memmap(
            str(npy_path), mode='w+', dtype=np.float16, shape=expected_shape
        )

    native_extractor = None
    rel_frames: list[list[str]] = []
    try:
        if completed < num_frames:
            if extractor_fn is None:
                rel_to_abs_map: dict[str, Path] = {}
                for f_idx, frame in enumerate(unique_frame_abs_paths):
                    rel_frame = []
                    for c_idx, abs_p in enumerate(frame):
                        rel_key = f'f{f_idx:06d}/{CAMERAS[c_idx]}/{Path(abs_p).name}'
                        rel_frame.append(rel_key)
                        rel_to_abs_map[rel_key] = Path(abs_p)
                    rel_frames.append(rel_frame)
                from internvl_benchmark.cache import _native_extractor
                native_extractor = _native_extractor(str(model_dir), rel_to_abs_map)

            for f_idx in tqdm(
                range(completed, num_frames),
                initial=completed,
                total=num_frames,
                desc='Build val visual cache',
                unit='frame',
                disable=num_frames < 8,
            ):
                if extractor_fn is not None:
                    feat = np.asarray(extractor_fn(unique_frame_abs_paths[f_idx]))
                else:
                    feat = np.asarray(native_extractor(rel_frames[f_idx]))
                if tuple(feat.shape) != FRAME_SHAPE:
                    raise ValueError(
                        f'Extractor returned shape {tuple(feat.shape)} for frame {f_idx}; '
                        f'expected {FRAME_SHAPE}'
                    )
                feat16 = feat.astype(np.float16, copy=False)
                if not np.isfinite(feat16).all():
                    raise ValueError(f'Non-finite projected features for frame {f_idx}')
                arr[f_idx] = feat16
                arr.flush()
                _fsync_path(npy_path)
                atomic_json(
                    progress_path,
                    {
                        'completed': f_idx + 1,
                        'num_frames': num_frames,
                        'frame_names': frame_names,
                    },
                )
        arr.flush()
        _fsync_path(npy_path)
    finally:
        del arr
        if native_extractor is not None:
            native_extractor = None
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    index_map = {'|'.join(names): idx for idx, names in enumerate(frame_names)}
    atomic_json(index_path, index_map)
    atomic_json(
        meta_path,
        {
            'complete': True,
            'num_frames': num_frames,
            'shape': list(expected_shape),
            'dtype': 'float16',
            'camera_order': list(CAMERAS),
            'frame_names': frame_names,
        },
    )
    progress_path.unlink(missing_ok=True)
    return cache_dir
