"""Build a resumable FP16 cache of DriveMM features for four-view MAPLM."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

from filelock import FileLock
import numpy as np

from drivemm_baseline.files import read_json, write_json
from drivemm_cache.cache import fingerprint
from drivemm_cache.encoder import VisionEncoder
from drivemm_cache.images import load_frame
from drivemm_cache.sources import resolve_model_files, sha256

from .data import SPLIT_FRAMES, load_frames, resolve_file
from .feature_cache import FEATURE_DTYPE, FEATURE_SHAPE, cache_source, frame_entries, open_shard, shard_ranges


def encode_shard(path, frames, encoder, image_paths):
    output = np.lib.format.open_memmap(path, mode='w+', dtype=FEATURE_DTYPE,
                                       shape=(len(frames), *FEATURE_SHAPE))
    try:
        for row, frame in enumerate(frames):
            images = load_frame(frame.images, image_paths)
            try:
                features = encoder.encode_frame(images)
            finally:
                for image in images:
                    image.close()
            if features.shape != FEATURE_SHAPE or features.dtype != FEATURE_DTYPE:
                raise ValueError(f'{frame.id}: unexpected DriveMM features {features.shape} {features.dtype}')
            output[row] = features
        output.flush()
    finally:
        del output


def build(output, split, frames, make_encoder, *, dataset_dir=None, work_dir=None, shard_frames=32,
          download_workers=2, single_file=False):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(output / '.build.lock', timeout=0):
        local_images = {name: resolve_file(name, dataset_dir) for frame in frames for name in frame.images
                        if dataset_dir is not None}
        plan = dict(source=cache_source(split), frames=frame_entries(frames), shard_frames=shard_frames,
                    local_image_hashes={name: sha256(path) for name, path in local_images.items()})
        if single_file:
            plan.update(shard_frames=len(frames), single_file=True)
        ranges = shard_ranges(plan)
        plan_path = output / 'plan.json'
        if plan_path.exists() and read_json(plan_path) != plan:
            raise ValueError(f'{output} belongs to a different cache build; choose a new --output directory')
        write_json(plan_path, plan)
        plan_id = fingerprint(plan)
        shards = []
        encoder = None
        for name, start, stop in ranges:
            receipt_path = output / f'{name}.json'
            if receipt_path.exists():
                receipt = read_json(receipt_path)
                if (receipt['plan'], receipt['file'], receipt['start'], receipt['stop']) != (plan_id, name, start, stop):
                    raise ValueError(f'Wrong MAPLM cache receipt at {receipt_path}')
                open_shard(output, receipt, verify_hash=True)
                print(f'Reused {name} ({stop}/{len(frames)} frames)', flush=True)
            else:
                if encoder is None:
                    encoder = make_encoder()
                begun = perf_counter()
                selected = frames[start:stop]
                image_paths = local_images
                if not image_paths:
                    names = [image for frame in selected for image in frame.images]
                    with ThreadPoolExecutor(max_workers=download_workers) as pool:
                        image_paths = dict(zip(names, pool.map(resolve_file, names), strict=True))
                image_hashes = {name: plan['local_image_hashes'].get(name) or sha256(image_paths[name])
                                for frame in selected for name in frame.images}
                with TemporaryDirectory(dir=work_dir, prefix='maplm-shard-') as scratch:
                    staged = Path(scratch) / name
                    encode_shard(staged, selected, encoder, image_paths)
                    receipt = dict(plan=plan_id, file=name, start=start, stop=stop, bytes=staged.stat().st_size,
                                   sha256=sha256(staged), image_sha256=image_hashes,
                                   build_seconds=round(perf_counter() - begun, 3))
                    target = output / f'{name}.tmp'
                    shutil.copyfile(staged, target)
                    target.replace(output / name)
                write_json(receipt_path, receipt)
                print(f'Built {name} ({stop}/{len(frames)} frames)', flush=True)
            shards.append(receipt)
        manifest = dict(plan=plan, shards=shards)
        manifest['fingerprint'] = fingerprint(manifest)
        write_json(output / 'manifest.json', manifest)
        return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=SPLIT_FRAMES, default='test')
    parser.add_argument('--dataset-dir', type=Path, help='Local pinned MAPLM annotation and images, if already downloaded')
    parser.add_argument('--model-dir', type=Path, help='Local pinned DriveMM checkpoint or vision shard and config')
    parser.add_argument('--output', type=Path, required=True, help='Persistent cache directory')
    parser.add_argument('--work-dir', type=Path, help='Fast local disk for staging one shard')
    parser.add_argument('--shard-frames', type=int, default=32)
    parser.add_argument('--single-file', action='store_true', help='Write one features.npy for this part')
    parser.add_argument('--download-workers', type=int, default=2, help='Concurrent Hub image downloads per process')
    parser.add_argument('--start-frame', type=int, default=0, help='Zero-based starting row in the pinned annotation')
    parser.add_argument('--limit', type=int, help='Build at most N frames from --start-frame')
    args = parser.parse_args()
    count = SPLIT_FRAMES[args.split]
    if args.shard_frames < 1 or not 0 <= args.start_frame < count:
        parser.error('Use a positive --shard-frames and a --start-frame within the split')
    if args.download_workers < 1:
        parser.error('--download-workers must be positive')
    remaining = count - args.start_frame
    if args.limit is not None and not 1 <= args.limit <= remaining:
        parser.error('--limit must fit within the selected split from --start-frame')

    annotation = resolve_file(f'data/{args.split}/{args.split}.json', args.dataset_dir)
    stop = args.start_frame + (args.limit if args.limit is not None else remaining)
    frames = load_frames(annotation, args.split, 'all', limit=stop)[args.start_frame:]

    def make_encoder():
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required to build new feature shards')
        return VisionEncoder.from_files(resolve_model_files(args.model_dir), device='cuda:0')

    manifest = build(args.output, args.split, frames, make_encoder, dataset_dir=args.dataset_dir,
                     work_dir=args.work_dir, shard_frames=args.shard_frames, download_workers=args.download_workers,
                     single_file=args.single_file)
    print(f'Complete: {len(frames)} frames, {len(manifest["shards"])} shards at {args.output.resolve()}')


if __name__ == '__main__':
    main()
