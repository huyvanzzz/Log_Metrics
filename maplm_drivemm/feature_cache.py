"""Manifest and read-only access for sharded, four-view MAPLM features."""
from pathlib import Path

import numpy as np

from drivemm_baseline.files import read_json
from drivemm_cache.cache import fingerprint
from drivemm_cache.sources import MODEL_ID, MODEL_REVISION, OFFICIAL_COMMIT, sha256

from .data import ANNOTATION_SHA256, DATASET, REVISION, VIEW_MODES


FEATURE_SHAPE = (4, 729, 4096)
FEATURE_DTYPE = np.dtype('float16')


def frame_entries(frames):
    return [dict(id=frame.id, images=list(frame.images)) for frame in frames]


def cache_source(split):
    return dict(
        schema='maplm-drivemm-four-view-cache-v1',
        dataset=DATASET, dataset_revision=REVISION, split=split, annotation_sha256=ANNOTATION_SHA256[split],
        model=MODEL_ID, model_revision=MODEL_REVISION, vision_code=OFFICIAL_COMMIT,
        views=list(VIEW_MODES['all']), feature_shape=list(FEATURE_SHAPE), dtype=FEATURE_DTYPE.name,
        representation='DriveMM encode_images output before image_newline',
    )


def shard_ranges(plan):
    count = len(plan['frames'])
    step = plan['shard_frames']
    if type(step) is not int or step < 1 or not count:
        raise ValueError('Invalid MAPLM feature cache shard layout')
    if plan.get('single_file'):
        if step != count:
            raise ValueError('A single-file MAPLM cache must cover the whole part')
        return [('features.npy', 0, count)]
    return [(f'shard-{start:06d}.npy', start, min(start + step, count)) for start in range(0, count, step)]


def open_shard(directory, record, *, verify_hash):
    path = directory / record['file']
    if path.stat().st_size != record['bytes']:
        raise ValueError(f'Wrong size for MAPLM feature shard {path}')
    if verify_hash and sha256(path) != record['sha256']:
        raise ValueError(f'SHA-256 mismatch for MAPLM feature shard {path}')
    values = np.load(path, mmap_mode='r', allow_pickle=False)
    expected = (record['stop'] - record['start'], *FEATURE_SHAPE)
    if values.shape != expected or values.dtype != FEATURE_DTYPE:
        raise ValueError(f'Invalid MAPLM feature shard {path}: expected {expected} {FEATURE_DTYPE}')
    return values


class FeatureCache:
    """Read one or more cache parts in benchmark order, without copying shards."""

    def __init__(self, directories, split, frames):
        if isinstance(directories, (str, Path)):
            directories = [directories]
        self.shards = []
        locations = {}
        fingerprints = []
        for directory in map(Path, directories):
            manifest = read_json(directory / 'manifest.json')
            part_id = manifest.pop('fingerprint')
            if fingerprint(manifest) != part_id:
                raise ValueError(f'MAPLM cache manifest fingerprint mismatch at {directory}')
            plan = manifest['plan']
            if plan['source'] != cache_source(split):
                raise ValueError(f'MAPLM cache split, model, or feature format does not match at {directory}')
            records = manifest['shards']
            layout = [(record['file'], record['start'], record['stop']) for record in records]
            if layout != shard_ranges(plan):
                raise ValueError(f'MAPLM cache shard coverage does not match its plan at {directory}')
            for record in records:
                path = directory / record['file']
                if path.stat().st_size != record['bytes']:
                    raise ValueError(f'Wrong size for MAPLM feature shard {path}')
                shard = len(self.shards)
                self.shards.append((directory, record))
                for offset, frame in enumerate(plan['frames'][record['start']:record['stop']]):
                    if frame['id'] in locations:
                        raise ValueError(f'Duplicate cached MAPLM frame {frame["id"]}')
                    locations[frame['id']] = (frame['images'], shard, offset)
            fingerprints.append(part_id)

        self.rows = []
        for frame in frame_entries(frames):
            location = locations.get(frame['id'])
            if location is None or location[0] != frame['images']:
                raise ValueError(f'MAPLM cache is missing frame {frame["id"]} or has the wrong view order')
            self.rows.append(location[1:])
        self.fingerprint = fingerprints[0] if len(fingerprints) == 1 else fingerprint(sorted(fingerprints))
        self.current_shard = None
        self.values = None
        self.verified = set()

    def validate(self):
        for index in dict.fromkeys(shard for shard, _ in self.rows):
            directory, record = self.shards[index]
            open_shard(directory, record, verify_hash=True)
            self.verified.add(index)

    def read(self, index):
        if not 0 <= index < len(self.rows):
            raise IndexError(index)
        shard, offset = self.rows[index]
        if shard != self.current_shard:
            directory, record = self.shards[shard]
            self.values = open_shard(directory, record, verify_hash=shard not in self.verified)
            self.verified.add(shard)
            self.current_shard = shard
        return np.array(self.values[offset], copy=True)
