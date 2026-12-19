"""On-disk feature cache: fp16 memmap [frames, 1536, 4096] + manifest + resumable `done` record.

One row per frame (six camera tiles x 256 tokens), shared by all questions of that frame."""
import json
from pathlib import Path

import numpy as np

from ..files import read_json, sha256_file, write_json

FORMAT = 1
TOKENS, HIDDEN = 1536, 4096
FEATURES, MANIFEST, DONE = 'features.f16', 'manifest.json', 'done.json'


class FeatureStore:
    def __init__(self, directory, manifest, mode):
        self.directory, self.manifest = Path(directory), manifest
        shape = (len(manifest['frames']),) + tuple(manifest['shape'][1:])
        self.array = np.memmap(self.directory / FEATURES, dtype=np.float16, mode=mode, shape=shape)
        self.rows = {frame: i for i, frame in enumerate(manifest['frames'])}
        done = self.directory / DONE
        self.state = read_json(done) if done.exists() else dict(done=[], stats={})

    @classmethod
    def create(cls, directory, frames, meta, tokens=TOKENS, hidden=HIDDEN):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        manifest = dict(format=FORMAT, frames=list(frames), shape=[len(frames), tokens, hidden], dtype='float16', **meta)
        existing = directory / MANIFEST
        if existing.exists():
            old = read_json(existing)
            if {k: v for k, v in old.items() if k != 'sha256'} != manifest:
                raise ValueError(f'{existing} describes a different cache; use a new folder or delete it')
            return cls(directory, old, 'r+')
        write_json(existing, manifest)
        np.memmap(directory / FEATURES, dtype=np.float16, mode='w+', shape=tuple(manifest['shape'])).flush()
        return cls(directory, manifest, 'r+')

    @classmethod
    def open(cls, directory, verify=False):
        manifest = read_json(Path(directory) / MANIFEST)
        if manifest['format'] != FORMAT:
            raise ValueError(f'unsupported cache format {manifest["format"]}')
        store = cls(directory, manifest, 'r')
        if not store.complete:
            raise ValueError(f'cache {directory} is incomplete: {len(store.state["done"])}/{len(manifest["frames"])} frames')
        if verify:
            expected = manifest.get('sha256')
            if not expected or sha256_file(Path(directory) / FEATURES) != expected:
                raise ValueError('cache sha256 mismatch')
        return store

    @property
    def done(self):
        return set(self.state['done'])

    @property
    def complete(self):
        return len(self.done) == len(self.manifest['frames'])

    def put(self, frame, features, stats):
        row = self.rows[frame]
        self.array[row] = features
        self.state['stats'][str(row)] = stats
        self.state['done'] = sorted(self.done | {row})

    def checkpoint(self):
        self.array.flush()
        write_json(self.directory / DONE, self.state)

    def get(self, frame):
        return self.array[self.rows[frame]]

    def finalize(self):
        if not self.complete:
            raise ValueError('cannot finalize an incomplete cache')
        self.checkpoint()
        self.manifest['sha256'] = sha256_file(self.directory / FEATURES)
        write_json(self.directory / MANIFEST, self.manifest)
