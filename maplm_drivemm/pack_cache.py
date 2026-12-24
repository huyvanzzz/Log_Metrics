"""Pack a completed MAPLM cache part into one features.npy without re-encoding."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from drivemm_baseline.files import read_json, write_json
from drivemm_cache.cache import fingerprint
from drivemm_cache.sources import sha256

from .feature_cache import FEATURE_DTYPE, FEATURE_SHAPE, cache_source, open_shard, shard_ranges


def pack(source, destination):
    source, destination = source.resolve(), destination.resolve()
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError('Choose a new destination outside the source part')
    manifest = read_json(source / 'manifest.json')
    expected = manifest.pop('fingerprint')
    if fingerprint(manifest) != expected:
        raise ValueError(f'Invalid cache manifest in {source}')
    plan = manifest['plan']
    if plan['source'] != cache_source(plan['source']['split']):
        raise ValueError(f'Unexpected MAPLM cache format in {source}')
    records = manifest['shards']
    if [(row['file'], row['start'], row['stop']) for row in records] != shard_ranges(plan):
        raise ValueError(f'Incomplete or invalid shard coverage in {source}')

    count = len(plan['frames'])
    new_plan = dict(plan, shard_frames=count, single_file=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image_hashes = {}
    with TemporaryDirectory(prefix='.pack-maplm-', dir=destination.parent) as directory:
        staged = Path(directory) / 'part'
        staged.mkdir()
        path = staged / 'features.npy'
        output = np.lib.format.open_memmap(path, mode='w+', dtype=FEATURE_DTYPE,
                                           shape=(count, *FEATURE_SHAPE))
        try:
            for row in records:
                values = open_shard(source, row, verify_hash=True)
                output[row['start']:row['stop']] = values
                del values
                image_hashes.update(row.get('image_sha256', {}))
            output.flush()
        finally:
            del output
        receipt = dict(file=path.name, start=0, stop=count, bytes=path.stat().st_size, sha256=sha256(path),
                       plan=fingerprint(new_plan), image_sha256=image_hashes)
        compact = dict(plan=new_plan, shards=[receipt])
        compact['fingerprint'] = fingerprint(compact)
        write_json(staged / 'manifest.json', compact)
        staged.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Completed part with multiple shards')
    parser.add_argument('destination', type=Path, help='New part directory on a disk with space for one features.npy')
    args = parser.parse_args()
    print(pack(args.source, args.destination))


if __name__ == '__main__':
    main()
