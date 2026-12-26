"""Sweep DriveMM FP16 batch sizes with a pinned four-view MAPLM cache."""
import argparse
import csv
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from drivemm_baseline.files import read_json, write_json
from drivemm_baseline.model import download_model
from drivemm_cache.cache import fingerprint
from drivemm_cache.sources import sha256

from .feature_cache import FEATURE_DTYPE, FEATURE_SHAPE, cache_source, open_shard, shard_ranges


OOM = re.compile(r'CUDA(?: error)?:? out of memory|torch(?:\.cuda)?\.OutOfMemoryError', re.I)
CSV_FIELDS = (
    'split', 'batch_size', 'status', 'questions_completed', 'inference_seconds', 'questions_per_second',
    'peak_vram_mib', 'peak_inference_vram_mib', 'peak_torch_allocated_mib', 'peak_torch_reserved_mib',
)


def checked_manifest(path):
    manifest = read_json(path)
    identity = manifest.pop('fingerprint')
    if fingerprint(manifest) != identity or manifest['plan']['source'] != cache_source('test'):
        raise ValueError(f'Invalid MAPLM test cache manifest: {path}')
    plan = manifest['plan']
    layout = [(row['file'], row['start'], row['stop']) for row in manifest['shards']]
    if layout != shard_ranges(plan) or len({row['id'] for row in plan['frames']}) != len(plan['frames']):
        raise ValueError(f'Invalid MAPLM frame or shard coverage: {path}')
    manifest['fingerprint'] = identity
    return manifest


def materialize_input(args, tmp):
    if args.cache_dir is not None:
        root = args.cache_dir.resolve()
        manifest = checked_manifest(root / 'manifest.json')
        return manifest, lambda row: root / row['file']

    import kagglehub

    manifest_path = Path(kagglehub.dataset_download(args.kaggle_cache, path='manifest.json'))
    manifest = checked_manifest(manifest_path)
    root = tmp / 'downloaded-cache'
    root.mkdir()

    def resolve(row):
        path = root / row['file']
        if not path.is_file():
            original = Path(kagglehub.dataset_download(args.kaggle_cache, path=row['file']))
            path.symlink_to(original.resolve())
        return path

    return manifest, resolve


def prepare_smoke_cache(manifest, resolve, count, directory):
    """Copy existing feature rows into a small, identical cache for every trial."""
    if count > len(manifest['plan']['frames']):
        raise ValueError('The input cache has fewer frames than the smoke sample')
    directory.mkdir()
    path = directory / 'features.npy'
    out = np.lib.format.open_memmap(path, mode='w+', dtype=FEATURE_DTYPE, shape=(count, *FEATURE_SHAPE))
    hashes = {}
    try:
        for row in manifest['shards']:
            start, stop = row['start'], min(row['stop'], count)
            if start >= count:
                break
            original = resolve(row)
            values = open_shard(original.parent, row, verify_hash=True)
            out[start:stop] = values[:stop - start]
            del values
            hashes.update(row.get('image_sha256', {}))
        out.flush()
    finally:
        del out
    original_plan = manifest['plan']
    frames = original_plan['frames'][:count]
    images = {name for frame in frames for name in frame['images']}
    plan = dict(original_plan, frames=frames, single_file=True, shard_frames=count,
                local_image_hashes={name: value for name, value in original_plan['local_image_hashes'].items()
                                    if name in images})
    receipt = dict(file=path.name, start=0, stop=count, bytes=path.stat().st_size, sha256=sha256(path),
                   plan=fingerprint(plan), image_sha256={name: value for name, value in hashes.items()
                                                       if name in images})
    compact = dict(plan=plan, shards=[receipt])
    compact['fingerprint'] = fingerprint(compact)
    write_json(directory / 'manifest.json', compact)


def run_trial(args, model, cache, output, batch_size, *, frames=None, method=None):
    kind = 'smoke' if frames is not None else 'full'
    command = [sys.executable, '-u', '-m']
    if method is None:
        command += ['maplm_drivemm', '--views', 'all']
    else:
        command += ['maplm_drivemm.mvpruner', '--config', method]
    command += ['--split', 'test', '--batch-size', str(batch_size), '--model-dir', str(model),
                '--max-new-tokens', str(args.max_new_tokens), '--output', str(output)]
    if method is not None:
        # The MVPruner CLI creates a separate result directory under --output for each preset.
        output = output / method
    output.mkdir(parents=True)
    if cache is not None:
        command += ['--feature-cache', str(cache)]
    if frames is not None:
        command += ['--limit', str(frames)]
    if args.dataset_dir is not None:
        command += ['--dataset-dir', str(args.dataset_dir)]
    print(f'{kind}: starting batch {batch_size}', flush=True)
    log = output / 'worker.log'
    with log.open('w', encoding='utf-8') as handle:
        process = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=False)
    text = log.read_text(encoding='utf-8', errors='replace')
    resource_path = output / 'resources.json'
    stages = read_json(resource_path)['stages'] if resource_path.is_file() else {}
    inference = stages.get('inference', {})
    seconds = inference.get('seconds')
    metric_file = output / 'metrics.json'
    completed = sum(len(read_json(path)['records']) for path in (output / 'receipts').glob('*.json'))
    expected = frames * 4 if frames is not None else 6000
    if process.returncode == 0 and metric_file.is_file() and completed == expected and seconds:
        status = 'ok'
    elif process.returncode and OOM.search(text):
        status = 'oom'
    else:
        status = 'error'

    def peak(key, which):
        values = [stage[key] for stage in which if stage.get(key) is not None]
        return round(max(values) / 2**20, 2) if values else None

    active = [stages.get('load_model', {}), inference]
    row = dict(
        split=kind, batch_size=batch_size, status=status, questions_completed=completed,
        inference_seconds=round(seconds, 4) if seconds else None,
        questions_per_second=round(completed / seconds, 3) if status == 'ok' else None,
        peak_vram_mib=peak('gpu_device_used_peak', active),
        peak_inference_vram_mib=peak('gpu_device_used_peak', [inference]),
        peak_torch_allocated_mib=peak('torch_allocated_peak', active),
        peak_torch_reserved_mib=peak('torch_reserved_peak', active),
    )
    print(row, flush=True)
    if status != 'ok':
        print(text[-2500:], flush=True)
    return row


def save_summary(output, report):
    write_json(output / 'summary.json', report)
    path = output / 'summary.csv'
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(report['runs'])


def benchmark(args, tmp, report):
    manifest, resolve = materialize_input(args, tmp)
    report.update(cache_fingerprint=manifest['fingerprint'], cache_frames=len(manifest['plan']['frames']),
                  smoke_frame_ids=[row['id'] for row in manifest['plan']['frames'][:args.smoke_frames]])
    smoke = tmp / 'smoke-cache'
    prepare_smoke_cache(manifest, resolve, args.smoke_frames, smoke)
    model = args.model_dir or args.work_dir / 'model'
    if args.model_dir is None:
        print('Preparing the pinned DriveMM checkpoint', flush=True)
        download_model(model)

    for batch_size in (1, 2, 4):
        row = run_trial(args, model, smoke, args.output / f'smoke_b{batch_size}', batch_size,
                        frames=args.smoke_frames)
        report['runs'].append(row)
        save_summary(args.output, report)
        if row['status'] == 'error':
            raise RuntimeError(f'Batch {batch_size} failed; see smoke_b{batch_size}/worker.log')
        if batch_size == 1 and row['status'] == 'oom':
            report['status'] = 'smoke_batch_1_oom'
            return

    successful = [row for row in report['runs'] if row['status'] == 'ok']
    fastest = max(successful, key=lambda row: row['questions_per_second'])['batch_size']
    report['fastest_smoke_batch'] = fastest
    report['status'] = 'sweep_complete'
    if args.full_test:
        if report['cache_frames'] != 1500:
            raise ValueError('The full test requires all 1,500 frames')
        full = tmp / 'full-cache'
        full.mkdir()
        for row in manifest['shards']:
            (full / row['file']).symlink_to(resolve(row).resolve())
        write_json(full / 'manifest.json', manifest)
        result = run_trial(args, model, full, args.output / f'full_b{fastest}', fastest)
        report['runs'].append(result)
        report['status'] = 'full_complete' if result['status'] == 'ok' else f'full_{result["status"]}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--cache-dir', type=Path)
    source.add_argument('--kaggle-cache', help='Pinned Kaggle handle, e.g. owner/slug/versions/1')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--dataset-dir', type=Path)
    parser.add_argument('--smoke-frames', type=int, default=8)
    parser.add_argument('--max-new-tokens', type=int, default=48)
    parser.add_argument('--full-test', action='store_true')
    parser.add_argument('--require-l4', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.smoke_frames <= 1500 or args.max_new_tokens < 1:
        parser.error('Use 1–1500 smoke frames and a positive token limit')

    gpu = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'], text=True,
    ).splitlines()[0].rsplit(',', 1)
    name, total = gpu[0].strip(), int(gpu[1])
    if args.require_l4 and not re.search(r'\bL4\b', name):
        raise RuntimeError(f'Expected NVIDIA L4, got {name}')
    args.output.mkdir(parents=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    report = dict(status='running', precision='fp16', gpu=name, gpu_total_mib=total, views='all',
                  smoke_frames=args.smoke_frames, runs=[])
    try:
        with TemporaryDirectory(dir=args.work_dir, prefix='maplm-benchmark-') as work:
            benchmark(args, Path(work), report)
    except BaseException as exc:
        report.update(status='error', error=str(exc))
        raise
    finally:
        save_summary(args.output, report)
        print(f'Summary: {args.output / "summary.json"}', flush=True)


if __name__ == '__main__':
    main()
