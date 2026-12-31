"""Shared CRB splits/text; cached visual inputs selected independently by config."""
from pathlib import Path

import numpy as np
import torch

from internvl_benchmark.store import atomic_json, digest, identity, read_json
from internvl_router.data import load_dataset, padded_batch
from . import SCHEMA
from .config import config_for
from .features import validate_features


class Inputs:
    def __init__(self, work, config, device='cuda:0'):
        self.work = Path(work)
        self.config = config_for(config) if isinstance(config, str) else config
        dataset = load_dataset(self.work)
        self.a = dataset['arrays']
        self.vocab_size = len(dataset['vocab'])
        self.embedding = torch.as_tensor(dataset['embedding'], device=device)
        self.device = torch.device(device)
        self.visual = None
        if self.config.visual_encoder != 'none':
            if self.config.visual_encoder == 'efficientnet_b0':
                validate_features(self.work)
                filename = f'efficientnet_{self.config.visual_pooling}.npy'
            else:
                from internvl_router.pooled import verify_pooled
                verify_pooled(self.work, expected_pool=4)
                filename = 'pooled.npy'
            self.visual = np.load(self.work/filename, mmap_mode='r', allow_pickle=False)
            expected = ((6, 16, 2048) if self.config.visual_encoder == 'vlm' else
                        (6, 1280) if self.config.visual_pooling == 'global' else (6, 16, 1280))
            if (self.visual.shape[1:] != expected or self.visual.dtype != np.float16 or
                    self.a['frame_row'].min() < 0 or self.a['frame_row'].max() >= len(self.visual)):
                raise ValueError('Invalid visual cache geometry or QA frame mapping')

    def batch(self, rows, *, visual_rows=None, zero_visual=False):
        rows = np.asarray(rows, dtype=np.int64)
        ids, mask = padded_batch(self.a['q_offsets'], self.a['q_tokens'], rows)
        q = self.embedding[torch.as_tensor(ids, device=self.device)]
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        visual = None
        if self.visual is not None:
            donors = rows if visual_rows is None else np.asarray(visual_rows, dtype=np.int64)
            if donors.shape != rows.shape:
                raise ValueError('Donor rows must align with target QA rows')
            value = self.visual[self.a['frame_row'][donors]]
            visual = torch.as_tensor(np.array(value, copy=True), device=self.device)
            if zero_visual:
                visual = torch.zeros_like(visual)
        return visual, q, mask


def dataset_identity(work):
    work = Path(work)
    source = dict(dataset=digest(work/'manifest.json'),
                  pooled=digest(work/'pooled.npy'), pooled_layout=read_json(work/'pooled.json')['identity'])
    if (work/'efficientnet.json').exists():
        source['efficientnet'] = validate_features(work)['fingerprint']
    return source


def find_cache(explicit='', root='/kaggle/input'):
    if explicit:
        path = Path(explicit)
    else:
        paths = sorted(Path(root).rglob('independent_cache.json'))
        if len(paths) != 1:
            raise ValueError('Set CACHE_INPUT to the folder containing independent_cache.json')
        path = paths[0].parent
    meta = read_json(path/'independent_cache.json')
    if meta.get('schema') != SCHEMA or not meta.get('complete'):
        raise ValueError('Expected a completed independent visual cache')
    if meta.get('fingerprint') != identity({k: v for k, v in meta.items() if k != 'fingerprint'}):
        raise ValueError('Cache manifest fingerprint mismatch')
    for stage in ('train', 'official'):
        if dataset_identity(path/stage) != meta['datasets'][stage]:
            raise ValueError('Cached dataset mapping or content differs: '+stage)
    if digest(path/'inputs_meta.json') != meta['inputs_meta_sha']:
        raise ValueError('CRB inputs metadata changed')
    from internvl_router_crb.reference import SPLIT
    if not np.array_equal(load_dataset(path/'train')['arrays']['split'], SPLIT):
        raise ValueError('Expected the exact CRB frame split')
    return path


def build_cache(output, *, nll='', projected='', attention='', base='', prepared='',
                image_input='', train_image_index='', batch_frames=8, artifact_output=None,
                image_download_dir='', image_download_workers=2, image_download_retries=8,
                image_reuse_roots=()):
    """One notebook stage prepares both train and official reusable features."""
    import router_kaggle as rk
    from internvl_benchmark.cache import frame_key
    from internvl_benchmark.store import read_jsonl
    from .images import resolve_images
    from internvl_router_crb.data import prepare_train, prepare_test
    from internvl_router_crb.reference import SPLIT
    from .features import extract
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    artifacts = Path(artifact_output) if artifact_output else output
    artifacts.mkdir(parents=True, exist_ok=True)
    if (artifacts/'independent_cache.json').exists():
        return find_cache(artifacts)
    train, official = output/'train', output/'official'
    for path in (train, official):
        path.mkdir(exist_ok=True)
    prepare_train(train, output, SPLIT, nll, projected, base)
    prepare_test(official, output, projected, attention, base, prepared, str(train/'merged'))
    if artifacts.resolve() != output.resolve():
        _copy_inputs(output, artifacts, features=False)
    _, train_groups, _ = rk.read_subset(train_image_index, 'main')
    groups = dict(train_groups)
    for row in read_jsonl(official/'inputs.jsonl'):
        key = frame_key(row['camera_paths'])
        if key != row['feature_key']:
            raise ValueError('Official camera paths differ from feature key')
        groups[key] = row['camera_paths']
    wanted = set()
    for folder in (train, official):
        wanted.update(read_json(folder/'pooled.json')['identity']['frame_keys'])
    if not wanted <= groups.keys():
        raise ValueError('Raw image index misses required train/official frames')
    frames = [groups[key] for key in sorted(wanted)]
    # Outside the feature dataset and independent of the source/version hash.
    # Completed downloads survive both cell reruns and saved Kaggle output.
    image_work = Path(image_download_dir) if image_download_dir else artifacts.parent/'independent_images'
    legacy = sorted(output.parent.glob('independent_cache_*/image_downloads'))
    resolved = resolve_images(frames, image_input, image_work, image_download_workers,
                              max_retries=image_download_retries,
                              reuse_roots=(*image_reuse_roots, output/'image_downloads', *legacy))
    for folder in (artifacts/'train', artifacts/'official'):
        extract(folder, groups, resolved, batch_frames=batch_frames)
    # Keep only reusable inputs; never bundle the merged multi-GB VLM in cache.
    # The caller may keep merged files in scratch; the manifest explicitly lists exports.
    meta = dict(schema=SCHEMA, complete=True, inputs_meta_sha=digest(artifacts/'inputs_meta.json'),
                datasets={stage: dataset_identity(artifacts/stage) for stage in ('train', 'official')})
    meta['fingerprint'] = identity(meta)
    atomic_json(artifacts/'independent_cache.json', meta)
    return artifacts


def _copy_inputs(source, destination, *, features):
    import shutil
    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    def copy(src, dest):
        if dest.exists():
            if digest(src) != digest(dest):
                raise ValueError('Existing exported cache differs: '+str(dest))
        else:
            shutil.copyfile(src, dest)
    for name in ('inputs_meta.json', 'split.npy'):
        copy(source/name, destination/name)
    for stage in ('train', 'official'):
        target = destination/stage
        target.mkdir(exist_ok=True)
        names = ['manifest.json', 'dataset.npz', 'embedding.npy', 'vocab.npy', 'pooled.npy', 'pooled.json']
        if features:
            names += ['efficientnet_global.npy', 'efficientnet_spatial.npy', 'efficientnet.json']
        if stage == 'official':
            names.append('inputs.jsonl')
        for name in names:
            copy(source/stage/name, target/name)


def export_cache(source, destination):
    """Export reusable data only, excluding raw downloads and merged VLM weights."""
    import shutil
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        return find_cache(destination)
    _copy_inputs(source, destination, features=True)
    # Completion marker is copied last, after every payload has reached output.
    shutil.copyfile(source/'independent_cache.json', destination/'independent_cache.json')
    return find_cache(destination)


def prepare_official(work, cache, trained, projected='', attention='', base='', prepared=''):
    """Refresh machine-local VLM paths; confirm equality with cached official inputs."""
    from internvl_router_crb.data import prepare_test
    work, cache, trained = Path(work), Path(cache), Path(trained)
    work.mkdir(parents=True, exist_ok=True)
    if digest(cache/'inputs_meta.json') != digest(trained/'inputs_meta.json'):
        raise ValueError('Training text/NLL metadata differs from cache')
    reader = prepare_test(work, trained, projected, attention, base, prepared)
    for name in ('manifest.json', 'pooled.npy', 'pooled.json', 'inputs.jsonl'):
        if digest(work/name) != digest(cache/'official'/name):
            raise ValueError('Official inputs differ from the feature extraction stage: '+name)
    return reader
