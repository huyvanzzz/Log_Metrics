"""Use last-prompt Layer 17 as token importance and Generation NLL as supervision."""
from pathlib import Path

import numpy as np
from internvl_benchmark.store import atomic_json, digest, read_json, read_jsonl
from internvl_router_crb.data import discover, train_inputs, prepare_train, prepare_test
from internvl_router_crb.reference import SPLIT
from internvl_router_attention_ablation.data import ATT_SHA, SAMPLES_SHA
from .features import extract


def restore_features(root, output):
    """Reuse a verified cache from an earlier run of this spatial notebook."""
    from internvl_router.data import load_dataset
    from internvl_router.pooled import verify_pooled
    from internvl_router_crb.data import CACHE_ID, NLL_SHA
    root = Path(root)
    if read_json(root/'version.json') != read_json(output/'version.json'):
        raise ValueError('Feature cache and experiment versions differ')
    audit = read_json(root/'audit.json')
    signature = audit['attention_sha256']
    if (audit['nll'] != NLL_SHA or audit['cache'] != CACHE_ID or audit['layer'] != 17
            or not np.array_equal(np.load(root/'split.npy'), SPLIT)):
        raise ValueError('Feature provenance differs from Layer-17 Generation NLL')
    arrays = load_dataset(root)['arrays']
    verify_pooled(root, expected_pool=4)
    receipt = read_json(root/'spatial.json')
    if (audit['features'] != receipt or receipt['identity']['inputs'] != digest(root/'manifest.json')
            or receipt['identity']['scores'] != signature or receipt['sha'] != digest(root/'spatial.npy')
            or not np.array_equal(arrays['split'], SPLIT)):
        raise ValueError('Spatial feature checksum or row alignment mismatch')
    np.save(output/'split.npy', SPLIT)
    atomic_json(output/'inputs_meta.json', read_json(root/'inputs_meta.json'))
    atomic_json(output/'audit.json', audit)
    return root


def layer17_export(path, records, policy):
    """Use the same train export and QA identity checks as the attention ablations."""
    path = Path(path)
    if path.is_dir():
        path = path/'attention.npy'
    manifest = read_json(path.with_name('manifest.json'))
    meta = read_json(path.with_name('metadata.json'))
    samples_path = path.with_name('samples.jsonl')
    if (manifest.get('schema') != 'internvl-router-attn-v1' or not manifest.get('complete')
            or meta['layer'] != 17 or meta['source']['model'] != policy['model']
            or meta['source']['label_manifest_cache_id'] != policy['cache_id']
            or digest(path) != ATT_SHA or digest(samples_path) != SAMPLES_SHA):
        raise ValueError('Expected the Layer-17 training export used by the attention ablations')
    samples = read_jsonl(samples_path)
    for i, (row, sample) in enumerate(zip(records, samples, strict=True)):
        if (sample['eval_id'], sample['sample_id'], sample['feature_key']) != (i, f'router-{i:05d}', row['frame_key']):
            raise ValueError(f'Layer-17 attention and NLL disagree at QA {i}')
    values = np.load(path, mmap_mode='r', allow_pickle=False)
    if values.shape != (len(records), 1536) or values.dtype != np.float32:
        raise ValueError('Expected FP32 attention with 1536 scores per QA')
    return values, np.array([r['prompt_length'] for r in samples])


def find_attention(explicit, root=Path('/kaggle/input')):
    if explicit:
        return Path(explicit)
    for file in root.rglob('attention.npy'):
        manifest = file.with_name('manifest.json')
        if manifest.exists() and read_json(manifest).get('schema') == 'internvl-router-attn-v1':
            return file
    return None


ALPHA07_DATASET = 'alpha07-router-cache-layer17'


def find_layer17_target(explicit, policy, root=Path('/kaggle/input')):
    """Prefer the merged alpha07 cache over auxiliary training attention exports."""
    if explicit:
        location = Path(explicit)
        if location.name == 'targets.npy':
            location = location.parent
        if (location/'targets.npy').is_file():
            return location
        search = location
    else:
        search = root
    candidates = []
    for f in search.rglob('targets.npy'):
        manifest = f.with_name('manifest.json')
        if not manifest.exists():
            continue
        meta = read_json(manifest)
        spec = meta.get('policy', {})
        if ('shard_id' in spec or spec.get('layers') != [17]
                or spec.get('subset_id') != policy['subset_id']
                or spec.get('schema') != policy['target_schema']):
            continue
        priority = (ALPHA07_DATASET not in f.parts, meta.get('targets_sha256') != policy['targets_sha256'])
        candidates.append((priority, f.parent))
    if not candidates:
        if explicit or any(root.rglob(ALPHA07_DATASET)):
            raise ValueError('Attach merged alpha07 Layer-17 targets.npy with manifest.json and samples.jsonl')
        return None
    preferred = min(priority for priority, _ in candidates)
    matches = [p for priority, p in candidates if priority == preferred]
    if len(matches) > 1:
        raise ValueError(f'Multiple matching Layer-17 target folders: {matches}. Set TARGET_INPUT.')
    return matches[0]


def ranking(path, policy, root, work, cache, base):
    """Read the attached QA scores or compute them on a frozen model if no cache is available."""
    import router_kaggle as rk
    rows, _, subset = rk.read_subset(path, 'main')
    if subset != policy['subset_id']:
        raise ValueError('Generation policy or QA order differs from pinned measurement')
    provenance = {k: policy[k] for k in ('subset_id', 'cache_id', 'model', 'dependency_revision')}
    if rk.cache_id(cache) != policy['cache_id']:
        raise ValueError('Incompatible projected cache')
    if root is not None:
        print('Using cached Layer-17 importance scores:', root/'targets.npy')
        values = rk.open_target(root, rows, provenance)
    else:
        print('No attached original targets. Recomputing frozen last-prompt attention at layer 17.')
        base_dir, _ = rk.get_base(base)
        merged = work/'merged'
        if read_json(merged/'manifest.json')['identity'] != policy['model']:
            raise ValueError('Recomputation needs the original merged model')
        values = rk.run_parallel('target', rows, cache, base_dir, merged, work/'attention',
                                 provenance, rk.gpu_devices('auto'), options=dict(batch_size=8))
        root = work/'attention'/rk.TARGET_DIRECTORY
    return values, read_json(root/'manifest.json')['targets_sha256']


def training_inputs(work, output, nll, projected, base, attention='', target=''):
    from internvl_analysis.cache import validate_analysis_cache
    from internvl_analysis.runtime import find_cache
    path = discover(nll, 'router_nll.json', 'reference_source', 'full_generation')
    records, policy = train_inputs(path, SPLIT)
    if attention and target:
        raise ValueError('Use TARGET_INPUT for targets.npy or TRAIN_ATTENTION for attention.npy')
    directory = None if attention else find_layer17_target(target, policy)
    attached = find_attention(attention) if directory is None else None
    if attached:
        scores, lengths = layer17_export(attached, records, policy)
        signature = ATT_SHA
        print('Using train Layer-17 attention:', attached)
    del records
    prepare_train(work, output, SPLIT, path, projected, base)
    cache = validate_analysis_cache(find_cache(projected), model_identity=policy['model']['base'])
    if attached:
        with np.load(work/'dataset.npz') as arrays:
            if not np.array_equal(lengths, arrays['prompt_length']):
                raise ValueError('Question prompt lengths differ from the Layer-17 export')
    else:
        scores, signature = ranking(path, policy, directory, work, cache, base)
    source = 'attention.npy' if attached else ('targets.npy' if directory else 'recomputed')
    exact = signature == policy['targets_sha256']
    print('Using frozen Layer-17 scores for global Top-K and existing Generation NLL labels.')
    if not exact:
        print('Separate Layer-17 export. Token selections may differ near K. See audit.json.')
    extract(work, cache, scores, signature)
    atomic_json(output/'audit.json', dict(nll=read_json(path.with_name('export.json'))['sha256'],
                layer=17, score_source=source, attention_sha256=signature, nll_attention_sha256=policy['targets_sha256'],
                exact_file_match=exact, subset=policy['subset_id'], cache=policy['cache_id'],
                split=np.bincount(SPLIT).tolist(), features=read_json(work/'spatial.json')))


def official_inputs(work, trained, projected, prompt, base, prepared, merged):
    reader = prepare_test(work, trained, projected, prompt, base, prepared, merged)
    cache = read_json(work/'execution.json')['cache']
    extract(work, cache, reader.array, reader.manifest['fingerprint'])
    return reader
