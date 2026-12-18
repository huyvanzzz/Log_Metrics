from pathlib import Path
import numpy as np
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from internvl_benchmark.cache import CacheReader
from internvl_router import labels, prepare, data
from internvl_router.pooled import build_pooled, verify_pooled
from .features import statistics, fit_scaler, NAMES

NLL_SHA = 'ee21f865a0313a50782a46037c6b001364a29c25eca60f250a6f48d40493ca5a'
ATT_SHA = 'f4f392ae6deeb210a8f87cd4f998335168753b5ea04734a90be729fd4577835e'
SAMPLES_SHA = '420370b563e9a8c198efb62650a2f4f818c6dc87663dffb4addf6457bd62a9ac'
CACHE_ID = 'cef218ab9d8759ff1a3abf76631eed9b263c53fe702712f7f6d87c6fe0b640c8'
MAX_Q = 119


def discover(path, filename, key, value):
    if path:
        return Path(path)
    found = []
    for f in Path('/kaggle/input').rglob(filename):
        manifest = f.with_name('manifest.json')
        if manifest.exists():
            m = read_json(manifest)
            if m.get(key, m.get('policy', {}).get(key)) == value:
                found.append(f)
    if len(found) != 1:
        raise ValueError(f'Expected one {filename} with {key}={value}, found {found}. Set its path explicitly.')
    return found[0]


def train_inputs(nll, attention, split):
    nll = discover(nll, 'router_nll.json', 'reference_source', 'full_generation')
    att = discover(attention, 'attention.npy', 'schema', 'internvl-router-attn-v1')
    policy = read_json(nll.with_name('manifest.json'))['policy']
    if (policy.get('reference_source') != 'full_generation' or policy['target_layers'] != [17]
            or policy['cache_id'] != CACHE_ID or read_json(nll.with_name('export.json'))['sha256'] != NLL_SHA):
        raise ValueError('Attach the original Generation layer-17 NLL including export.json')
    records = labels.read_table(nll, expected_sha=NLL_SHA)['records']
    manifest = read_json(att.with_name('manifest.json'))
    samples = att.with_name('samples.jsonl')
    if (not manifest['complete'] or read_json(att.with_name('metadata.json'))['layer'] != 17
            or digest(att) != ATT_SHA or digest(samples) != SAMPLES_SHA):
        raise ValueError('Wrong layer-17 training attention export')
    samples = read_jsonl(samples)
    frames = {}
    for i, (row, sample) in enumerate(zip(records, samples, strict=True)):
        if (sample['eval_id'], sample['sample_id'], sample['feature_key']) != (i, f'router-{i:05d}', row['frame_key']):
            raise ValueError(f'Attention and NLL differ at row {i}')
        if frames.setdefault(row['frame_key'], split[i]) != split[i]:
            raise ValueError('Frame leakage across splits')
    raw = np.load(att, mmap_mode='r', allow_pickle=False)
    if raw.shape != (len(records), 1536) or raw.dtype != np.float32:
        raise ValueError('Unexpected training attention shape')
    return records, policy, samples, statistics(raw)


def check_cache(cache):
    names = ('model_identity', 'shape', 'camera_order', 'index_sha256', 'payload_sha256')
    if identity({k: cache['manifest'][k] for k in names}) != CACHE_ID:
        raise ValueError('Expected the original all-splits projected cache')


def save_inputs(work, rows, qinfo, cache, model, stats, mean, std, **extra):
    keys = list(dict.fromkeys(r['feature_key'] for r in rows))
    index = {key: i for i, key in enumerate(keys)}
    offsets, ids = data.pack_ragged([qinfo[r['question']][1] for r in rows])
    if np.diff(offsets).max() > MAX_Q or np.diff(offsets).min() <= 0:
        raise ValueError('Unexpected question lengths')
    emb, vocab, sha = prepare.extract_embedding(model, np.unique(ids))
    arrays = dict(q_offsets=offsets, q_tokens=np.searchsorted(vocab, ids).astype(np.int32),
                  prompt_length=np.array([qinfo[r['question']][0] for r in rows]),
                  frame_row=np.array([index[r['feature_key']] for r in rows]),
                  stats=((stats - mean) / std).astype(np.float32), **extra)
    if not np.isfinite(arrays['stats']).all():
        raise ValueError('Feature scaling produced nonfinite values')
    build_pooled(work, CacheReader(cache), [cache['index'][k] for k in keys], keys, 2)
    verify_pooled(work, expected_pool=2)
    data.save_dataset(work, arrays, emb, vocab, dict(cells=64, max_question=MAX_Q, embedding_sha=sha))
    print(len(keys), 'frames,', len(rows), 'questions')
    return sha


def prepare_train(work, output, split, nll='', attention='', projected='', base=''):
    from huggingface_hub import snapshot_download
    from internvl_analysis.checkpoint import prepare_model
    from internvl_analysis.cache import validate_analysis_cache
    from internvl_analysis.runtime import find_cache
    records, policy, samples, stats = train_inputs(nll, attention, split)
    model = policy['model']
    cache = validate_analysis_cache(find_cache(projected), model_identity=model['base'])
    check_cache(cache)
    base = base or snapshot_download(model['base']['model_id'], revision=model['base']['revision'],
                                    allow_patterns=['*.json','*.py','*.safetensors','*.model','*.txt','*.tiktoken'])
    merged = prepare_model(base, model['adapter']['repo'], model['adapter']['revision'], work/'merged')
    if any(merged['identity'][k] != model[k] for k in ('base','adapter')):
        raise ValueError('Wrong model')
    qinfo = prepare.question_rows(sorted({r['question'] for r in records}), merged['path'])
    for i, (record, sample) in enumerate(zip(records, samples)):
        if qinfo[record['question']][0] != sample['prompt_length']:
            raise ValueError(f'Wrong prompt length at training row {i}')
        record['feature_key'] = record['frame_key']
    mean, std = fit_scaler(stats, split)
    sha = save_inputs(work, records, qinfo, cache, merged['path'], stats, mean, std,
                      split=split, delta=labels.delta_matrix(records))
    np.save(output/'split.npy', split)
    atomic_json(output/'scaler.json', dict(names=NAMES, mean=mean.tolist(), std=std.tolist(), embedding=sha,
                nll=NLL_SHA, attention=ATT_SHA, split=digest(output/'split.npy')))
    print('Train / validation / internal test', np.bincount(split))


def prepare_test(work, trained, projected='', attention='', base='', prepared=''):
    from internvl_router.layer17_prompt import Layer17Reader, prepare_prompt
    from internvl_topk_benchmark.data import find_export
    from internvl_topk_benchmark.runtime import _model_for_export
    from internvl_analysis.inputs import prepare_test_inputs
    from internvl_analysis.cache import cache_identity
    from .reference import REFERENCE
    scaler = read_json(trained/'scaler.json')
    if scaler['names'] != NAMES or scaler['attention'] != ATT_SHA or scaler['nll'] != NLL_SHA:
        raise ValueError('Incompatible training output')
    prepare_prompt(str(find_export(attention)), work/'prompt')
    reader = Layer17Reader(work/'prompt')
    cache, note = prepare._checked_caches(work, projected, '', reader.metadata['measurement'], True)
    check_cache(cache)
    if reader.manifest['fingerprint'] != REFERENCE['prompt'] or cache_identity(cache) != REFERENCE['cache']:
        raise ValueError('Wrong official attention or cache')
    model, artifacts = _model_for_export(reader, work, '', base, prepared)
    rows = prepare_test_inputs(artifacts, cache)
    prepare.align_export_rows(rows, reader.samples, same_cache=note['mounted'] == note['export'])
    atomic_jsonl(work/'inputs.jsonl', rows)
    if len(rows) != 16817 or digest(work/'inputs.jsonl') != REFERENCE['inputs']:
        raise ValueError('Official test order differs from the four-router run')
    info = prepare.test_question_rows(rows, model['path'])
    sha = save_inputs(work, rows, info, cache, model['path'], statistics(reader.array),
                      np.array(scaler['mean']), np.array(scaler['std']))
    if sha != scaler['embedding']:
        raise ValueError('Embedding mismatch')
    atomic_json(work/'execution.json', dict(model_dir=str(model['path']), cache=cache))
    return reader
