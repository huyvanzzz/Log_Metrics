from pathlib import Path
import numpy as np
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from internvl_benchmark.cache import CacheReader
from internvl_router import labels, prepare, data
from internvl_router.pooled import build_pooled, verify_pooled
import re

NLL_SHA = 'ee21f865a0313a50782a46037c6b001364a29c25eca60f250a6f48d40493ca5a'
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


def train_inputs(nll, split):
    nll = discover(nll, 'router_nll.json', 'reference_source', 'full_generation')
    policy = read_json(nll.with_name('manifest.json'))['policy']
    if (policy.get('reference_source') != 'full_generation' or policy['target_layers'] != [17]
            or policy['cache_id'] != CACHE_ID or read_json(nll.with_name('export.json'))['sha256'] != NLL_SHA):
        raise ValueError('Attach the original Generation layer-17 NLL including export.json')
    records = labels.read_table(nll, expected_sha=NLL_SHA)['records']
    if len(records) != len(split) or np.bincount(split).tolist() != [27313, 3412, 3413]:
        raise ValueError('Expected the original 34,138-question frame split')
    frames = {}
    for i, row in enumerate(records):
        if frames.setdefault(row['frame_key'], split[i]) != split[i]:
            raise ValueError('Frame leakage across splits')
    return records, policy


def check_cache(cache):
    names = ('model_identity', 'shape', 'camera_order', 'index_sha256', 'payload_sha256')
    if identity({k: cache['manifest'][k] for k in names}) != CACHE_ID:
        raise ValueError('Expected the original all-splits projected cache')


def save_inputs(work, rows, qinfo, cache, model, **extra):
    keys = list(dict.fromkeys(r['feature_key'] for r in rows))
    index = {key: i for i, key in enumerate(keys)}
    offsets, ids = data.pack_ragged([qinfo[r['question']][1] for r in rows])
    if np.diff(offsets).max() > MAX_Q or np.diff(offsets).min() <= 0:
        raise ValueError('Unexpected question lengths')
    emb, vocab, sha = prepare.extract_embedding(model, np.unique(ids))
    arrays = dict(q_offsets=offsets, q_tokens=np.searchsorted(vocab, ids).astype(np.int32),
                  prompt_length=np.array([qinfo[r['question']][0] for r in rows]),
                  frame_row=np.array([index[r['feature_key']] for r in rows]),
                  **extra)
    build_pooled(work, CacheReader(cache), [cache['index'][k] for k in keys], keys, 4)
    verify_pooled(work, expected_pool=4)
    data.save_dataset(work, arrays, emb, vocab, dict(cells=16, max_question=MAX_Q, embedding_sha=sha))
    print(len(keys), 'frames,', len(rows), 'questions')
    return sha


def prepare_train(work, output, split, nll='', projected='', base=''):
    from huggingface_hub import snapshot_download
    from internvl_analysis.checkpoint import prepare_model
    from internvl_analysis.cache import validate_analysis_cache
    from internvl_analysis.runtime import find_cache
    records, policy = train_inputs(nll, split)
    model = policy['model']
    cache = validate_analysis_cache(find_cache(projected), model_identity=model['base'])
    check_cache(cache)
    base = base or snapshot_download(model['base']['model_id'], revision=model['base']['revision'],
                                    allow_patterns=['*.json','*.py','*.safetensors','*.model','*.txt','*.tiktoken'])
    merged = prepare_model(base, model['adapter']['repo'], model['adapter']['revision'], work/'merged')
    if any(merged['identity'][k] != model[k] for k in ('base','adapter')):
        raise ValueError('Wrong model')
    qinfo = prepare.question_rows(sorted({r['question'] for r in records}), merged['path'])
    for record in records:
        record['feature_key'] = record['frame_key']
    questions = [r['question'] for r in records]
    templates = [re.sub(r'<[^>]+>', '<object>', q).strip().lower() for q in questions]
    sha = save_inputs(work, records, qinfo, cache, merged['path'],
                      question_id=np.unique(questions, return_inverse=True)[1],
                      template_id=np.unique(templates, return_inverse=True)[1],
                      log_id=np.unique([r['log'] for r in records], return_inverse=True)[1],
                      split=split, delta=labels.delta_matrix(records))
    np.save(output/'split.npy', split)
    atomic_json(output/'inputs_meta.json', dict(embedding=sha, pool=4, nll=NLL_SHA,
                split=digest(output/'split.npy')))
    print('Train / validation / internal test', np.bincount(split))


def prepare_test(work, trained, projected='', attention='', base='', prepared='', merged=''):
    from internvl_router.layer17_prompt import Layer17Reader, prepare_prompt
    from internvl_topk_benchmark.data import find_export
    from internvl_topk_benchmark.runtime import _model_for_export
    from internvl_analysis.inputs import prepare_test_inputs
    from internvl_analysis.cache import cache_identity
    from .reference import REFERENCE
    meta = read_json(trained/'inputs_meta.json')
    if meta['pool'] != 4 or meta['nll'] != NLL_SHA:
        raise ValueError('Incompatible training output')
    prepare_prompt(str(find_export(attention)), work/'prompt')
    reader = Layer17Reader(work/'prompt')
    cache, note = prepare._checked_caches(work, projected, '', reader.metadata['measurement'], True)
    check_cache(cache)
    if reader.manifest['fingerprint'] != REFERENCE['prompt'] or cache_identity(cache) != REFERENCE['cache']:
        raise ValueError('Wrong official attention or cache')
    model, artifacts = _model_for_export(reader, work, merged, base, prepared)
    rows = prepare_test_inputs(artifacts, cache)
    prepare.align_export_rows(rows, reader.samples, same_cache=note['mounted'] == note['export'])
    atomic_jsonl(work/'inputs.jsonl', rows)
    if len(rows) != 16817 or digest(work/'inputs.jsonl') != REFERENCE['inputs']:
        raise ValueError('Official test order differs from the four-router run')
    info = prepare.test_question_rows(rows, model['path'])
    sha = save_inputs(work, rows, info, cache, model['path'])
    if sha != meta['embedding']:
        raise ValueError('Embedding mismatch')
    atomic_json(work/'execution.json', dict(model_dir=str(model['path']), cache=cache))
    return reader
