"""Parent-process preparation: verified inputs -> labels, split, question tokens, embedding subset, pooled features.

Everything expensive is receipt-backed so a rerun in the same session returns immediately."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from .config import (ARCH, CAMERA_KEYS, DEFAULTS, EMBEDDING_KEY, EMBEDDING_SHAPE, K_VALUES, LOSSES, RECIPE, SCHEMA, SPLIT,
                     TEST_COUNT, VISUAL_TOKENS, cells_per_camera, validate_bench_batch, validate_pool, validate_recipe,
                     validate_tau, validate_threshold)
from . import data as dataset_io
from . import labels as label_io
from . import split as split_io
from .pooled import build_pooled, verify_pooled
from .state import execution_identity, read_run


def resolve_mode(output, mode):
    if mode not in ('auto', 'measure', 'resume', 'report'):
        raise ValueError('Unknown RUN_MODE')
    exists = (Path(output) / 'run.json').exists()
    if mode == 'measure' and exists:
        raise FileExistsError('Run exists; use auto/resume or a new OUTPUT')
    if mode in ('resume', 'report') and not exists:
        raise FileNotFoundError('No run exists in OUTPUT')
    return 'resume' if exists else 'measure'


def resolve_train_file(prepared_input=''):
    from internvl_lora.sources import PREPARED_HASHES
    if prepared_input:
        found = list(Path(prepared_input).rglob('train.jsonl')) if Path(prepared_input).is_dir() else [Path(prepared_input)]
        if len(found) != 1:
            raise ValueError('PREPARED_INPUT must contain exactly one train.jsonl')
        path = found[0]
    else:
        from huggingface_hub import hf_hub_download
        from internvl_benchmark.artifacts import PREPARED_ID, PREPARED_REVISION
        path = Path(hf_hub_download(PREPARED_ID, 'train.jsonl', repo_type='dataset', revision=PREPARED_REVISION))
    if digest(path, progress=True) != PREPARED_HASHES['train']:
        raise ValueError('train.jsonl differs from the pinned prepared data')
    return path.resolve()


def check_label_source(manifest, measurement):
    """The NLL table must have been measured on the same base + adapter that will be benchmarked."""
    policy = manifest['policy']['model']
    if policy['base'] != measurement['model']['base']:
        raise ValueError('router_nll was measured on another base model than the Sum24 export')
    if policy['adapter'] != measurement['model']['adapter']:
        raise ValueError('router_nll was measured with another LoRA adapter than the Sum24 export')


def question_rows(questions, model_dir, *, chunk=1000):
    """unique question text -> (prompt_length, native question token ids), via native + fast tokenizer parity."""
    from tqdm.auto import tqdm
    from transformers import AutoTokenizer
    from internvl_benchmark.inputs import conversation_factory, render_prompt
    from internvl_online_pruning.artifacts import add_question_positions
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, use_fast=False, local_files_only=True)
    for token, expected in (('<IMG_CONTEXT>', 92546), ('<|im_end|>', 92542), ('</s>', 2)):
        if tokenizer.convert_tokens_to_ids(token) != expected:
            raise ValueError('Native tokenizer special IDs changed')
    factory = conversation_factory(model_dir)
    result = {}
    for start in range(0, len(questions), chunk):
        rows = []
        for q in tqdm(questions[start:start + chunk], desc=f'Native prompts {start}/{len(questions)}', unit='question', leave=False):
            ids = list(map(int, tokenizer(render_prompt(q, factory), add_special_tokens=True, truncation=False)['input_ids']))
            positions = [j for j, v in enumerate(ids) if v == 92546]
            if len(positions) != VISUAL_TOKENS or positions[-1] == len(ids) - 1:
                raise ValueError('Native image/query positions invalid')
            rows.append(dict(question=q, input_ids=ids, image_positions=positions))
        for row in add_question_positions(rows, model_dir):
            result[row['question']] = (len(row['input_ids']), [row['input_ids'][p] for p in row['question_positions']])
    return result


def test_question_rows(rows, model_dir):
    """Same reduction for the already tokenized official test rows (one pass per distinct question)."""
    from internvl_online_pruning.artifacts import add_question_positions
    first = {}
    for row in rows:
        first.setdefault(row['question'], row)
    out = {}
    for row in add_question_positions(list(first.values()), model_dir):
        out[row['question']] = (len(row['input_ids']), [row['input_ids'][p] for p in row['question_positions']])
    return out


def extract_embedding(model_dir, token_ids, *, key=EMBEDDING_KEY, shape=EMBEDDING_SHAPE):
    """Rows of the frozen InternLM2 embedding table for the used vocabulary (LoRA never adapts it)."""
    from safetensors import safe_open
    path = Path(model_dir) / 'model.safetensors'
    with safe_open(str(path), framework='pt', device='cpu') as handle:
        if key not in handle.keys():
            raise ValueError(f'{key} not found in {path}; the embedding key must be confirmed before training')
        table = handle.get_tensor(key)
    if tuple(table.shape) != tuple(shape) or str(table.dtype) != 'torch.float16':
        raise ValueError('Unexpected embedding geometry/dtype')
    vocab = np.array(sorted(set(token_ids)), dtype=np.int32)
    if vocab.min() < 0 or vocab.max() >= shape[0]:
        raise ValueError('Question token outside the vocabulary')
    full = hashlib.sha256(table.numpy().tobytes()).hexdigest()
    import torch
    return table[torch.from_numpy(vocab.astype(np.int64))].numpy(), vocab, full


def build_arrays(records, classes, delta, split, qinfo, test_rows, test_info, frame_row, test_frame_row, qtypes):
    """Pure-numpy assembly of the training/eval arrays (local token ids are filled in by `localize`)."""
    prompt = np.array([qinfo[r['question']][0] for r in records], dtype=np.int32)
    q_offsets, q_tokens = dataset_io.pack_ragged([qinfo[r['question']][1] for r in records])
    t_prompt = np.array([test_info[r['question']][0] for r in test_rows], dtype=np.int32)
    t_offsets, t_tokens = dataset_io.pack_ragged([test_info[r['question']][1] for r in test_rows])
    return dict(cls=np.asarray(classes, dtype=np.int8), delta=np.asarray(delta, dtype=np.float64), split=np.asarray(split, dtype=np.int8),
                qtype=np.array([qtypes.index(r['qtype']) for r in records], dtype=np.int8), prompt_length=prompt,
                q_offsets=q_offsets, q_tokens=q_tokens, frame_row=np.asarray(frame_row, dtype=np.int32),
                test_prompt_length=t_prompt, test_q_offsets=t_offsets, test_q_tokens=t_tokens,
                test_frame_row=np.asarray(test_frame_row, dtype=np.int32))


def localize(arrays, vocab):
    """Replace global token ids by their row in the embedding subset."""
    for key in ('q_tokens', 'test_q_tokens'):
        local = np.searchsorted(vocab, arrays[key])
        if (vocab[local] != arrays[key]).any():
            raise ValueError('Token missing from embedding subset')
        arrays[key] = local.astype(np.int32)
    return arrays


def prepare(output, *, router_nll, prompt_attention_input, projected_cache_input='', merged_model_input='', base_input='',
            prepared_input='', tau=DEFAULTS['tau'], pool=DEFAULTS['pool'], decode_threshold=DEFAULTS['decode_threshold'],
            recipe=None, split=None, bench_batch=DEFAULTS['bench_batch'], mode='auto', source_identity=None,
            accept_cache_difference=False, test_cache_input=''):
    """Validate every artifact once, then write dataset/pooled/run receipts. Order: cache fail-fast before any heavy work."""
    from tqdm.auto import tqdm
    tau, pool, decode_threshold = validate_tau(tau), validate_pool(pool), validate_threshold(decode_threshold)
    recipe = validate_recipe(dict(RECIPE, **(recipe or {})))
    bench_batch = validate_bench_batch(bench_batch)
    split_policy = dict(SPLIT, **(split or {}))
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    resolved = resolve_mode(root, mode)
    from .stage import ensure_idle
    ensure_idle(root)
    policy = dict(tau=tau, pool=pool, cells=cells_per_camera(pool), decode_threshold=decode_threshold, recipe=recipe,
                  split=dict(split_policy, fractions=list(split_policy['fractions'])), bench_batch=bench_batch,
                  test_count=TEST_COUNT, arch=ARCH, k_values=list(K_VALUES), accept_cache_difference=bool(accept_cache_difference))
    old = None
    if resolved == 'resume':
        old = read_run(root)
        if old['policy'] != policy:
            raise ValueError('Run options changed; choose a new OUTPUT')
        if mode == 'report':
            return root / 'run.json'
        execution = read_json(root / 'execution.json')
        requests = dict(router_nll=str(router_nll), prompt_attention_input=str(prompt_attention_input),
                        projected_cache_input=str(projected_cache_input), merged_model_input=str(merged_model_input),
                        base_input=str(base_input), prepared_input=str(prepared_input), test_cache_input=str(test_cache_input))
        if execution.get('requests') == requests and execution.get('signatures') == _signatures(execution):
            return root / 'run.json'

    # 1. Sum24 ranking input (also provides the producer measurement every other identity is checked against).
    from internvl_sum24.data import SumReader, prepare_prompt
    prepare_prompt(prompt_attention_input, root / 'prompt', mode='auto')
    reader = SumReader(root / 'prompt')
    measurement = reader.metadata['measurement']

    # 2. Fail fast: the all-splits cache must be the cache that produced the export (receipt-backed so retries do not re-read ~48 GB).
    cache, cache_note = _checked_caches(root, projected_cache_input, test_cache_input, measurement, accept_cache_difference)
    from internvl_analysis.cache import cache_identity

    # 3. Labels.
    router_path = Path(router_nll)
    manifest = read_json(router_path.parent / 'manifest.json')
    check_label_source(manifest, measurement)
    table = label_io.read_table(router_path)
    records = table['records']
    delta = label_io.delta_matrix(records)
    classes = label_io.first_pass_labels(delta, tau)

    # 4. Prepared train rows (join) and the test inputs.
    train_file = resolve_train_file(prepared_input)
    train_rows = read_jsonl(train_file)
    prepared_index, duplicates = label_io.attach_prepared(records, train_rows)
    del train_rows
    from internvl_topk_benchmark.runtime import _model_for_export
    from internvl_analysis.inputs import prepare_test_inputs
    artifact, artifacts = _model_for_export(reader, root, merged_model_input, base_input, prepared_input)
    test_rows = prepare_test_inputs(artifacts, cache)
    align_export_rows(test_rows, reader.samples, same_cache=cache_note['mounted'] == cache_note['export'])
    model_dir = artifact['path']

    # 5. Split + gap report against the official test.
    chosen = split_io.make_split(records, classes, **{k: split_policy[k] for k in ('fractions', 'chunk_frames', 'embargo', 'seed')})
    split_report = split_io.split_report(records, classes, chosen)
    frames = chosen['frames']
    train_frames = [(f['log'], f['timestamp']) for f, s in zip(frames, chosen['frame_split']) if s == 0]
    gaps = {}
    for name, index in (('val', 1), ('test', 2)):
        gaps[name] = split_io.gap_summary(split_io.nearest_gap_seconds([(f['log'], f['timestamp']) for f, s in zip(frames, chosen['frame_split']) if s == index], train_frames))
    seen_test, official_frames = set(), []
    for row in test_rows:
        if row['feature_key'] not in seen_test:
            seen_test.add(row['feature_key'])
            log, stamp = label_io._front_info(row['camera_paths']['Front'])
            official_frames.append((log, stamp))
    gaps['official_test'] = split_io.gap_summary(split_io.nearest_gap_seconds(official_frames, train_frames))

    # 6. Question tokens and the embedding subset.
    unique_train = sorted({r['question'] for r in records})
    qinfo = question_rows(unique_train, model_dir)
    test_info = test_question_rows(test_rows, model_dir)
    token_ids = {t for _, ids in list(qinfo.values()) + list(test_info.values()) for t in ids}
    embedding, vocab, embedding_sha = extract_embedding(model_dir, token_ids)

    # 7. Pooled features for router frames (3,673) and the 189 official test frames, from the same cache.
    router_keys = [f['key'] for f in frames]
    test_keys, test_feature = [], {}
    for row in test_rows:
        if row['feature_key'] not in test_feature:
            test_feature[row['feature_key']] = row['feature_index']
            test_keys.append(row['feature_key'])
    if set(router_keys) & set(test_keys):
        raise ValueError('Router frames overlap the official test frames')
    all_keys = router_keys + test_keys
    feature_indices = [cache['index'][k] for k in all_keys]
    from internvl_benchmark.cache import CacheReader
    cache_reader = CacheReader(cache)
    with tqdm(total=len(all_keys), desc='Pool projected features', unit='frame') as bar:
        pooled = build_pooled(root / 'prepared', cache_reader, feature_indices, all_keys, pool, progress=lambda n: bar.update(n - bar.n))
    verify_pooled(root / 'prepared', expected_pool=pool)
    frame_position = {k: i for i, k in enumerate(all_keys)}

    # 8. Dataset.
    frame_row = [frame_position[r['frame_key']] for r in records]
    test_frame_row = [frame_position[row['feature_key']] for row in test_rows]
    arrays = build_arrays(records, classes, delta, chosen['row_split'], qinfo, test_rows, test_info, frame_row, test_frame_row, chosen['qtypes'])
    arrays = localize(arrays, vocab)
    max_question = int(max(np.diff(arrays['q_offsets']).max(), np.diff(arrays['test_q_offsets']).max()))
    meta = dict(schema=SCHEMA, tau=tau, pool=pool, cells=cells_per_camera(pool), max_question=max_question, qtypes=chosen['qtypes'],
                rows=len(records), test_rows=len(test_rows), frames=len(all_keys), router_frames=len(router_keys),
                router_nll_sha256=table['sha256'], router_manifest_policy=manifest['policy'], split_policy=chosen['policy'],
                split_identity=split_io.split_identity(chosen, records), embedding_source_sha256=embedding_sha,
                cache=cache_identity(cache), pooled_identity=pooled['identity']['source_fingerprint'],
                train_file_sha256=digest(train_file), duplicates=duplicates)
    dataset_manifest = dataset_io.save_dataset(root / 'prepared', arrays, embedding, vocab, meta)

    # 9. Reports, run identity, inputs.
    q_lengths = np.diff(arrays['q_offsets'])
    t_lengths = np.diff(arrays['test_q_offsets'])
    report = dict(labels=dict(tau=tau, histogram=np.bincount(classes, minlength=len(K_VALUES)).tolist(),
                              failures=float(label_io.failure_mask(delta, tau).mean()),
                              oracle_mean_k=float(label_io.k_of(classes).mean())),
                  split=split_report, gaps=gaps, duplicate_router_rows=duplicates,
                  questions=dict(unique_train=len(unique_train), unique_test=len(test_info), max_tokens=max_question,
                                 train_p50_p99=np.percentile(q_lengths, [50, 99]).tolist(),
                                 test_p50_p99=np.percentile(t_lengths, [50, 99]).tolist(), vocab=len(vocab)),
                  cells=meta['cells'], cache_identity_check=cache_note, parameters_note='see training logs')
    atomic_json(root / 'prepare_report.json', report)
    atomic_jsonl(root / 'inputs.jsonl', test_rows)
    execution_ids = {s: execution_identity(s) for s in ('train', 'benchmark')}
    dataset_id = identity(dataset_manifest)
    shared = dict(dataset=dataset_id, policy=policy)
    run = dict(schema=SCHEMA, policy=policy, source=dict(measurement=measurement, prompt=reader.manifest['fingerprint'],
                                                          router_nll=table['sha256'], cache=cache_identity(cache), export_cache=measurement['cache'],
                                                          cache_byte_compared=cache_note['byte_compared']),
               execution=execution_ids,
               identities=dict(dataset=dataset_id,
                               train={l: identity(dict(shared, loss=l, execution=execution_ids['train'])) for l in LOSSES},
                               benchmark={l: identity(dict(shared, config=l, prompt=reader.manifest['fingerprint'], source=measurement,
                                                           bench_batch=bench_batch, execution=execution_ids['benchmark'],
                                                           selection='stable_global_prefix_v1')) for l in LOSSES}),
               files={'inputs.jsonl': digest(root / 'inputs.jsonl')})
    run['fingerprint'] = identity(run)
    if old is not None and old != run:
        raise ValueError('Run semantic identity changed (inputs or code differ); choose a new OUTPUT')
    atomic_json(root / 'run.json', run)
    requests = dict(router_nll=str(router_nll), prompt_attention_input=str(prompt_attention_input),
                    projected_cache_input=str(projected_cache_input), merged_model_input=str(merged_model_input),
                    base_input=str(base_input), prepared_input=str(prepared_input), test_cache_input=str(test_cache_input))
    execution = dict(model_dir=model_dir, cache_receipt=cache, requests=requests, dataset_identity=dataset_id,
                     train_file=str(train_file), test_file=artifacts['prepared_file'])
    execution['signatures'] = _signatures(execution)
    atomic_json(root / 'execution.json', execution)
    atomic_json(root / 'provenance.json', dict(source=source_identity or {}, prompt_manifest=reader.manifest, created=time.time()))
    return root / 'run.json'


def align_export_rows(test_rows, samples, *, same_cache):
    """Check our official-test rows against the export's samples with the existing `align_rows` (every field).

    The export stores `feature_index` as a position in the cache it was measured on. When the mounted cache is another artifact
    (the all-splits cache) that position legitimately differs while `feature_key` (hash of the six camera paths) must still be
    equal, so only `feature_index` is taken from the export for the comparison; our rows keep the mounted cache's index."""
    from internvl_topk_benchmark.data import align_rows
    if len(test_rows) != len(samples):
        raise ValueError('Export sample count differs')
    expected = list(test_rows) if same_cache else [dict(row, feature_index=saved.get('feature_index')) for row, saved in zip(test_rows, samples)]
    try:
        return align_rows(expected, samples)
    except ValueError as error:
        for row, saved in zip(expected, samples):
            differing = sorted(k for k in set(row) | set(saved) if row.get(k) != saved.get(k))
            if differing:
                raise ValueError(f'{error}; differing fields: {differing}') from error
        raise


def _checked_caches(root, projected_cache_input, test_cache_input, measurement, accept_cache_difference):
    """Validate the all-splits cache once and compare it with the exported test-only cache. Passed results are stored in
    OUTPUT/cache_check.json and reused while the request and every cache file's size/mtime are unchanged."""
    from internvl_analysis.cache import cache_identity, validate_analysis_cache
    from internvl_analysis.runtime import find_cache
    from internvl_benchmark.cache import _signature
    request = dict(projected=str(projected_cache_input), test=str(test_cache_input), export=measurement['cache'],
                   model=measurement['model']['base'], accept=bool(accept_cache_difference))
    saved = Path(root) / 'cache_check.json'

    def unchanged(receipt):
        return all(_signature(Path(receipt['path']) / name) == sig for name, sig in receipt['signatures'].items())

    if saved.exists():
        old = read_json(saved)
        if old['request'] == request and unchanged(old['cache']) and (old['test'] is None or unchanged(old['test'])):
            return old['cache'], old['note']
    cache = validate_analysis_cache(find_cache(projected_cache_input), model_identity=measurement['model']['base'])
    if cache['manifest'].get('schema') != 'internvl-lora-all-splits-v1':
        raise ValueError('The all-splits projected cache is required (it also holds the 189 test frames)')
    test_cache = None
    cache_note = dict(export=measurement['cache'], mounted=cache_identity(cache), byte_compared=cache_identity(cache) == measurement['cache'],
                      model_checked=True)
    if not cache_note['byte_compared'] and test_cache_input:
        # The export was measured on the test-only cache: prove that cache is the exported one, then compare its frames with ours.
        from .cachecheck import compare_test_frames
        test_cache = validate_analysis_cache(find_cache(test_cache_input), model_identity=measurement['model']['base'])
        if cache_identity(test_cache) != measurement['cache']:
            raise ValueError('TEST_CACHE_INPUT is not the cache the Sum24 export was measured on (' + str(measurement['cache']) + ')')
        comparison = compare_test_frames(test_cache, cache)
        cache_note.update(test_cache_compared=comparison, byte_compared=comparison['differing'] == 0)
        if comparison['differing']:
            print('Test frames differ between the caches:', comparison)
    if not cache_note['byte_compared'] and not accept_cache_difference:
        raise ValueError('The Sum24 export was measured on another projected cache (' + str(measurement['cache']) +
                         ') than the one mounted (' + str(cache_identity(cache)) + '). Mount the matching cache (TEST_CACHE_INPUT compares '
                         'the frames), or pass accept_cache_difference=True to accept the same-model all-splits cache (recorded in the run); no check was relaxed.')
    atomic_json(saved, dict(request=request, cache=cache, test=test_cache, note=cache_note))
    return cache, cache_note


def _signatures(execution):
    cache = Path(execution['cache_receipt']['path'])
    model = Path(execution['model_dir'])
    files = read_json(model / 'manifest.json')['files']
    names = [cache / n for n in ('manifest.json', 'index.json', 'projected.npy')] + [model / 'manifest.json'] + [model / n for n in files]
    return {str(p.resolve()): [p.stat().st_size, p.stat().st_mtime_ns] for p in names}
