"""Preparation for the regression router: the shared `internvl_router.prepare.prepare` with the token ranking replaced.

Everything else (cache identity check, labels, split, question tokens, embedding subset, pooled features, receipts) is the
package's own code, imported. Only the ranking source differs: layer-17 last-query attention (`layer.py`) instead of the
24-layer sum, plus a guard that the label manifest was measured with that same ranking. The function below is the original
text with exactly those changes (tests/test_router_reg_layer.py compares it with the original, so a drift is reported)."""
import hashlib  # noqa: F401  (kept so the copied body is unchanged)
import json  # noqa: F401
from pathlib import Path
import time
import numpy as np
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from internvl_router.config import (ARCH, DEFAULTS, K_VALUES, RECIPE, SCHEMA, SPLIT, TEST_COUNT, cells_per_camera, validate_bench_batch,
                                    validate_pool, validate_recipe, validate_tau, validate_threshold)
from internvl_router import data as dataset_io
from internvl_router import labels as label_io
from internvl_router import split as split_io
from internvl_router.pooled import build_pooled, verify_pooled
from internvl_router.prepare import (_checked_caches, _signatures, align_export_rows, build_arrays, check_label_source, extract_embedding,
                                     localize, question_rows, resolve_mode, resolve_train_file, test_question_rows)
from internvl_router.state import execution_identity, read_run
from .config import LOSSES
from .layer import SELECTION, LayerReader, check_label_ranking, prepare_layer_prompt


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
    from internvl_router.stage import ensure_idle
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

    # 1. Layer-17 last-query ranking input (also provides the producer measurement every other identity is checked against).
    prepare_layer_prompt(prompt_attention_input, root / 'prompt', mode='auto')
    reader = LayerReader(root / 'prompt')
    measurement = reader.metadata['measurement']

    # 2. Fail fast: the all-splits cache must be the cache that produced the export (receipt-backed so retries do not re-read ~48 GB).
    cache, cache_note = _checked_caches(root, projected_cache_input, test_cache_input, measurement, accept_cache_difference)
    from internvl_analysis.cache import cache_identity

    # 3. Labels.
    router_path = Path(router_nll)
    manifest = read_json(router_path.parent / 'manifest.json')
    check_label_source(manifest, measurement)
    check_label_ranking(manifest)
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
                                                           selection=SELECTION)) for l in LOSSES}),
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
