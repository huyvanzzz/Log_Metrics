"""Notebook-facing controller: prepare -> verify (official-test rows, GPU0) -> export (both GPUs) -> finalize -> bundle."""
import os
from pathlib import Path
import zipfile
import numpy as np
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from internvl_router import stage
from . import verify as compare_with_export
from .config import (BATCH_SIZE, LABEL_COUNT, LAYER, MAX_RELATIVE_L1, MEASUREMENT, MIN_TOP_K_OVERLAP, SCHEMA, SHARDS, TEST_COUNT, VERIFY_COUNT,
                     VERIFY_TOP_K, VISUAL_TOKENS, validate_counts)
from .state import execution_identity, read_attn_run

VERIFY_MODULE = 'internvl_router_attn.verify_worker'
EXPORT_MODULE = 'internvl_router_attn.export_worker'
RESULT = 'attention'


def _root(path):
    path = Path(path)
    return (path.parent if path.name == 'run.json' else path).resolve()


def prepare(output, *, router_nll, prompt_attention_input, projected_cache_input='', merged_model_input='', base_input='', prepared_input='',
            test_cache_input='', accept_cache_difference=True, verify_count=VERIFY_COUNT, batch_size=BATCH_SIZE, source_identity=None):
    """Validate every input once and write the run: the labelled rows, the official-test rows to re-measure and their expected
    attention. Nothing runs on a GPU. The labels must be a layer-17 last-query label set measured on the model/adapter of the export."""
    verify_count, batch_size = validate_counts(verify_count, batch_size)
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    stage.ensure_idle(root)
    if (root / 'run.json').exists():
        raise FileExistsError(f'{root} already holds a run; use run.json as RUN_CONFIG (resume) or choose a new OUTPUT')
    from internvl_analysis.cache import cache_identity
    from internvl_router import labels as label_io
    from internvl_router.prepare import _checked_caches, align_export_rows, check_label_source, question_rows
    from internvl_router_reg.layer import check_label_ranking
    from internvl_topk_benchmark.data import find_export, open_export
    from internvl_topk_benchmark.runtime import _model_for_export
    from internvl_analysis.inputs import prepare_test_inputs
    from .inputs import label_rows, verify_indices

    reader = open_export(find_export(prompt_attention_input))
    measurement = reader.metadata['measurement']
    cache, cache_note = _checked_caches(root, projected_cache_input, test_cache_input, measurement, accept_cache_difference)

    manifest = read_json(Path(router_nll).parent / 'manifest.json')
    check_label_source(manifest, measurement)
    check_label_ranking(manifest)
    table = label_io.read_table(router_nll)
    records = table['records']
    if len(records) != LABEL_COUNT:
        raise ValueError(f'Expected {LABEL_COUNT} labelled rows, found {len(records)}')

    artifact, artifacts = _model_for_export(reader, root, merged_model_input, base_input, prepared_input)
    model_dir = artifact['path']
    lengths = {q: n for q, (n, _) in question_rows(sorted({r['question'] for r in records}), model_dir).items()}
    rows = label_rows(records, cache['index'], lengths)

    test_rows = prepare_test_inputs(artifacts, cache)
    align_export_rows(test_rows, reader.samples, same_cache=cache_note['mounted'] == cache_note['export'])
    if len(test_rows) != TEST_COUNT:
        raise ValueError('Official test rows differ in number from the export')
    chosen = verify_indices(verify_count, len(test_rows))
    expected = np.ascontiguousarray(np.asarray(reader.array[chosen, LAYER, :]), dtype=np.float32)

    atomic_jsonl(root / 'rows.jsonl', rows)
    atomic_jsonl(root / 'verify_rows.jsonl', [test_rows[i] for i in chosen])
    np.save(root / 'verify_expected.npy', expected)
    files = {n: digest(root / n) for n in ('rows.jsonl', 'verify_rows.jsonl', 'verify_expected.npy')}
    run = dict(schema=SCHEMA,
               policy=dict(layer=LAYER, batch_size=batch_size, shards=SHARDS, measurement=MEASUREMENT, verify_rows=chosen,
                           label_query_ranking=manifest['policy'].get('target_schema'),
                           thresholds=dict(min_top_k_overlap=MIN_TOP_K_OVERLAP, max_relative_l1=MAX_RELATIVE_L1, top_k=VERIFY_TOP_K)),
               counts=dict(labels=len(rows), verify=len(chosen), test=len(test_rows)),
               source=dict(router_nll_sha256=table['sha256'], label_manifest_cache_id=manifest['policy'].get('cache_id'),
                           label_model=manifest['policy']['model'], cache=cache_identity(cache), export_cache=measurement['cache'],
                           cache_byte_compared=cache_note['byte_compared'], export_fingerprint=reader.manifest['fingerprint'],
                           export_attention_sha256=reader.manifest['files']['attention.npy'], model=measurement['model'],
                           code=source_identity or {}),
               execution=execution_identity(), files=files)
    run['fingerprint'] = identity(run)
    atomic_json(root / 'execution.json', dict(model_dir=model_dir, cache_receipt=cache, merged=artifact['path']))
    atomic_json(root / 'run.json', run)
    return root / 'run.json'


def _folder(root, name):
    return Path(root) / 'stages' / name


def launch_verify(path):
    root = _root(path)
    run = read_attn_run(root, check_execution=True)
    if (root / 'verify' / 'timing.json').exists():
        return dict(id=None, participants=[])
    return stage.launch(root, 'verify', run, module=VERIFY_MODULE, participants=[0])


def wait_verify(path):
    root = _root(path)
    run = read_attn_run(root)
    if not (_folder(root, 'verify') / 'active.json').exists():
        return
    stage.wait(root, 'verify', run, totals={0: run['counts']['verify']}, labels={0: 'official-test rows'},
               complete=lambda: (root / 'verify' / 'timing.json').exists())


def verify_report(path, *, min_overlap=None, max_relative_l1=None):
    """Compare the re-measured official-test rows with the export (`verify.json`). Also the timing pilot: the measured speed of one
    GPU and what it implies for the labelled rows (an extrapolation, to be replaced by the real export time)."""
    root = _root(path)
    run = read_attn_run(root)
    thresholds = run['policy']['thresholds']
    min_overlap = thresholds['min_top_k_overlap'] if min_overlap is None else min_overlap
    max_relative_l1 = thresholds['max_relative_l1'] if max_relative_l1 is None else max_relative_l1
    got = np.load(root / 'verify' / 'attention.npy', allow_pickle=False)
    expected = np.load(root / 'verify_expected.npy', allow_pickle=False)
    report = compare_with_export.compare(got, expected, k=thresholds['top_k'])
    timing = read_json(root / 'verify' / 'timing.json')
    rate = timing['rows_per_second_median']
    report.update(passed=compare_with_export.passed(report, min_overlap=min_overlap, max_relative_l1=max_relative_l1),
                  thresholds=dict(min_top_k_overlap=min_overlap, max_relative_l1=max_relative_l1),
                  timing=dict(timing, labelled_rows=run['counts']['labels'], estimate_note='extrapolated from the median batch time of one GPU; '
                              'the two-GPU export is measured, not predicted',
                              estimated_export_minutes_one_gpu=run['counts']['labels'] / rate / 60,
                              estimated_export_minutes_two_gpus=run['counts']['labels'] / rate / 60 / SHARDS),
                  run_fingerprint=run['fingerprint'])
    atomic_json(root / 'verify.json', report)
    return report


def _require_verified(root, run):
    path = Path(root) / 'verify.json'
    if not path.exists():
        raise RuntimeError('Run the verification first (verify_report); the export starts only after it passed')
    report = read_json(path)
    if report['run_fingerprint'] != run['fingerprint'] or not report['passed']:
        raise RuntimeError(f'The verification did not pass for this run: {report}')


def launch_export(path):
    root = _root(path)
    run = read_attn_run(root, check_execution=True)
    _require_verified(root, run)
    if not _pending(root, run):
        return dict(id=None, participants=[])
    return stage.launch(root, 'export', run, module=EXPORT_MODULE, participants=list(range(SHARDS)))


def _shards(root, run):
    from internvl_analysis.storage import PromptShard, shard_indices
    from .worker import shard_config
    config = shard_config(root, run)
    return config, [(rank, shard_indices(config['count'], rank, SHARDS)) for rank in range(SHARDS)], PromptShard


def _pending(root, run):
    """Ranks whose shard is not complete (receipts verified)."""
    config, indices, PromptShard = _shards(root, run)
    pending = []
    for rank, rows in indices:
        if len(PromptShard(config, rank).done) != len(rows):
            pending.append(rank)
    return pending


def wait_export(path):
    root = _root(path)
    run = read_attn_run(root)
    if not (_folder(root, 'export') / 'active.json').exists():
        return
    config, indices, _ = _shards(root, run)
    stage.wait(root, 'export', run, totals={r: len(rows) for r, rows in indices}, labels={r: 'labelled rows' for r, _ in indices},
               complete=lambda: not _pending(root, run))


def finalize(path):
    """Assemble the two shards into OUTPUT/attention: attention.npy [34138,1536] float32 in table order, samples.jsonl, metadata, manifest."""
    from internvl_analysis.storage import PromptShard, shard_indices
    from .worker import shard_config
    root = _root(path)
    run = read_attn_run(root)
    _require_verified(root, run)
    if _pending(root, run):
        raise ValueError('The export is incomplete')
    config = shard_config(root, run)
    folder = root / RESULT
    folder.mkdir(exist_ok=True)
    target = folder / 'attention.npy'
    array = np.lib.format.open_memmap(target, mode='w+', dtype=np.float32, shape=(config['count'], VISUAL_TOKENS))
    for rank in range(SHARDS):
        shard = PromptShard(config, rank)
        source = np.load(shard.path, mmap_mode='r', allow_pickle=False)
        destination = shard_indices(config['count'], rank, SHARDS)
        for start in range(0, len(source), 256):
            block = np.asarray(source[start:start + 256])
            array[destination[start:start + len(block)]] = block[:, 0, :]
        del source
    array.flush()
    del array
    with target.open('r+b') as stream:
        os.fsync(stream.fileno())
    rows = read_jsonl(root / 'rows.jsonl')
    atomic_jsonl(folder / 'samples.jsonl', [dict(sample_id=r['sample_id'], eval_id=r['eval_id'], feature_key=r['feature_key'],
                                                 prompt_length=r['prompt_length']) for r in rows])
    atomic_json(folder / 'metadata.json', dict(schema=SCHEMA, layer=LAYER, shape=[config['count'], VISUAL_TOKENS], dtype='float32',
                                               run_fingerprint=run['fingerprint'], policy=run['policy'], source=run['source'],
                                               verify=read_json(root / 'verify.json')))
    (folder / 'README.md').write_text('FP32 reconstructed last-prompt-query attention at decoder layer index 17 (mean over heads, no image-only '
                                      'renormalisation) of the 34,138 labelled router rows, in the order of router/router_nll.json.\n'
                                      'Same pipeline as the official-test export; see metadata.json for the check against it.\n'
                                      'np.load("attention.npy", mmap_mode="r", allow_pickle=False); rows follow samples.jsonl.\n', encoding='utf-8')
    names = ('attention.npy', 'samples.jsonl', 'metadata.json', 'README.md')
    atomic_json(folder / 'manifest.json', dict(schema=SCHEMA, complete=True, fingerprint=run['fingerprint'], shape=[config['count'], VISUAL_TOKENS],
                                                files={n: digest(folder / n, progress=n == 'attention.npy') for n in names}))
    return open_result(folder)


class Result:
    """Verified view of OUTPUT/attention."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.manifest = read_json(self.path / 'manifest.json')
        if self.manifest.get('schema') != SCHEMA or not self.manifest.get('complete'):
            raise ValueError('Not a complete labelled-row attention export')
        for name, checksum in self.manifest['files'].items():
            file = (self.path / name).resolve()
            if not file.is_relative_to(self.path) or digest(file) != checksum:
                raise ValueError('Checksum mismatch: ' + name)
        self.metadata = read_json(self.path / 'metadata.json')
        self.samples = read_jsonl(self.path / 'samples.jsonl')
        self.array = np.load(self.path / 'attention.npy', mmap_mode='r', allow_pickle=False)
        if self.array.dtype != np.float32 or self.array.shape != (len(self.samples), VISUAL_TOKENS) or list(self.array.shape) != self.manifest['shape']:
            raise ValueError('Geometry mismatch')
        if any(r['eval_id'] != i for i, r in enumerate(self.samples)):
            raise ValueError('Sample order mismatch')
        from internvl_analysis.storage import validate_values
        for start in range(0, len(self.array), 1024):
            block = np.asarray(self.array[start:start + 1024])
            validate_values(block, block.shape)


def open_result(path):
    return Result(path)


def make_bundle(path):
    """OUTPUT/internvl_router_attention.zip: the result folder, the run receipts and the verification (not the work shards or models)."""
    root = _root(path)
    target = root / 'internvl_router_attention.zip'
    temporary = target.with_name(target.name + '.tmp')
    names = [p for p in sorted((root / RESULT).glob('*'))] + [root / n for n in ('run.json', 'verify.json', 'cache_check.json') if (root / n).exists()]
    names += sorted((root / 'verify').glob('timing.json'))
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for file in names:
            archive.write(file, file.relative_to(root).as_posix())
    os.replace(temporary, target)
    return target
