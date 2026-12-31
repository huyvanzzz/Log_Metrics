"""Controller side of the three notebooks: resolve inputs, persist identities, schedule GPUs.

Shared, unmodified helpers that are only *imported* here:
  internvl_benchmark.artifacts.resolve_artifacts   pinned base model + prepared test file
  internvl_analysis.checkpoint                     adapter download, FP32 merge, verification
  internvl_analysis.runtime.find_cache / .cache    projected-cache discovery and validation
  internvl_analysis.inputs.prepare_test_inputs     native prompt ids of the full test split
"""
import importlib.metadata
from pathlib import Path

from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl

from . import jobs
from .config import GENERATION, SCHEMA, assignments, validate_configs

PACKAGE = Path(__file__).resolve().parent


def code_identity():
    root = PACKAGE.parent
    files = sorted(str(p.relative_to(root)).replace('\\', '/') for p in PACKAGE.glob('*.py'))
    files.append('internvl_benchmark/adapter.py')
    versions = {}
    for name in ('torch', 'transformers', 'numpy'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return dict(sources={f: digest(root / f) for f in files}, versions=versions)


# ------------------------------------------------------------------ resolution

def resolve_model(work_root, *, merged_model_input='', adapter_repo='', adapter_revision='main', base_input=''):
    """Merged FP16 LoRA model: explicit input, an existing verified merge, or a fresh merge."""
    from internvl_analysis.checkpoint import MODEL_ID, REVISION, prepare_model, resolve_adapter, verify_artifact
    if merged_model_input:
        return verify_artifact(merged_model_input)
    for search in (Path('/kaggle/working'), Path('/kaggle/input'), Path(work_root)):
        if not search.exists():
            continue
        for path in sorted(search.rglob('manifest.json')):
            try:
                meta = read_json(path)
            except (OSError, ValueError):
                continue
            if meta.get('schema') != 'internvl-analysis-merged-v1' or meta.get('status') != 'complete':
                continue
            ident = meta.get('identity', {})
            if ident.get('base', {}).get('model_id') != MODEL_ID or ident.get('base', {}).get('revision') != REVISION:
                continue
            if adapter_repo and ident.get('adapter', {}).get('repo') != adapter_repo:
                continue
            try:
                return verify_artifact(path.parent)
            except (ValueError, KeyError):
                continue
    if not adapter_repo:
        raise ValueError('Provide MERGED_MODEL_INPUT or ADAPTER_REPO (no verified merged model was found)')
    from internvl_benchmark.artifacts import resolve_artifacts
    adapter = resolve_adapter(adapter_repo, adapter_revision)
    raw = resolve_artifacts(Path(work_root) / 'sources', checkpoint=base_input, prepared_input='')
    destination = Path(work_root) / 'shared_models' / identity(
        dict(base=raw['model_identity'], adapter=adapter['hashes'], commit=adapter['revision']))
    return prepare_model(raw['model_dir'], adapter_repo, adapter['revision'], destination, adapter_input=adapter['path'])


def resolve_cache(projected_cache_input, model_identity, *, need_all_splits=False):
    from internvl_analysis.cache import ALL_SPLITS_SCHEMA, validate_analysis_cache
    from internvl_analysis.runtime import find_cache
    receipt = validate_analysis_cache(find_cache(projected_cache_input), model_identity=model_identity)
    if need_all_splits and receipt['manifest'].get('schema') != ALL_SPLITS_SCHEMA:
        raise ValueError('Train/validation rows need the LoRA all-split projected cache, not the test-only cache')
    return receipt


def open_features(receipt):
    from internvl_benchmark.cache import CacheReader
    return CacheReader(receipt)


def cache_fingerprint(receipt):
    from internvl_analysis.cache import cache_identity
    return cache_identity(receipt)


def _init_run(root, experiment, files):
    """Create or resume a run directory; any identity change requires a new OUTPUT."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'run.json').exists():
        run = read_json(root / 'run.json')
        if run.get('schema') != SCHEMA or run['experiment'] != experiment:
            changed = sorted(k for k in set(run.get('experiment', {})) | set(experiment)
                             if run.get('experiment', {}).get(k) != experiment.get(k))
            raise ValueError(f'Existing run differs in {changed}; choose a new OUTPUT (or restore the old code/inputs)')
        for name, rows in files.items():
            if digest(root / name) != run['files'][name]:
                raise ValueError(f'{name} changed; choose a new OUTPUT')
        return run
    if jobs.live_workers(root):
        raise RuntimeError('Workers still running in this OUTPUT')
    hashes = {}
    for name, rows in files.items():
        atomic_jsonl(root / name, rows)
        hashes[name] = digest(root / name)
    run = dict(schema=SCHEMA, experiment=experiment, fingerprint=identity(experiment), files=hashes)
    atomic_json(root / 'run.json', run)
    return run


def read_run(root):
    root = Path(root)
    run = read_json(root / 'run.json')
    if run.get('schema') != SCHEMA or identity(run['experiment']) != run['fingerprint']:
        raise ValueError('Run identity mismatch')
    for name, value in run['files'].items():
        if digest(root / name) != value:
            raise ValueError(f'{name} checksum mismatch')
    if run['experiment'].get('code') != code_identity():
        raise ValueError('Package code or library versions changed since this run was prepared; choose a new OUTPUT')
    return run


def _common(root, merged_model_input, adapter_repo, adapter_revision, base_input, projected_cache_input, need_all_splits):
    artifact = resolve_model(root, merged_model_input=merged_model_input, adapter_repo=adapter_repo,
                             adapter_revision=adapter_revision, base_input=base_input)
    cache = resolve_cache(projected_cache_input, artifact['identity']['base'], need_all_splits=need_all_splits)
    atomic_json(Path(root) / 'execution.json', dict(model_dir=artifact['path'], cache_receipt=cache))
    return artifact, cache


# ------------------------------------------------------------------ benchmark

def _resolve_config(config):
    """Freeze external inputs (TPE ratios, MAP predictor) into the config identity."""
    c = dict(config)
    if c['method'] == 'prune2drive' and isinstance(c['ratios'], str):
        path = Path(c['ratios'][4:])
        best = read_json(path)
        if best.get('schema') not in ('prune2drive-tpe-best-v1', 'prune2drive-tpe-best-v2'):
            raise ValueError(f'{path} is not a Prune2Drive TPE best.json')
        if best['schema'] == 'prune2drive-tpe-best-v2':
            # Raw ratios of one search, normalised here to this config's budget (official: change the 0.1).
            if best['layer'] != c['layer']:
                raise ValueError(f"{path} was searched at layer {best['layer']}; config {c['name']} prunes at "
                                 f"layer {c['layer']}.")
        elif best['budget'] != c['budget'] or best['layer'] != c['layer']:
            raise ValueError(f"{path} was searched for {best['budget']} tokens at layer {best['layer']}; config "
                             f"{c['name']} uses {c['budget']} tokens at layer {c['layer']}. Use the matching TPE run.")
        c['ratios'] = [float(r) for r in best['ratios']]
        c['ratios_source'] = dict(path=str(path), sha256=digest(path), layer=best['layer'], budget=best.get('budget'),
                                  schema=best['schema'], search_rule=best.get('search_rule'))
    if c['method'] == 'map':
        path = Path(c['predictor'] or '/kaggle/working/internvl_driving_pruners_map/predictor/best.pt')
        if not path.is_file():
            raise ValueError(f"MAP config {c['name']}: predictor not found at {path}; set 'predictor' to the trained best.pt")
        c['predictor'] = str(path)
        c['predictor_sha256'] = digest(path)
    if c['method'] == 'hawk':
        from .hawk import read_weights
        path = Path(c['weights'])
        record = read_weights(path, c['scope'])
        c['weights'] = record['weights']
        c['weights_source'] = dict(path=str(path), sha256=digest(path), run=record['run'], model=record['model'],
                                   split=record['split'], questions=record['questions'], smoke=record['smoke'])
    return c


def prepare_benchmark(output, *, configs, batch_size=8, limit=None, projected_cache_input='', merged_model_input='',
                      adapter_repo='', adapter_revision='main', base_input='', prepared_input='', source_identity=None,
                      previous_output=''):
    """`configs` are generated in this session; configs finished in earlier versions (restored from
    `previous_output`) are kept and reported."""
    root = Path(output).resolve()
    if previous_output:
        restore_previous(previous_output, root)
    configs = [_resolve_config(c) for c in validate_configs(configs, batch_size)]
    artifact, cache = _common(root, merged_model_input, adapter_repo, adapter_revision, base_input,
                              projected_cache_input, need_all_splits=False)
    for c in configs:
        if c['method'] == 'hawk':
            if c['weights_source']['model'] != identity(artifact['identity']):
                raise ValueError(f"Config {c['name']}: the head weights were measured on a different model")
            if c['weights_source']['smoke'] and limit is None:
                raise ValueError(f"Config {c['name']}: head weights of a smoke run cannot be used on the full test split")
    from internvl_analysis.inputs import prepare_test_inputs
    from .data import make_dataset, subset
    test_file = make_dataset('drivelm', prepared_input).file('test')
    rows = prepare_test_inputs(dict(model_dir=artifact['path'], prepared_file=str(test_file)), cache)
    split_rows = rows  # PruneSID-Dyn scales its budgets on the whole split, also in a smoke run
    if limit is not None:
        rows = subset(rows, int(limit), 2026)
    experiment = dict(stage='benchmark', model=artifact['identity'], cache=cache_fingerprint(cache),
                      mapping=identity(rows), count=len(rows), batch_size=batch_size, generation=GENERATION,
                      code=code_identity())
    run = _init_run(root, experiment, {'inputs.jsonl': rows})
    for c in configs:
        folder = root / 'configs' / c['name']
        if c['method'] == 'prunesid':
            from .prunesid import freeze
            c = freeze(c, folder, split_rows, lambda: open_features(cache))
        if (folder / 'config.json').exists() and read_json(folder / 'config.json') != c:
            raise ValueError(f"Config {c['name']} already exists with different settings; rename it or use a new OUTPUT")
        atomic_json(folder / 'config.json', c)
    atomic_json(root / 'requested.json', dict(configs=[c['name'] for c in configs]))
    atomic_json(root / 'provenance.json', dict(source=source_identity or {}, model_dir=artifact['path']))
    return root, run


def completed_configs(root):
    """Names of every finished config in this OUTPUT (this and earlier sessions), sorted."""
    folder = Path(root) / 'configs'
    return sorted(p.name for p in folder.iterdir() if p.is_dir() and config_complete(root, p.name)) if folder.exists() else []


def config_complete(root, name):
    folder = Path(root) / 'configs' / name
    return (folder / 'complete.json').exists() and digest(folder / 'predictions.jsonl') == read_json(folder / 'complete.json')['predictions_sha256']


def launch_benchmark(root):
    root = Path(root)
    read_run(root)
    names = read_json(root / 'requested.json')['configs']
    pending = [n for n in names if not config_complete(root, n)]
    if not pending:
        return None
    return jobs.launch(root, 'benchmark', assignments(pending))


# ------------------------------------------------------------------ direct (oracle) pruning

def restore_previous(previous_output, output):
    """Copy the OUTPUT folder of an earlier Kaggle version (attached read-only as an input) into `output`.

    Only when `output` holds no run yet; worker/status/job records and ZIPs are not copied. Returns True if copied.
    """
    import shutil
    previous, output = Path(previous_output), Path(output)
    if (output / 'run.json').exists():
        return False
    if not (previous / 'run.json').is_file():
        raise ValueError(f'PREVIOUS_OUTPUT {previous} has no run.json; give the folder that contains run.json')
    skip = shutil.ignore_patterns('worker*.json', 'status*.json', 'job.json', '*.zip', '*.tmp', 'attempts')
    shutil.copytree(previous, output, ignore=skip, dirs_exist_ok=True)
    return True


def prepare_direct(output, *, total_tokens=(153, 76), k0=None, sum24_queries=('last',), qcts_queries=('mean',),
                   reference_question='What is shown in these images?', attention_input='', batch_size=8, limit=None,
                   run_configs=None, previous_output='', projected_cache_input='', merged_model_input='', adapter_repo='',
                   adapter_revision='main', base_input='', prepared_input='', source_identity=None):
    """Sum24 / QCTS top-K / QCTS + Eq. 4 on the test split. Phases: teacher_ref, teacher, scores, benchmark.

    `run_configs`: names to generate in this session (None = all, [] = only teacher + scores). Other configs stay
    registered and keep their results, so a long run can be split over several Kaggle versions, each continuing from
    `previous_output` (the previous version's OUTPUT folder attached as an input).
    """
    from .data import reference_rows, tokenize
    from .direct import configs as direct_configs, needs_export, sources_needed
    if previous_output:
        restore_previous(previous_output, output)
    total_tokens = list(total_tokens)
    if not total_tokens or any(type(t) is not int for t in total_tokens) or len(set(total_tokens)) != len(total_tokens):
        raise ValueError('TOTAL_TOKENS must be a list of distinct integers')
    configs = direct_configs(total_tokens, k0 if k0 is not None else {t: int(round(0.75 * t)) for t in total_tokens},
                             tuple(sum24_queries), tuple(qcts_queries))
    if not isinstance(reference_question, str) or not reference_question.strip():
        raise ValueError('REFERENCE_QUESTION must be a non-empty string')
    root, run = prepare_benchmark(output, configs=configs, batch_size=batch_size, limit=limit,
                                  projected_cache_input=projected_cache_input, merged_model_input=merged_model_input,
                                  adapter_repo=adapter_repo, adapter_revision=adapter_revision, base_input=base_input,
                                  prepared_input=prepared_input, source_identity=source_identity)
    normalized = validate_configs(configs, batch_size)
    sources = sources_needed(normalized)
    execution = read_json(root / 'execution.json')
    rows = read_jsonl(root / 'inputs.jsonl')
    refs = tokenize(reference_rows(rows, reference_question), execution['model_dir'],
                    execution['cache_receipt']['index'])
    if (root / 'ref.jsonl').exists() and read_jsonl(root / 'ref.jsonl') != refs:
        raise ValueError('Reference question/rows changed; choose a new OUTPUT')
    atomic_jsonl(root / 'ref.jsonl', refs)
    spec = dict(sources=sources, names=[c['name'] for c in normalized], attention_input='', export=None,
                reference_question=reference_question)
    if needs_export(sources):
        from internvl_analysis.cache import cache_identity
        from internvl_topk_benchmark.data import align_rows, artifact_matches, find_export, open_export
        path = find_export(attention_input)
        reader = open_export(path)
        measurement = reader.metadata['measurement']
        if cache_identity(execution['cache_receipt']) != measurement['cache']:
            raise ValueError('Projected cache differs from the one used for the prompt-attention export')
        artifact_matches(resolve_model(root, merged_model_input=execution['model_dir']), measurement)
        align_rows(rows, [reader.samples[r['eval_id']] for r in rows])
        spec.update(attention_input=str(path), export=reader.manifest['fingerprint'])
    if (root / 'direct.json').exists():  # adding configs (e.g. sum24 'mean') to an OUTPUT is allowed
        old = read_json(root / 'direct.json')
        if old['export'] and spec['export'] and old['export'] != spec['export']:
            raise ValueError('A different prompt-attention export was given; choose a new OUTPUT')
        spec = dict(sources=sorted(set(old['sources']) | set(sources)),
                    names=sorted(set(old['names']) | set(spec['names'])),
                    attention_input=spec['attention_input'] or old['attention_input'], export=spec['export'] or old['export'],
                    reference_question=reference_question)
    atomic_json(root / 'direct.json', spec)
    names = [c['name'] for c in normalized]
    if run_configs is None:
        selected = names
    else:
        if not isinstance(run_configs, (list, tuple)) or any(not isinstance(n, str) for n in run_configs):
            raise ValueError('RUN_CONFIGS must be None or a list of config names')
        unknown = sorted(set(run_configs) - set(names))
        if unknown:
            raise ValueError(f'Unknown RUN_CONFIGS {unknown}; choose from {names}')
        selected = [n for n in names if n in run_configs]
    atomic_json(root / 'requested.json', dict(configs=selected))
    return root, run


def direct_status(root):
    """[(name, done)] for every direct config registered in this OUTPUT."""
    root = Path(root)
    return [(n, config_complete(root, n)) for n in read_json(root / 'direct.json')['names']]


def launch_direct(root, phase):
    """phase: 'teacher_ref' -> 'teacher' -> (scores cell) -> 'benchmark'."""
    root = Path(root)
    read_run(root)
    spec = read_json(root / 'direct.json')
    if phase in ('teacher_ref', 'teacher'):
        from .direct import needs_reference, needs_teacher
        from .teacher import phase_complete, work_for
        from .direct import scores_complete
        needed = needs_reference(spec['sources']) if phase == 'teacher_ref' else needs_teacher(spec['sources'])
        if not needed or scores_complete(root) or phase_complete(root, phase):
            return None
        return jobs.launch(root, phase, work_for(root, phase))
    if phase == 'benchmark':
        from .direct import scores_complete
        if not scores_complete(root):
            raise ValueError('Scores are not built; run the scores cell first')
        return launch_benchmark(root)
    raise ValueError(phase)


# ------------------------------------------------------------------ Prune2Drive TPE

def prepare_tpe(output, *, layer=1, rows=(500, 1000), penalty=0.05, trials=100,
                search_space=(0.01, 1.0), initial_ratio=0.9, split='train', seed=2026, batch_size=8,
                previous_output='', projected_cache_input='', merged_model_input='', adapter_repo='',
                adapter_revision='main', base_input='', prepared_input='', llama_input='', source_identity=None):
    """Prune2Drive view-ratio search (settings and sources: see tpe.py docstring).

    `llama_input`: the official test_llama.json (file or folder). Given -> the search data is that file, rows
    [start, end) in file order (official drive_nni.py:72-74 data_all[500:1000]); ACC on rows whose ground truth is
    one letter (drive_nni.py:161-173) = first character of the output == GT (user choice), language on all others;
    max_new_tokens = 1024
    (drive_nni.py:147). Empty -> the older setup on the prepared `split` (ACC on yes/no rows, 512 tokens).
    Kept tokens per view in a trial = int(256 * alpha * 0.1 * 6), not normalised (official llava_arch.py fastv_r).
    `penalty`: lambda of score = 0.5*language + 0.5*ACC - lambda*sum(alpha) (paper Table 8: 0.05)."""
    if type(layer) is not int or not 0 <= layer < 24:
        raise ValueError('LAYER must be an integer decoder layer in [0, 24)')
    for value, name in ((trials, 'TPE_TRIALS'), (batch_size, 'BATCH_SIZE')):
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    start, end = (int(v) for v in rows)
    if not 0 <= start < end:
        raise ValueError('ROWS must be (start, end) with 0 <= start < end')
    if float(penalty) < 0:
        raise ValueError('PENALTY must be >= 0')
    low, high = (float(v) for v in search_space)
    if not 0 < low < high or not low <= initial_ratio <= high:
        raise ValueError('need 0 < low <= INITIAL_RATIO <= high')
    if split not in ('train', 'val'):
        raise ValueError("SPLIT must be 'train' (paper) or 'val'")
    root = Path(output).resolve()
    if previous_output:
        restore_previous(previous_output, root)
    artifact, cache = _common(root, merged_model_input, adapter_repo, adapter_revision, base_input,
                              projected_cache_input, need_all_splits=True)
    from .data import make_dataset, tokenize
    from .tpe import is_official_choice
    views = make_dataset('drivelm', prepared_input).views
    if llama_input:
        from .data import llama_file, llama_rows
        pool, split = llama_rows(llama_input), 'test_llama'
        if end > len(pool):
            raise ValueError(f'ROWS end {end} exceeds the {len(pool)} rows of test_llama.json')
        chosen = [dict(r, acc_type='choice' if is_official_choice(r['answer']) else None) for r in pool[start:end]]
        data = dict(file='test_llama.json', sha256=digest(llama_file(llama_input)))
        acc_rule, max_new_tokens = 'choice', 1024
        acc_text = ('first character of the output == GT on rows whose GT is one letter (rows: drive_nni.py:161-173; '
                    'first character: user choice, the official code compares the whole output)')
    else:
        from drivevqa_eval.build_key import assign_acc_types
        pool = make_dataset('drivelm', prepared_input).rows(split)
        if end > len(pool):
            raise ValueError(f'ROWS end {end} exceeds the {len(pool)} rows of the {split} split')
        # yes/no rows by the drivevqa_eval template rule, applied to the whole split (templates and GT only).
        types = assign_acc_types(pool)
        chosen = [dict(r, acc_type='yes_no' if types[r['sample_id']] == 'yes_no' else None) for r in pool[start:end]]
        data, acc_rule, max_new_tokens = dict(file=f'prepared {split}.jsonl'), 'yes_no', 512
        acc_text = 'exact match on drivevqa_eval yes/no rows'
    rows_ = tokenize(chosen, artifact['path'], cache['index'], views=views)
    experiment = dict(stage='tpe', model=artifact['identity'], cache=cache_fingerprint(cache), mapping=identity(rows_),
                      split=split, data=data, rows=[start, end], layer=layer, search_rule='int(256*alpha*0.1*6)',
                      penalty=float(penalty), acc_rule=acc_rule, max_new_tokens=max_new_tokens,
                      search_space=[low, high], initial_ratio=float(initial_ratio), trials=trials, seed=seed,
                      batch_size=batch_size,
                      score=f'0.5*language + 0.5*ACC - penalty*sum(alpha); ACC = {acc_text}, language on the others; '
                            'kept per view = int(256*alpha*0.1*6), not normalised',
                      code=code_identity())
    run = _init_run(root, experiment, {'inputs.jsonl': rows_})
    atomic_json(root / 'provenance.json', dict(source=source_identity or {}, model_dir=artifact['path']))
    return root, run


def launch_tpe(root, gpu=0):
    """One sequential TPE worker on `gpu` (official trial_concurrency = 1)."""
    root = Path(root)
    run = read_run(root)
    from .tpe import enqueue_initial, finished_trials, mark_stale_running
    if not jobs.live_workers(root):
        mark_stale_running(root)
    if finished_trials(root) >= run['experiment']['trials']:
        return None
    enqueue_initial(root)
    return jobs.launch(root, 'tpe', [['tpe']], gpus=[gpu])


# ------------------------------------------------------------------ HAWK head weights

def prepare_hawk_weights(output, *, scopes=('layer0', 'all'), samples=4000, split='val', seed=2026, batch_size=8,
                         previous_output='', projected_cache_input='', merged_model_input='', adapter_repo='',
                         adapter_revision='main', base_input='', prepared_input='', source_identity=None):
    """Head-weight measurement: the full model once, then once per masked head and scope (sources: hawk.py docstring).

    Runs are ordinary configs of this OUTPUT, so `launch_benchmark` executes and resumes them. `scopes` = what to
    measure in this session; the base run is shared and other scopes can be added to the same OUTPUT later.
    """
    from .data import make_dataset, tokenize
    from .hawk import BASE, HEADS, SCOPES, closed_rows
    scopes = list(scopes)
    if not scopes or len(set(scopes)) != len(scopes) or set(scopes) - set(SCOPES):
        raise ValueError(f'SCOPES must be distinct values of {SCOPES}')
    if type(samples) is not int or samples < 2:
        raise ValueError('SAMPLES must be an integer >= 2')
    if split not in ('train', 'val'):
        raise ValueError("SPLIT must be 'val' or 'train'; test answers must not be used for the head weights")
    configs = validate_configs([dict(method=BASE)] + [dict(method='hawk_ablation', scope=s, head=h)
                                                      for s in scopes for h in range(HEADS)], batch_size)
    root = Path(output).resolve()
    if previous_output:
        restore_previous(previous_output, root)
    artifact, cache = _common(root, merged_model_input, adapter_repo, adapter_revision, base_input,
                              projected_cache_input, need_all_splits=True)
    dataset = make_dataset('drivelm', prepared_input)
    rows = tokenize(closed_rows(dataset.rows(split), samples, seed), artifact['path'], cache['index'],
                    views=dataset.views)
    experiment = dict(stage='hawk_weights', model=artifact['identity'], cache=cache_fingerprint(cache),
                      mapping=identity(rows), count=len(rows), split=split, seed=seed, batch_size=batch_size,
                      generation=GENERATION, score='exact-match ACC on closed-answer rows', code=code_identity())
    run = _init_run(root, experiment, {'inputs.jsonl': rows})
    for c in configs:
        atomic_json(root / 'configs' / c['name'] / 'config.json', c)
    atomic_json(root / 'requested.json', dict(configs=[c['name'] for c in configs]))
    atomic_json(root / 'provenance.json', dict(source=source_identity or {}, model_dir=artifact['path']))
    return root, run


# ------------------------------------------------------------------ MAP teacher + predictor

def prepare_map(output, *, dataset='drivelm', train_samples=20000, val_samples=2000, seed=2026, batch_size=8,
                predictor=None, epochs=3, learning_rate=1e-4, weight_decay=0.0, train_batch_size=16,
                projected_cache_input='', merged_model_input='', adapter_repo='', adapter_revision='main',
                base_input='', prepared_input='', source_identity=None):
    from .map_method import DEFAULT_PREDICTOR
    for value, name in ((train_samples, 'TRAIN_SAMPLES'), (val_samples, 'VAL_SAMPLES'), (batch_size, 'BATCH_SIZE'),
                        (epochs, 'EPOCHS'), (train_batch_size, 'TRAIN_BATCH_SIZE')):
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    predictor = dict(DEFAULT_PREDICTOR, **(predictor or {}))
    root = Path(output).resolve()
    artifact, cache = _common(root, merged_model_input, adapter_repo, adapter_revision, base_input,
                              projected_cache_input, need_all_splits=True)
    from .data import make_dataset, reference_rows, subset, tokenize
    source = make_dataset(dataset, prepared_input)
    train = tokenize(subset(source.rows('train'), train_samples, seed), artifact['path'], cache['index'], views=source.views)
    val = tokenize(subset(source.rows('val'), val_samples, seed), artifact['path'], cache['index'], views=source.views)
    refs = tokenize(reference_rows(train + val), artifact['path'], cache['index'], views=source.views)
    experiment = dict(stage='map', dataset=dataset, model=artifact['identity'], cache=cache_fingerprint(cache),
                      mapping=identity(dict(train=train, val=val, ref=refs)), seed=seed, batch_size=batch_size,
                      predictor=predictor, epochs=epochs, learning_rate=learning_rate, weight_decay=weight_decay,
                      train_batch_size=train_batch_size, code=code_identity())
    run = _init_run(root, experiment, {'train.jsonl': train, 'val.jsonl': val, 'ref.jsonl': refs})
    atomic_json(root / 'provenance.json', dict(source=source_identity or {}, model_dir=artifact['path']))
    return root, run


def launch_map(root, phase):
    """phase: 'teacher_ref' -> 'teacher' -> 'train' (run in this order)."""
    root = Path(root)
    read_run(root)
    from .teacher import phase_complete, work_for
    if phase_complete(root, phase):
        return None
    return jobs.launch(root, phase, work_for(root, phase))
