"""Controller: validate once, persist relocatable state, schedule 1-2 GPU workers for the PriorTR Top-K benchmark."""
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid

from filelock import FileLock

from internvl_benchmark.store import atomic_json, digest, identity, read_json
from .config import COUNT, GENERATION, SCORE_METRIC, build_schedule, config_name, validate_options
from .state import BatchStore, initialize, read_run

_PROCESSES = {}
MERGE_POLICY = 'fp32-cpu-to-fp16-v1'


def execution_identity():
    root = Path(__file__).resolve().parents[1]
    files = [f'internvl_priortr_benchmark/{n}.py' for n in ('config', 'data', 'state', 'worker', 'runtime')]
    files += ['internvl_topk_benchmark/generation.py', 'internvl_topk_benchmark/preflight.py',
              'internvl_benchmark/adapter.py', 'internvl_analysis/parity.py']
    return dict(sources={n: digest(root / n) for n in files},
                versions={n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'tokenizers', 'numpy', 'safetensors')})


def assert_execution(run):
    if run['experiment']['execution'] != execution_identity():
        raise ValueError('Inference code/library identity changed; choose a new OUTPUT')


def pid_alive(pid):
    if pid in _PROCESSES:
        return _PROCESSES[pid].poll() is None
    stat = Path(f'/proc/{pid}/stat')
    if stat.exists() and stat.read_text().rsplit(')', 1)[1].split()[0] == 'Z':
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def ensure_idle(root):
    root = Path(root)
    for path in root.glob('worker[01].json'):
        if pid_alive(read_json(path)['pid']):
            raise RuntimeError('Worker still running; reconnect with wait_workers, do not change schedule')
    from scripts.kaggle_source_setup import ensure_no_workers
    ensure_no_workers([root])


def _batches_complete(root, run, layer):
    """True when every batch of the layer is committed (or the layer is already finalized)."""
    store = BatchStore(root, run, layer)
    if (store.folder / 'complete.json').exists():
        store.finalized_rows()
        return True
    if not all(store.is_batch_complete(s) for s in store.all_starts()):
        return False
    store.complete_rows()
    return True


def resolve_mode(output, mode, layers, k, batch_size):
    if mode not in ('auto', 'measure', 'resume', 'report'):
        raise ValueError('Unknown RUN_MODE')
    root = Path(output)
    if mode == 'report':
        run = read_run(root)
        chosen = list(layers) if layers else read_json(root / 'requested.json')['layers']
        validate_options(chosen, run['experiment']['k'], run['experiment']['batch_size'])
        if not all(_batches_complete(root, run, l) for l in chosen):
            raise ValueError('Report requires completed requested configs')
        return 'report'
    layers, k, batch_size = validate_options(layers, k, batch_size)
    if not (root / 'run.json').exists():
        if mode == 'resume':
            raise FileNotFoundError('No run to resume')
        return 'measure'
    run = read_run(root)
    if mode == 'measure':
        raise FileExistsError('Run exists; use auto/resume or new OUTPUT')
    if run['experiment']['k'] != k or run['experiment']['batch_size'] != batch_size:
        raise ValueError('K/batch changed; choose a new OUTPUT')
    return 'report' if all(_batches_complete(root, run, l) for l in layers) else 'resume'


def _adapter_spec(model_meta):
    """priortr_scores stores model={base, adapter=<merged identity>|None}; return the inner adapter info or None."""
    adapter = model_meta.get('adapter')
    if adapter is None:
        return None
    if isinstance(adapter.get('adapter'), dict):
        return adapter['adapter']
    return adapter


def _identity_matches(artifact_identity, model_meta, adapter_info):
    return (artifact_identity.get('base') == model_meta['base'] and artifact_identity.get('adapter') == adapter_info
            and artifact_identity.get('merge') == MERGE_POLICY)


def _find_merged(model_meta, adapter_info, roots):
    from internvl_analysis.checkpoint import verify_artifact
    for search in roots:
        search = Path(search)
        if not search.exists():
            continue
        for path in sorted(search.rglob('manifest.json')):
            try:
                meta = read_json(path)
            except (OSError, ValueError):
                continue
            if meta.get('schema') != 'internvl-analysis-merged-v1' or meta.get('status') != 'complete':
                continue
            if not _identity_matches(meta.get('identity', {}), model_meta, adapter_info):
                continue
            return verify_artifact(path.parent)
    return None


def _prepared_file(prepared_input, expected_sha):
    from internvl_benchmark.artifacts import PREPARED_ID, PREPARED_REVISION, PREPARED_SHA256
    if prepared_input:
        prepared = Path(prepared_input)
        if prepared.is_dir():
            matches = list(prepared.rglob('test.jsonl'))
            if len(matches) != 1:
                raise ValueError('Set PREPARED_INPUT to one test.jsonl')
            prepared = matches[0]
    else:
        from huggingface_hub import hf_hub_download
        prepared = Path(hf_hub_download(PREPARED_ID, 'test.jsonl', repo_type='dataset', revision=PREPARED_REVISION))
    sha = digest(prepared)
    if sha != PREPARED_SHA256 or sha != expected_sha:
        raise ValueError('Prepared data identity differs from the PriorTR score producer')
    return prepared.resolve(), sha


def _model_for_export(export, root, merged_input, base_input, prepared_input):
    measurement = export.measurement
    model_meta = measurement['model']
    adapter_info = _adapter_spec(model_meta)
    prepared, sha = _prepared_file(prepared_input, measurement['prepared'])
    from internvl_analysis.checkpoint import verify_artifact, prepare_model
    from internvl_benchmark.artifacts import resolve_artifacts
    if adapter_info is None:
        raw = resolve_artifacts(root / 'sources', checkpoint=base_input, prepared_input=str(prepared))
        if raw['model_identity'] != model_meta['base']:
            raise ValueError('Base identity differs from the PriorTR score producer')
        return dict(model_dir=raw['model_dir'], is_merged=False), dict(
            model_dir=raw['model_dir'], prepared_file=str(prepared), model_identity=model_meta['base'], test_sha256=sha)
    artifact = None
    if merged_input:
        artifact = verify_artifact(merged_input)
        if not _identity_matches(artifact['identity'], model_meta, adapter_info):
            raise ValueError('MERGED_MODEL_INPUT differs from the model used to create the PriorTR scores')
    else:
        artifact = _find_merged(model_meta, adapter_info, [
            Path('/kaggle/working/internvl_priortr_full_test/shared_models'),
            Path('/kaggle/working/internvl_analysis_outputs/shared_models'),
            Path('/kaggle/input'), root / 'shared_models'])
    if artifact is None:
        raw = resolve_artifacts(root / 'sources', checkpoint=base_input, prepared_input=str(prepared))
        if raw['model_identity'] != model_meta['base']:
            raise ValueError('Base identity differs from the PriorTR score producer')
        key = identity(dict(base=model_meta['base'], adapter=adapter_info,
                            merge_code=digest(Path(__file__).resolve().parents[1] / 'internvl_analysis' / 'checkpoint.py')))
        artifact = prepare_model(raw['model_dir'], adapter_info['repo'], adapter_info['revision'], root / 'shared_models' / key)
        if not _identity_matches(artifact['identity'], model_meta, adapter_info):
            raise ValueError('Rebuilt merged artifact differs from the model used to create the PriorTR scores')
    return dict(model_dir=artifact['path'], is_merged=True), dict(
        model_dir=artifact['path'], prepared_file=str(prepared), model_identity=model_meta['base'], test_sha256=sha)


def prepare_run(output, *, layer_ids, top_k=64, batch_size=8, score_input='', projected_cache_input='', merged_model_input='',
                base_input='', prepared_input='', mode='auto', source_identity=None):
    layers, k, batch = validate_options(layer_ids, top_k, batch_size)
    root = Path(output).resolve()
    resolved = resolve_mode(root, mode, layers, k, batch)
    if resolved == 'report':
        ensure_idle(root)
        atomic_json(root / 'requested.json', dict(layers=layers, mode='report'))
        return root / 'run.json'
    ensure_idle(root)
    if (root / 'run.json').exists():
        assert_execution(read_run(root))
    from .data import align_rows, find_score_export, open_score_export, save_selection
    export = open_score_export(find_score_export(score_input), progress=True)
    measurement = export.measurement
    from internvl_analysis.cache import cache_identity, validate_analysis_cache
    from internvl_analysis.runtime import find_cache
    cache = validate_analysis_cache(find_cache(projected_cache_input), model_identity=measurement['model']['base'])
    if cache_identity(cache) != measurement['cache']:
        raise ValueError('Cache identity differs from the PriorTR score producer')
    root.mkdir(parents=True, exist_ok=True)
    execution, artifacts = _model_for_export(export, root, merged_model_input, base_input, prepared_input)
    from internvl_analysis.inputs import prepare_test_inputs
    rows = prepare_test_inputs(artifacts, cache)
    align_rows(rows, export.manifest)
    from internvl_benchmark.scoring import metric_preflight
    scoring = metric_preflight()
    exp = dict(count=COUNT, k=k, batch_size=batch, score_metric=SCORE_METRIC, generation=GENERATION,
               model=measurement['model'], export_fingerprint=export.manifest['fingerprint'], score_sha256=export.score_sha256,
               cache=cache_identity(cache), prepared=measurement['prepared'], mapping=identity(rows),
               execution=execution_identity(), selection='global_stable_signed_score_original_order',
               prune='before_block0_original_rope')
    initialize(root, exp, rows, layers, resolved)
    for layer in layers:
        save_selection(root, export, layer, k)
    atomic_json(root / 'execution.json', dict(model_dir=execution['model_dir'], is_merged=execution['is_merged'], cache_receipt=cache))
    atomic_json(root / 'requested.json', dict(layers=layers, mode=resolved))
    atomic_json(root / 'provenance.json', dict(source=source_identity or {}, score_path=str(export.path),
                                               model_dir=execution['model_dir'], scoring_preflight=scoring))
    return root / 'run.json'


def launch_workers(path):
    root = Path(path).resolve().parent
    run = read_run(root)
    layers = read_json(root / 'requested.json')['layers']
    assert_execution(run)
    with FileLock(str(root / 'launch.lock'), timeout=0):
        active = root / 'active.json'
        if active.exists():
            old = read_json(active)
            records = [read_json(root / f'worker{r}.json') for r in range(len(old['tasks'])) if (root / f'worker{r}.json').exists()]
            live = [r for r in records if r.get('attempt') == old['id'] and pid_alive(r['pid'])]
            if live:
                if old['layers'] != layers:
                    raise RuntimeError('Cannot change a live schedule')
                return old
        ensure_idle(root)
        pending = [l for l in layers if not _batches_complete(root, run, l)]
        if not pending:
            return dict(id=None, mode='empty', tasks=[], layers=layers)
        if not (root / 'execution.json').exists():
            raise ValueError('Prepare artifacts before launch')
        schedule = dict(id=uuid.uuid4().hex, created_at=time.time(), layers=layers, pending=pending,
                        fingerprint=run['fingerprint'],
                        **build_schedule(pending, run['experiment']['count'], run['experiment']['batch_size']))
        attempt = root / 'attempts' / schedule['id']
        atomic_json(attempt / 'schedule.json', schedule)
        atomic_json(active, schedule)
        registry = Path(tempfile.gettempdir()) / 'internvl-topk-processes'
        registry.mkdir(parents=True, exist_ok=True)
        launched = []
        source = Path(__file__).resolve().parents[1]
        try:
            for rank in range(len(schedule['tasks'])):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED='1')
                env['PYTHONPATH'] = str(source) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
                log = attempt / f'worker{rank}.log'
                atomic_json(root / f'status{rank}.json', dict(rank=rank, attempt=schedule['id'], state='launched',
                                                              heartbeat=time.time(), processed=0, done_questions=0, completed_layers=[]))
                with log.open('ab') as stream:
                    p = subprocess.Popen([sys.executable, '-m', 'internvl_priortr_benchmark.worker', '--output', str(root),
                                          '--rank', str(rank), '--attempt', schedule['id']],
                                         cwd=str(source), env=env, stdout=stream, stderr=subprocess.STDOUT)
                _PROCESSES[p.pid] = p
                launched.append(p)
                record = dict(pid=p.pid, rank=rank, attempt=schedule['id'], log=str(log), output=str(root))
                atomic_json(root / f'worker{rank}.json', record)
                atomic_json(registry / f'worker-{p.pid}.json', record)
        except BaseException:
            for p in launched:
                if p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()
            raise
        return schedule


def task_questions(task, count, batch_size):
    return sum(min(batch_size, count - s) for s in task['batch_starts'])


def wait_workers(path, poll_interval=1):
    from tqdm.auto import tqdm
    root = Path(path).resolve().parent
    run = read_run(root)
    if not (root / 'active.json').exists():
        return
    schedule = read_json(root / 'active.json')
    n = len(schedule['tasks'])
    if n == 0:
        return
    count = run['experiment']['count']
    batch = run['experiment']['batch_size']
    totals = [sum(task_questions(t, count, batch) for t in tasks) for tasks in schedule['tasks']]
    bars = [tqdm(total=totals[r], desc=f'GPU {r}', unit='question', position=r) for r in range(n)]
    total = tqdm(total=sum(totals), desc='Total committed', unit='question', position=n)
    done_at = None
    try:
        while True:
            states = [read_json(root / f'status{r}.json') for r in range(n)]
            done = 0
            for rank, state in enumerate(states):
                if state.get('attempt') != schedule['id']:
                    raise RuntimeError('Stale worker status; reconnect after launch completes')
                record = read_json(root / f'worker{rank}.json')
                if state.get('state') == 'failed':
                    raise RuntimeError(f'GPU {rank}: {state.get("error")}; log: {record["log"]}')
                if state.get('state') != 'done' and not pid_alive(record['pid']):
                    raise RuntimeError(f'GPU {rank} exited; see {record["log"]}')
                if state.get('state') != 'done' and time.time() - state.get('heartbeat', 0) > 180:
                    raise RuntimeError(f'GPU {rank} heartbeat stale; see {record["log"]}')
                value = min(int(state.get('done_questions', 0)), totals[rank])
                done += value
                bars[rank].update(max(0, value - bars[rank].n))
                bars[rank].set_postfix(stage=state.get('stage'), layer=state.get('layer'), mode=schedule['mode'],
                                       K=run['experiment']['k'], batch=batch,
                                       batch_age=round(time.time() - state['batch_start']) if state.get('batch_start') else None)
            total.update(max(0, done - total.n))
            if (all(s.get('state') in ('ready', 'running', 'done') for s in states)
                    and not (root / 'attempts' / schedule['id'] / 'go.json').exists()):
                atomic_json(root / 'attempts' / schedule['id'] / 'go.json', dict(fingerprint=run['fingerprint']))
            if all(s.get('state') == 'done' for s in states):
                if all(not pid_alive(read_json(root / f'worker{r}.json')['pid']) for r in range(n)):
                    return
                if done_at is None:
                    done_at = time.time()
                if time.time() - done_at > 30:
                    raise RuntimeError('Workers published done but have not exited; inspect logs before reporting')
            time.sleep(poll_interval)
    except Exception as exc:
        # A wait-cell interrupt is BaseException and must leave workers running.
        atomic_json(root / 'attempts' / schedule['id'] / 'abort.json',
                    dict(error=f'{type(exc).__name__}: {exc}', fingerprint=run['fingerprint']))
        raise
    finally:
        for bar in bars:
            bar.close()
        total.close()
