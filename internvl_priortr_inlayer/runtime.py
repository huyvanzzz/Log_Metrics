"""Controller for dual-GPU in-layer PriorTR benchmark: GPU 0 = priortr_s, GPU 1 = posterior_p."""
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
from internvl_priortr_benchmark.runtime import _model_for_export
from .config import COUNT, GENERATION, METRICS, build_dual_schedule, validate_options
from .state import BatchStore, initialize, read_run

_PROCESSES = {}


def execution_identity():
    root = Path(__file__).resolve().parents[1]
    files = [f'internvl_priortr_inlayer/{n}.py' for n in ('config', 'data', 'state', 'engine', 'worker', 'runtime')]
    files += ['internvl_online_pruning/engine.py', 'internvl_benchmark/adapter.py', 'internvl_analysis/parity.py']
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


def _config_complete(root, run, metric, layer):
    store = BatchStore(root, run, metric, layer)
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
        if not all(_config_complete(root, run, m, l) for m in METRICS for l in chosen):
            raise ValueError('Report requires completed requested configs for both priortr_s and posterior_p')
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
    return 'report' if all(_config_complete(root, run, m, l) for m in METRICS for l in layers) else 'resume'


def prepare_run(output, *, layer_ids, top_k=64, batch_size=8, score_input='', projected_cache_input='',
                merged_model_input='', base_input='', prepared_input='', mode='auto', source_identity=None):
    layers, k, batch = validate_options(layer_ids, top_k, batch_size)
    root = Path(output).resolve()
    resolved = resolve_mode(root, mode, layers, k, batch)
    if resolved == 'report':
        ensure_idle(root)
        atomic_json(root / 'requested.json', dict(layers=layers, metrics=list(METRICS), mode='report'))
        return root / 'run.json'
    ensure_idle(root)
    if (root / 'run.json').exists():
        assert_execution(read_run(root))
    from .data import align_rows, open_dual_exports, save_metric_selection
    exports = open_dual_exports(score_input, progress=True)
    primary = exports[METRICS[0]]
    measurement = primary.measurement
    from internvl_analysis.cache import cache_identity, validate_analysis_cache
    from internvl_analysis.runtime import find_cache
    cache = validate_analysis_cache(find_cache(projected_cache_input), model_identity=measurement['model']['base'])
    if cache_identity(cache) != measurement['cache']:
        raise ValueError('Cache identity differs from the PriorTR score producer')
    root.mkdir(parents=True, exist_ok=True)
    execution, artifacts = _model_for_export(primary, root, merged_model_input, base_input, prepared_input)
    from internvl_analysis.inputs import prepare_test_inputs
    rows = prepare_test_inputs(artifacts, cache)
    align_rows(rows, primary.manifest)
    from internvl_benchmark.scoring import metric_preflight
    scoring = metric_preflight()
    exp = dict(count=COUNT, k=k, batch_size=batch, metrics=list(METRICS), generation=GENERATION,
               model=measurement['model'], export_fingerprint=primary.manifest['fingerprint'],
               score_sha256={m: exports[m].score_sha256 for m in METRICS},
               cache=cache_identity(cache), prepared=measurement['prepared'], mapping=identity(rows),
               execution=execution_identity(), selection='global_stable_descending_score_original_order',
               prune='inlayer_after_L_before_L_plus_1_original_rope')
    initialize(root, exp, rows, layers, resolved)
    for m in METRICS:
        for layer in layers:
            save_metric_selection(root, exports[m], layer, k)
    atomic_json(root / 'execution.json', dict(model_dir=execution['model_dir'], is_merged=execution['is_merged'], cache_receipt=cache))
    atomic_json(root / 'requested.json', dict(layers=layers, metrics=list(METRICS), mode=resolved))
    atomic_json(root / 'provenance.json', dict(source=source_identity or {}, score_path=str(primary.path),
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
            ranks = [a['rank'] for a in old.get('assignments', [])]
            records = [read_json(root / f'worker{r}.json') for r in ranks if (root / f'worker{r}.json').exists()]
            live = [r for r in records if r.get('attempt') == old['id'] and pid_alive(r['pid'])]
            if live:
                if old['layers'] != layers:
                    raise RuntimeError('Cannot change a live schedule')
                return old
        ensure_idle(root)
        pending_by_metric = {m: [l for l in layers if not _config_complete(root, run, m, l)] for m in METRICS}
        plan = build_dual_schedule(pending_by_metric)
        if not plan['assignments']:
            empty = dict(id=None, mode='empty', assignments=[], layers=layers)
            atomic_json(active, empty)
            return empty
        if not (root / 'execution.json').exists():
            raise ValueError('Prepare artifacts before launch')
        schedule = dict(id=uuid.uuid4().hex, created_at=time.time(), layers=layers,
                        fingerprint=run['fingerprint'], **plan)
        attempt = root / 'attempts' / schedule['id']
        atomic_json(attempt / 'schedule.json', schedule)
        atomic_json(active, schedule)
        registry = Path(tempfile.gettempdir()) / 'internvl-topk-processes'
        registry.mkdir(parents=True, exist_ok=True)
        launched = []
        source = Path(__file__).resolve().parents[1]
        try:
            for entry in schedule['assignments']:
                rank = entry['rank']
                metric = entry['metric']
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED='1')
                env['PYTHONPATH'] = str(source) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
                log = attempt / f'worker{rank}.log'
                atomic_json(root / f'status{rank}.json', dict(rank=rank, metric=metric, attempt=schedule['id'],
                                                              state='launched', heartbeat=time.time(), processed=0,
                                                              done_questions=0, completed_layers=[]))
                with log.open('ab') as stream:
                    p = subprocess.Popen([sys.executable, '-m', 'internvl_priortr_inlayer.worker',
                                          '--output', str(root), '--rank', str(rank), '--attempt', schedule['id']],
                                         cwd=str(source), env=env, stdout=stream, stderr=subprocess.STDOUT)
                _PROCESSES[p.pid] = p
                launched.append(p)
                record = dict(pid=p.pid, rank=rank, metric=metric, attempt=schedule['id'], log=str(log), output=str(root))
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


def wait_workers(path, poll_interval=1):
    from tqdm.auto import tqdm
    root = Path(path).resolve().parent
    run = read_run(root)
    if not (root / 'active.json').exists():
        return
    schedule = read_json(root / 'active.json')
    assignments = schedule.get('assignments', [])
    if not assignments:
        return
    count = run['experiment']['count']
    bars = {
        a['rank']: tqdm(total=count * len(a['layers']), desc=f"GPU {a['rank']} ({a['metric']})",
                        unit='question', position=pos)
        for pos, a in enumerate(assignments)
    }
    total_bar = tqdm(total=sum(count * len(a['layers']) for a in assignments),
                     desc='Total committed', unit='question', position=len(assignments))
    done_at = None
    try:
        while True:
            states = {a['rank']: read_json(root / f'status{a["rank"]}.json') for a in assignments}
            done = 0
            for a in assignments:
                rank = a['rank']
                state = states[rank]
                if state.get('attempt') != schedule['id']:
                    raise RuntimeError('Stale worker status; reconnect after launch completes')
                record = read_json(root / f'worker{rank}.json')
                if state.get('state') == 'failed':
                    raise RuntimeError(f'GPU {rank} ({a["metric"]}): {state.get("error")}; log: {record["log"]}')
                if state.get('state') != 'done' and not pid_alive(record['pid']):
                    raise RuntimeError(f'GPU {rank} ({a["metric"]}) exited; see {record["log"]}')
                if state.get('state') != 'done' and time.time() - state.get('heartbeat', 0) > 180:
                    raise RuntimeError(f'GPU {rank} ({a["metric"]}) heartbeat stale; see {record["log"]}')
                limit = count * len(a['layers'])
                value = min(int(state.get('done_questions', 0)), limit)
                done += value
                bars[rank].update(max(0, value - bars[rank].n))
                bars[rank].set_postfix(stage=state.get('stage'), layer=state.get('layer'),
                                       K=run['experiment']['k'], batch=run['experiment']['batch_size'],
                                       batch_age=round(time.time() - state['batch_start']) if state.get('batch_start') else None)
            total_bar.update(max(0, done - total_bar.n))
            if (all(s.get('state') in ('ready', 'running', 'done') for s in states.values())
                    and not (root / 'attempts' / schedule['id'] / 'go.json').exists()):
                atomic_json(root / 'attempts' / schedule['id'] / 'go.json', dict(fingerprint=run['fingerprint']))
            if all(s.get('state') == 'done' for s in states.values()):
                if all(not pid_alive(read_json(root / f'worker{a["rank"]}.json')['pid']) for a in assignments):
                    return
                if done_at is None:
                    done_at = time.time()
                if time.time() - done_at > 30:
                    raise RuntimeError('Workers published done but have not exited; inspect logs before reporting')
            time.sleep(poll_interval)
    except Exception as exc:
        atomic_json(root / 'attempts' / schedule['id'] / 'abort.json',
                    dict(error=f'{type(exc).__name__}: {exc}', fingerprint=run['fingerprint']))
        raise
    finally:
        for bar in bars.values():
            bar.close()
        total_bar.close()
