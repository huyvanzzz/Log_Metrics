"""Controller: validate once, persist relocatable state, schedule two GPU workers, CLI entry point."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid
from filelock import FileLock
from internvl_benchmark.store import atomic_json, digest, identity, read_json, read_jsonl
from internvl_analysis.checkpoint import _PROCESSES
from .config import COUNT, GENERATION, METHODS, build_schedule, validate_options
from .state import BatchStore, initialize, read_run

POLICY = 'baseline-bench-physical-prune-original-rope-fp16-natural-eos-v1'
CONFIG_NAMES = [m['name'] for m in METHODS]


def execution_identity():
    """Hash of every source file that can change a prediction (scoring code is identified at scoring time)."""
    root = Path(__file__).resolve().parents[1]
    files = [f'internvl_baseline_bench/{n}.py' for n in
             ('config', 'artifacts', 'engine', 'selection', 'state', 'worker', 'preflight', 'runtime')]
    files += [f'internvl_online_pruning/{n}.py' for n in ('config', 'artifacts', 'engine', 'selection', 'preflight', 'worker')]
    files += ['internvl_benchmark/adapter.py', 'internvl_benchmark/preflight.py', 'internvl_benchmark/cache.py',
              'internvl_benchmark/inputs.py', 'internvl_analysis/parity.py', 'internvl_analysis/inputs.py',
              'internvl_analysis/cache.py', 'internvl_analysis/checkpoint.py', 'internvl_lora/inputs.py',
              'internvl_lora/cache.py', 'internvl_compact_checks/artifacts.py', 'internvl_topk_benchmark/config.py']
    return dict(sources={n: digest(root / n) for n in files},
                versions={n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'tokenizers', 'numpy', 'safetensors')})


def assert_execution(run):
    if run['experiment']['execution'] != execution_identity():
        raise ValueError('Inference code/library identity changed; choose a new output root')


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
            raise RuntimeError('Worker still running; reconnect with wait_workers, do not change the schedule')
    from scripts.kaggle_source_setup import ensure_no_workers
    ensure_no_workers([root])


def _complete(root, run, config):
    return BatchStore(root, run, config).is_complete()


def _prepare_run(output, configs, adapter_repo, adapter_revision, merged_model_input, projected_cache_input,
                 base_input, prepared_input, batch_size, mode, source_identity):
    configs = validate_options(configs, batch_size)
    if mode not in ('auto', 'measure', 'resume', 'report'):
        raise ValueError('Unknown RUN_MODE')
    root = Path(output).resolve()
    old = read_run(root) if (root / 'run.json').exists() else None
    ensure_idle(root)
    if old and mode == 'measure':
        raise FileExistsError('Run exists; use auto/resume or a new output root')
    if not old and mode in ('resume', 'report'):
        raise FileNotFoundError('No run to resume')
    if old and mode != 'report' and old['experiment']['batch_size'] != batch_size:
        raise ValueError('Batch size changed; choose a new output root')
    if mode == 'report' or (old and mode == 'auto' and all(_complete(root, old, c) for c in configs)):
        if not all(_complete(root, old, c) for c in configs):
            raise ValueError('Every requested configuration must complete before reporting')
        atomic_json(root / 'requested.json', dict(configs=configs, mode='report'))
        return root / 'run.json'
    if old:
        assert_execution(old)
    from .artifacts import resolve_inputs, signature
    root.mkdir(parents=True, exist_ok=True)
    rows, source, execution = resolve_inputs(
        root, adapter_repo=adapter_repo, adapter_revision=adapter_revision, merged_model_input=merged_model_input,
        projected_cache_input=projected_cache_input, base_input=base_input, prepared_input=prepared_input)
    experiment = dict(count=COUNT, batch_size=batch_size, generation=GENERATION, methods=list(METHODS), source=source,
                      mapping=identity(rows), execution=execution_identity(), policy=POLICY)
    run = initialize(root, experiment, rows, 'resume' if old else 'measure')
    execution['verified_files'][str(root / 'inputs.jsonl')] = dict(
        sha256=digest(root / 'inputs.jsonl'), signature=signature(root / 'inputs.jsonl'))
    atomic_json(root / 'execution.json', execution)
    run['execution_sha256'] = digest(root / 'execution.json')
    atomic_json(root / 'run.json', run)
    atomic_json(root / 'requested.json', dict(configs=configs, mode='resume' if old else 'measure'))
    atomic_json(root / 'provenance.json', dict(source_identity=source_identity or {}, source=source))
    return root / 'run.json'


def prepare_run(output, configs=tuple(CONFIG_NAMES), adapter_repo='', adapter_revision='', merged_model_input='',
                projected_cache_input='', base_input='', prepared_input='', batch_size=8, mode='auto',
                source_identity=None):
    root = Path(output).resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root) + '.controller-prepare.lock', timeout=0):
        return _prepare_run(output, list(configs), adapter_repo, adapter_revision, merged_model_input,
                            projected_cache_input, base_input, prepared_input, batch_size, mode, source_identity)


def launch_workers(path):
    root = Path(path).resolve().parent
    run = read_run(root)
    assert_execution(run)
    requested = read_json(root / 'requested.json')['configs']
    with FileLock(str(root / 'launch.lock'), timeout=0):
        active = root / 'active.json'
        if active.exists():
            old = read_json(active)
            records = [read_json(root / f'worker{r}.json') for r in map(int, old['assignments'])
                       if (root / f'worker{r}.json').exists()]
            if any(r.get('attempt') == old['id'] and pid_alive(r['pid']) for r in records):
                if old['configs'] != requested:
                    raise RuntimeError('Cannot change a live schedule')
                return old
        ensure_idle(root)
        pending = [c for c in requested if not _complete(root, run, c)]
        if not pending:
            return dict(id=None, assignments={}, configs=requested)
        if not (root / 'execution.json').exists():
            raise ValueError('Prepare artifacts before launch')
        from .artifacts import assert_execution_receipt
        assert_execution_receipt(root, run)
        plan = build_schedule(pending, run['experiment']['count'], run['experiment']['batch_size'])
        schedule = dict(id=uuid.uuid4().hex, created_at=time.time(), configs=requested, mode=plan['mode'],
                        assignments={str(rank): tasks for rank, tasks in enumerate(plan['tasks']) if tasks},
                        fingerprint=run['fingerprint'])
        attempt = root / 'attempts' / schedule['id']
        atomic_json(attempt / 'schedule.json', schedule)
        atomic_json(active, schedule)
        registry = Path(tempfile.gettempdir()) / 'internvl-analysis-processes'
        registry.mkdir(parents=True, exist_ok=True)
        launched = []
        try:
            for rank in map(int, schedule['assignments']):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED='1')
                source = Path(__file__).resolve().parents[1]
                env['PYTHONPATH'] = str(source) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
                log = attempt / f'worker{rank}.log'
                atomic_json(root / f'status{rank}.json', dict(rank=rank, attempt=schedule['id'], state='launched',
                                                              heartbeat=time.time(), completed=[]))
                with log.open('ab') as stream:
                    process = subprocess.Popen(
                        [sys.executable, '-m', 'internvl_baseline_bench.worker', '--output', str(root),
                         '--rank', str(rank), '--attempt', schedule['id']],
                        cwd=str(source), env=env, stdout=stream, stderr=subprocess.STDOUT)
                _PROCESSES[process.pid] = process
                launched.append(process)
                record = dict(pid=process.pid, rank=rank, attempt=schedule['id'], log=str(log), output=str(root))
                atomic_json(root / f'worker{rank}.json', record)
                atomic_json(registry / f'worker-{process.pid}.json', record)
        except BaseException:
            for process in launched:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            raise
        return schedule


def wait_workers(path, poll_interval=1):
    from tqdm.auto import tqdm
    root = Path(path).resolve().parent
    run = read_run(root)
    if not (root / 'active.json').exists():
        return
    schedule = read_json(root / 'active.json')
    ranks = list(map(int, schedule['assignments']))
    bars = {r: tqdm(total=None, desc=f'GPU {r}', unit='question') for r in ranks}
    current, done_at = {}, None
    try:
        while True:
            states = []
            for rank in ranks:
                state, record = read_json(root / f'status{rank}.json'), read_json(root / f'worker{rank}.json')
                states.append(state)
                if state.get('attempt') != schedule['id']:
                    raise RuntimeError('Stale worker attempt')
                if state.get('state') == 'failed':
                    raise RuntimeError(f'GPU {rank}: {state.get("error")}; log: {record["log"]}')
                if state.get('state') != 'done' and not pid_alive(record['pid']):
                    state = read_json(root / f'status{rank}.json')
                    states[-1] = state
                    if state.get('state') != 'done':
                        raise RuntimeError(f'GPU {rank} exited; see {record["log"]}')
                if state.get('state') != 'done' and time.time() - state.get('heartbeat', 0) > 180:
                    raise RuntimeError('Worker heartbeat stale')
                if state.get('remaining') is not None and current.get(rank) != (state.get('config'), state['remaining']):
                    current[rank] = (state.get('config'), state['remaining'])
                    bars[rank].reset(total=state['remaining'])
                bars[rank].update(max(0, state.get('new_processed', 0) - bars[rank].n))
                bars[rank].set_postfix(stage=state.get('stage'), config=state.get('config'),
                                       batch=run['experiment']['batch_size'], done=state.get('completed'))
            if all(s.get('state') == 'done' for s in states):
                if all(not pid_alive(read_json(root / f'worker{r}.json')['pid']) for r in ranks):
                    return
                done_at = done_at or time.time()
                if time.time() - done_at > 30:
                    raise RuntimeError('Workers reported done but did not exit')
            time.sleep(poll_interval)
    except Exception as exc:
        atomic_json(root / 'attempts' / schedule['id'] / 'abort.json', dict(error=str(exc), fingerprint=run['fingerprint']))
        raise
    finally:
        for bar in bars.values():
            bar.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog='python -m internvl_baseline_bench', description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'run', 'report', 'auto'))
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--configs', nargs='+', default=list(CONFIG_NAMES), choices=CONFIG_NAMES)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--adapter-repo', default='')
    parser.add_argument('--adapter-revision', default='')
    parser.add_argument('--merged-model-input', default='')
    parser.add_argument('--projected-cache-input', default='')
    parser.add_argument('--prepared-input', default='')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_config = args.output_root / 'run.json'
    if args.mode in ('prepare', 'auto'):
        run_config = prepare_run(args.output_root, args.configs, args.adapter_repo, args.adapter_revision,
                                 args.merged_model_input, args.projected_cache_input, '', args.prepared_input,
                                 args.batch_size, 'auto')
    if args.mode in ('run', 'auto'):
        launch_workers(run_config)
        wait_workers(run_config)
    if args.mode in ('report', 'auto'):
        print(finalize_results(run_config))
        scores = score_results(run_config)
        print(scores['directory'])
        print(bundle_results(run_config))
    return 0


from .reporting import bundle_results, finalize_results, score_results  # noqa: E402,F401  (public re-export)
