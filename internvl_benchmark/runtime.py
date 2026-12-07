"""Durable two-GPU scheduling. Only complete, checksummed batches count as work."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from filelock import FileLock


from .config import TOP_K, CONFIGS, validate_top_k, validate_run_policy
from .store import read_json, atomic_json, identity, digest, read_jsonl

_PROCESSES = {}


def measurement_sources():
    from . import worker, cache
    root = Path(__file__).parent
    result = {name: digest(root/name) for name in ('adapter.py', 'preflight.py', 'inputs.py', 'config.py')}
    functions = {'worker:generate_for_config': worker.generate_for_config,
                 'worker:execute_config': worker.execute_config,
                 'runtime:batch_plan': batch_plan, 'runtime:shard_ranges': shard_ranges,
                 'runtime:committed_batches': committed_batches,
                 'cache:_project_native': cache._project_native, 'cache:frame_key': cache.frame_key}
    result.update({name: hashlib.sha256(inspect.getsource(function).encode()).hexdigest()
                   for name, function in functions.items()})
    return result


def measurement_versions():
    from importlib.metadata import version, PackageNotFoundError
    result = {}
    for name in ('torch', 'transformers', 'tokenizers', 'numpy', 'safetensors'):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def validate_run(config):
    validate_run_policy(config)
    if digest(config['artifacts']['inputs_file']) != config['measurement']['inputs_sha256']:
        raise ValueError('Prepared inputs changed')
    if measurement_sources() != config['measurement']['sources'] or measurement_versions() != config['measurement']['versions']:
        raise ValueError('Measurement sources or versions changed')
    return config


def shard_ranges(count):
    middle = (count + 1) // 2
    return [(0, middle), (middle, count)]


def batch_plan(config, rank, rows):
    start, end = shard_ranges(config['count'])[rank]
    size = config.get('batch_size', 16)
    return [rows[i:min(i + size, end)] for i in range(start, end, size)]


def batch_directory(config, rank, name):
    return Path(config['output']) / 'batches' / name / f'gpu{rank}'


def committed_batches(config, rank, name, rows):
    directory = batch_directory(config, rank, name)
    plan = batch_plan(config, rank, rows)
    result = []
    for path in sorted(directory.glob('*.json')):
        try:
            batch = read_json(path)
            checksum = batch.pop('sha256')
            index = batch['batch_index']
            expected = [r['sample_id'] for r in plan[index]]
            if (identity(batch) != checksum or batch['fingerprint'] != config['fingerprint']
                    or batch['rank'] != rank or batch['config'] != name
                    or [r['sample_id'] for r in batch['predictions']] != expected
                    or [r['row_index'] for r in batch['predictions']] != [r['row_index'] for r in plan[index]]
                    or [r['quota'] for r in batch['predictions']] != [r['quota'] for r in plan[index]]
                    or batch['workload'] != max(r['quota'] for r in plan[index])
                    or path.name != f'{index:06d}.json'):
                raise ValueError('identity mismatch')
            batch['sha256'] = checksum
            result.append(batch)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f'Invalid committed batch {path}: {exc}') from exc
    return result


def write_status(config, rank, value):
    atomic_json(Path(config['output']) / 'status' / f'gpu{rank}.json',
                dict(value, rank=rank, fingerprint=config['fingerprint'], heartbeat=time.time()))


def statuses(config):
    root = Path(config['output']) / 'status'
    return [read_json(root / f'gpu{rank}.json') if (root / f'gpu{rank}.json').exists() else {} for rank in range(2)]


def advance_barrier(config, name):
    states = statuses(config)
    for state in states:
        if state.get('state') == 'failed':
            raise RuntimeError(f"GPU {state['rank']} failed: {state.get('error')}; see worker log")
    command = Path(config['output']) / 'commands' / f'{name}.json'
    workers = [s.get('attempt') for s in states]
    if command.exists() and read_json(command).get('workers') == workers:
        return True
    if all(s.get('state') == 'ready' and s.get('config') == name for s in states):
        value = dict(action='start', started_at=time.time(), fingerprint=config['fingerprint'], workers=workers)
        atomic_json(command, value)
        atomic_json(Path(config['output']) / 'gates' / name / f'{time.time_ns()}.json', value)
        return True
    return False


def prepare_run(output, artifacts, cache_receipt, *, mode='auto', source_commit=None, source_sha256=None, top_k=TOP_K):
    validate_top_k(top_k)
    from .config import COUNT
    output = Path(output).resolve()
    rows = [json.loads(line) for line in Path(artifacts['inputs_file']).read_text(encoding='utf-8').splitlines()]
    if len(rows) != COUNT or len({r['sample_id'] for r in rows}) != COUNT:
        raise ValueError(f'Expected exactly {COUNT} unique prepared samples')
    if any('selection' in row and len(row['selection']) != top_k for row in rows):
        raise ValueError('Prepared selection length does not match top_k policy')
    if mode == 'measure':
        mode = 'fresh'
    if mode not in ('auto', 'fresh', 'resume'):
        raise ValueError('mode must be auto, fresh, or resume')
    measurement = dict(model_identity=artifacts['model_identity'],
                       inputs_sha256=digest(artifacts['inputs_file']),
                       cache_manifest=cache_receipt['manifest'],
                       sources=measurement_sources(), versions=measurement_versions(),
                       schema_version=2, top_k=top_k, count=COUNT, batch_size=16, configs=list(CONFIGS))
    config = dict(measurement=measurement, artifacts=artifacts, cache_receipt=cache_receipt,
                  source_commit=source_commit, source_sha256=source_sha256,
                  output=str(output), fingerprint=identity(measurement),
                  schema_version=2, top_k=top_k, count=COUNT, batch_size=16, configs=list(CONFIGS))
    path = output / 'run.json'
    with FileLock(str(output) + '.prepare.lock'):
        if path.exists():
            if mode == 'fresh':
                raise FileExistsError('Output already contains a run')
            validate_run_policy(read_json(path),top_k)
            if read_json(path)['fingerprint'] != config['fingerprint']:
                raise ValueError('Resume measurement identity mismatch')
            atomic_json(path, config)
        else:
            if mode == 'resume':
                raise FileNotFoundError(path)
            atomic_json(path, config)
    return path


def pid_alive(pid):
    try:
        if int(pid) in _PROCESSES:
            return _PROCESSES[int(pid)].poll() is None
        stat=Path(f'/proc/{int(pid)}/stat')
        if stat.exists() and stat.read_text().rsplit(')',1)[-1].split()[0]=='Z':
            return False
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def reap_completed_workers(config):
    """Reap our children so finished Linux zombies cannot block the next pull."""
    for rank in range(2):
        pidfile=Path(config['output'])/f'worker{rank}.json'
        if pidfile.exists():
            process=_PROCESSES.get(read_json(pidfile)['pid'])
            if process is not None:
                code=process.wait(timeout=30)
                if code!=0:raise RuntimeError(f'GPU {rank} worker exited with {code}; read its log')


def launch_workers(config_path):
    config_path = Path(config_path).resolve()
    config = validate_run(read_json(config_path))
    root = Path(config['output'])
    with FileLock(str(root / 'launch.lock')):
        cohort=[read_json(root/f'worker{rank}.json') if (root/f'worker{rank}.json').exists() else {} for rank in range(2)]
        live=[bool(record and pid_alive(record.get('pid'))) for record in cohort]
        if any(live) and not all(live):
            raise RuntimeError('Only one worker is still alive. Wait for it to stop after peer failure, '
                               'or stop the remaining worker, then relaunch both as one cohort; committed batches are preserved.')
        if all(live):
            if any(record.get('fingerprint')!=config['fingerprint'] for record in cohort):
                raise RuntimeError('Live worker cohort belongs to another measurement')
            return cohort
        rows = read_jsonl(config['artifacts']['inputs_file'])
        if all(len(committed_batches(config, rank, name, rows)) == len(batch_plan(config, rank, rows))
               for rank in range(2) for name in config['configs']):
            for rank in range(2):
                write_status(config, rank, dict(state='done', config='top_k'))
            return []
        records = []
        for rank in range(2):
            pidfile = root / f'worker{rank}.json'
            record = read_json(pidfile) if pidfile.exists() else {}
            if record and pid_alive(record.get('pid')):
                records.append(record)
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED='1')
            log = root / f'worker{rank}.log'
            write_status(config, rank, dict(state='loading', pid=None))
            with log.open('ab') as stream:
                process = subprocess.Popen([sys.executable, '-m', 'internvl_benchmark.worker',
                                            str(config_path), str(rank)], env=env,
                                           stdout=stream, stderr=subprocess.STDOUT,
                                           cwd=str(Path(__file__).resolve().parents[1]))
            _PROCESSES[process.pid] = process
            record = dict(pid=process.pid, rank=rank, fingerprint=config['fingerprint'], log=str(log), launched_at=time.time())
            atomic_json(pidfile, record)
            records.append(record)
        return records


def progress_snapshot(validated, state):
    progress = list(state.get('progress', {}).values())
    return dict(workload=max(sum(b['workload'] for b in validated), sum(p['workload'] for p in progress)),
                samples=max(sum(len(b['predictions']) for b in validated), sum(p['samples'] for p in progress)),
                batches=max(len(validated), sum(p.get('batches', 0) for p in progress)))


def active_generation_phase(config, states):
    for name in config['configs']:
        gate = Path(config['output']) / 'commands' / f'{name}.json'
        eligible = (any(s.get('state') == 'running' and s.get('config') == name for s in states) or
                    all(s.get('state') == 'ready' and s.get('config') == name for s in states))
        if eligible and gate.exists():
            command = read_json(gate)
            if command.get('workers') == [s.get('attempt') for s in states]:
                return name, command['started_at']
    return None


def wait_workers(config_path, poll_interval=1):
    from tqdm.auto import tqdm
    config = read_json(config_path)
    rows = read_jsonl(config['artifacts']['inputs_file'])
    validated = [[b for name in config['configs'] for b in committed_batches(config, rank, name, rows)] for rank in range(2)]
    phase_totals = [sum(max(r['quota'] for r in batch) for batch in batch_plan(config, rank, rows)) for rank in range(2)]
    totals = [value * len(config['configs']) for value in phase_totals]
    bars, totalbar, preparation, phase = [], None, None, None
    preparation_start = time.time()
    try:
        while True:
            states = statuses(config)
            for rank, state in enumerate(states):
                pidfile = Path(config['output']) / f'worker{rank}.json'
                if (state.get('state') != 'done' and pidfile.exists()
                        and time.time() - read_json(pidfile).get('launched_at', 0) > 10
                        and not pid_alive(read_json(pidfile)['pid'])):
                    raise RuntimeError(f'GPU {rank} worker exited; see worker{rank}.log')
                if state and state.get('state') != 'done' and time.time() - state['heartbeat'] > 120:
                    raise RuntimeError(f'GPU {rank} heartbeat stale; see worker log')
            for name in config['configs']:
                advance_barrier(config, name)
            snapshots = [progress_snapshot(validated[rank], state) for rank, state in enumerate(states)]
            complete = all(s.get('state') == 'done' for s in states)
            next_phase = ('complete', None) if complete else active_generation_phase(config, states)
            if next_phase != phase:
                for bar in bars:
                    bar.close()
                bars = []
                phase = next_phase
            if phase is None:
                if preparation is None:
                    preparation_start = time.time()
                    preparation = tqdm(total=None, desc='Preparing GPUs', unit='s',
                                       bar_format='{desc} | elapsed {elapsed} | {postfix}')
                preparation.update(max(0, time.time()-preparation_start-preparation.n))
                preparation.set_postfix({f'GPU {rank}': f"{state.get('config', '')} {state.get('stage', state.get('state', 'starting'))} heartbeat {max(0,time.time()-state.get('heartbeat',time.time())):.0f}s"
                                         for rank, state in enumerate(states)})
            else:
                if preparation is not None:
                    preparation.close()
                    preparation = None
                name = phase[0]
                if complete:
                    phase_snapshots = snapshots
                    current_totals = totals
                else:
                    phase_snapshots = [progress_snapshot([b for b in validated[rank] if b['config'] == name],
                                       dict(progress={name:state.get('progress', {}).get(name, dict(workload=0,samples=0,batches=0))}))
                                       for rank, state in enumerate(states)]
                    current_totals = phase_totals
                if not bars:
                    bars = [tqdm(total=current_totals[rank], initial=phase_snapshots[rank]['workload'],
                                 desc=f'GPU {rank} {name} generation iterations (ETA approx)') for rank in range(2)]
                if totalbar is None:
                    totalbar = tqdm(total=sum(totals), initial=sum(v['workload'] for v in snapshots),
                                    desc='Workflow generation iterations (ETA estimated)')
                for rank, bar in enumerate(bars):
                    state, snapshot = states[rank], phase_snapshots[rank]
                    bar.update(snapshot['workload'] - bar.n)
                    age = max(0, time.time() - state['batch_started_at']) if state.get('state') == 'running' and state.get('batch_started_at') else 0
                    bar.set_postfix(samples=snapshot['samples'], batches=snapshot['batches'],
                                    quota=state.get('quota'), batch_age=f'{age:.0f}s')
            if totalbar is not None:
                totalbar.update(sum(v['workload'] for v in snapshots) - totalbar.n)
            if complete:
                for rank in range(2):
                    for name in config['configs']:
                        if len(committed_batches(config, rank, name, rows)) != len(batch_plan(config, rank, rows)):
                            raise ValueError('Worker done with incomplete committed batches')
                reap_completed_workers(config)
                return dict(states=states, output=config['output'])
            time.sleep(poll_interval)
    finally:
        for bar in bars + ([totalbar] if totalbar is not None else []) + ([preparation] if preparation is not None else []):
            bar.close()
