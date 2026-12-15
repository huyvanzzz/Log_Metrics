"""Two-GPU stage orchestration shared by the train and benchmark stages (one config per GPU).

Follows the reconnectable controller/worker pattern of internvl_topk_benchmark/internvl_sum24: rerunning a wait cell
reconnects, a KeyboardInterrupt leaves workers running, and only Exception aborts the attempt."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from filelock import FileLock
from internvl_benchmark.store import atomic_json, read_json
# Shared registry on purpose: scripts/kaggle_source_setup.ensure_no_workers already inspects these.
from internvl_topk_benchmark.runtime import pid_alive, _PROCESSES

REGISTRY = 'internvl-topk-processes'


def stage_folder(root, stage):
    return Path(root) / 'stages' / stage


def ensure_idle(root):
    root = Path(root)
    for path in root.glob('stages/*/worker[01].json'):
        if pid_alive(read_json(path)['pid']):
            raise RuntimeError('Workers still running; reconnect with the wait cell')
    from scripts.kaggle_source_setup import ensure_no_workers
    ensure_no_workers([root])


def launch(root, stage, run, *, module, participants, extra=None):
    """Start one worker per participating rank (CUDA_VISIBLE_DEVICES=rank). Reuses a live schedule."""
    root = Path(root)
    folder = stage_folder(root, stage)
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / 'launch.lock'), timeout=0):
        active = folder / 'active.json'
        if active.exists():
            old = read_json(active)
            live = [read_json(folder / f'worker{r}.json') for r in old['participants'] if (folder / f'worker{r}.json').exists()]
            if any(r.get('attempt') == old['id'] and pid_alive(r['pid']) for r in live):
                if old['fingerprint'] != run['fingerprint']:
                    raise RuntimeError('A live schedule belongs to another run identity')
                return old
        ensure_idle(root)
        schedule = dict(id=uuid.uuid4().hex, stage=stage, participants=list(participants), fingerprint=run['fingerprint'],
                        extra=extra or {})
        attempt = folder / 'attempts' / schedule['id']
        atomic_json(attempt / 'schedule.json', schedule)
        atomic_json(active, schedule)
        registry = Path(tempfile.gettempdir()) / REGISTRY
        registry.mkdir(parents=True, exist_ok=True)
        launched = []
        source = Path(__file__).resolve().parents[1]
        try:
            for rank in participants:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED='1')
                env['PYTHONPATH'] = str(source) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
                log = attempt / f'worker{rank}.log'
                atomic_json(folder / f'status{rank}.json', dict(attempt=schedule['id'], state='launched', stage='loading',
                                                                processed=0, heartbeat=time.time()))
                options = dict(cwd=str(source), env=env, stderr=subprocess.STDOUT)
                if os.name == 'nt':
                    options['creationflags'] = subprocess.CREATE_NO_WINDOW
                with log.open('ab') as stream:
                    process = subprocess.Popen([sys.executable, '-m', module, '--output', str(root), '--rank', str(rank),
                                                '--attempt', schedule['id']], stdout=stream, **options)
                _PROCESSES[process.pid] = process
                launched.append(process)
                record = dict(pid=process.pid, rank=rank, attempt=schedule['id'], log=str(log), output=str(folder))
                atomic_json(folder / f'worker{rank}.json', record)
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


def wait(root, stage, run, *, totals, labels, complete, poll=1.0):
    """Reconnectable progress bars; raises on a failed/dead/stale worker. `complete()` confirms durable receipts."""
    from tqdm.auto import tqdm
    root = Path(root)
    folder = stage_folder(root, stage)
    if not (folder / 'active.json').exists():
        return
    schedule = read_json(folder / 'active.json')
    participants = schedule['participants']
    if schedule['fingerprint'] != run['fingerprint']:
        raise RuntimeError('Schedule identity differs from the run')
    bars = {r: tqdm(total=totals[r], desc=f'GPU{r} {labels[r]}', unit='step', position=i,
                    bar_format='{desc}: {n_fmt}/{total_fmt} |{bar}| {postfix}') for i, r in enumerate(participants)}
    for rank in participants:
        tqdm.write(f'GPU{rank} {stage} log: ' + read_json(folder / f'worker{rank}.json')['log'])
    done_at = None
    try:
        while True:
            states = []
            for rank in participants:
                state = read_json(folder / f'status{rank}.json')
                record = read_json(folder / f'worker{rank}.json')
                states.append(state)
                if state.get('attempt') != schedule['id'] or record.get('attempt') != schedule['id']:
                    raise RuntimeError('Stale worker status; rerun after the launch cell finishes')
                if state['state'] == 'failed':
                    raise RuntimeError(f'GPU{rank}: {state.get("error")}; log: {record["log"]}')
                if state['state'] != 'done':
                    if not pid_alive(record['pid']):
                        raise RuntimeError(f'GPU{rank} exited; log: {record["log"]}')
                    if time.time() - state['heartbeat'] > 180:
                        raise RuntimeError(f'GPU{rank} heartbeat stale; log: {record["log"]}')
                bar = bars[rank]
                bar.update(max(0, min(totals[rank], state.get('processed', 0)) - bar.n))
                bar.set_postfix({k: state[k] for k in ('stage', 'detail') if state.get(k) is not None}, refresh=True)
            if all(s['state'] == 'done' for s in states):
                if not complete():
                    raise RuntimeError('Workers reported done but durable receipts are incomplete')
                if all(not pid_alive(read_json(folder / f'worker{r}.json')['pid']) for r in participants):
                    return
                done_at = done_at or time.time()
                if time.time() - done_at > 30:
                    raise RuntimeError('Done workers did not exit')
            time.sleep(poll)
    except Exception as exc:
        # KeyboardInterrupt is a BaseException and deliberately leaves workers running for reconnection.
        atomic_json(folder / 'attempts' / schedule['id'] / 'abort.json', dict(error=str(exc)))
        raise
    finally:
        for bar in bars.values():
            bar.close()


def check_attempt(root, stage, rank, attempt):
    """Worker-side guard: superseded, aborted, or a peer failed/stalled/vanished."""
    folder = stage_folder(root, stage)
    schedule = read_json(folder / 'active.json')
    if schedule['id'] != attempt:
        raise RuntimeError('Attempt superseded')
    abort = folder / 'attempts' / attempt / 'abort.json'
    if abort.exists():
        raise RuntimeError('Stage aborted: ' + read_json(abort)['error'])
    for peer in schedule['participants']:
        if peer == rank or not (folder / f'status{peer}.json').exists():
            continue
        state = read_json(folder / f'status{peer}.json')
        if state['attempt'] != attempt:
            raise RuntimeError('Peer status belongs to another attempt')
        if state['state'] == 'failed':
            raise RuntimeError(f'GPU{peer} failed: {state.get("error")}')
        if state['state'] != 'done':
            if time.time() - state['heartbeat'] > 180:
                raise RuntimeError(f'GPU{peer} heartbeat stale')
            record = folder / f'worker{peer}.json'
            if record.exists():
                peer_record = read_json(record)
                if peer_record.get('attempt') == attempt and not pid_alive(peer_record['pid']):
                    raise RuntimeError(f'GPU{peer} exited abruptly')


def ready_barrier(root, stage, rank, attempt, fingerprint, schedule, check, *, timeout=3600):
    folder = stage_folder(root, stage) / 'attempts' / attempt
    atomic_json(folder / f'ready{rank}.json', dict(fingerprint=fingerprint))
    started = time.monotonic()
    while True:
        check()
        ready = True
        for peer in schedule['participants']:
            path = folder / f'ready{peer}.json'
            if not path.exists():
                ready = False
            elif read_json(path)['fingerprint'] != fingerprint:
                raise ValueError('Readiness identity mismatch')
        if ready:
            return
        if time.monotonic() - started > timeout:
            raise RuntimeError('Readiness barrier timed out')
        time.sleep(1)


def worker_session(root, stage, rank, attempt, body, *, run_reader):
    """Common worker shell: lock, status JSON with a 5 s heartbeat, failure marking. `body(run, schedule, update, check)`."""
    root = Path(root)
    folder = stage_folder(root, stage)
    run = run_reader(root)
    schedule = read_json(folder / 'attempts' / attempt / 'schedule.json')
    if rank not in schedule['participants'] or schedule['fingerprint'] != run['fingerprint']:
        raise ValueError('Worker not scheduled for this run')
    status = dict(attempt=attempt, state='loading', stage='loading', processed=0, heartbeat=time.time())
    with FileLock(str(folder / f'worker{rank}.lock'), timeout=0):
        stop = threading.Event()
        lock = threading.Lock()

        def update(**values):
            with lock:
                status.update(values, heartbeat=time.time())
                atomic_json(folder / f'status{rank}.json', status)

        def beat():
            while not stop.wait(5):
                update()

        update()
        thread = threading.Thread(target=beat, daemon=True)
        thread.start()
        try:
            body(run, schedule, update, lambda: check_attempt(root, stage, rank, attempt))
        except BaseException as exc:
            update(state='failed', stage='failed', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            stop.set()
            thread.join(timeout=6)
