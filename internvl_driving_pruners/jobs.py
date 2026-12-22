"""Generic one-process-per-GPU launcher with heartbeats, used by every notebook stage.

Layout under a job directory `root`:
  job.json            what to run (kind + per-rank work); written by the controller
  attempts/<id>/      worker logs of one launch
  status<r>.json      heartbeat/progress written by worker r
  worker<r>.json      pid record
Interrupting `wait` never kills workers; calling `launch` again while workers are alive
reconnects instead of starting duplicates.
"""
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from internvl_benchmark.store import atomic_json, read_json

_PROCESSES = {}


def pid_alive(pid):
    if pid in _PROCESSES:
        return _PROCESSES[pid].poll() is None
    stat = Path(f'/proc/{pid}/stat')
    if stat.exists():
        try:
            if stat.read_text().rsplit(')', 1)[1].split()[0] == 'Z':
                return False
        except (OSError, IndexError):
            pass
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def live_workers(root):
    root = Path(root)
    result = []
    for path in sorted(root.glob('worker*.json')):
        record = read_json(path)
        if pid_alive(record['pid']):
            result.append(record)
    return result


def _all_done(root, records):
    """True if every given worker reported state 'done' for the current job."""
    try:
        job = read_json(Path(root) / 'job.json')['id']
        states = [read_json(Path(root) / f"status{r['rank']}.json") for r in records]
    except (OSError, ValueError, KeyError):
        return False
    return all(s.get('job') == job and s.get('state') == 'done' for s in states)


def await_exit(root, timeout=180, poll_interval=1):
    """Wait until the workers of a finished job have exited (they write 'done', then release the GPU and exit).

    A worker still alive after `timeout` seconds with its results committed is terminated; only processes this
    package started (pid records in `root`) are touched. Returns the number of workers that had to be terminated.
    """
    root = Path(root)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not live_workers(root):
            return 0
        time.sleep(poll_interval)
    stuck = live_workers(root)
    if stuck and not _all_done(root, stuck):
        raise RuntimeError('Workers still running after the job finished; inspect them before relaunching')
    import signal
    for record in stuck:
        try:
            os.kill(record['pid'], signal.SIGTERM)
        except OSError:
            pass
        process = _PROCESSES.get(record['pid'])
        if process is not None:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
    return len(stuck)


def launch(root, kind, work, *, extra=None, gpus=None):
    """Start one worker per entry of `work` (list per rank). Reconnects if already running.
    `gpus[rank]` is the GPU of each worker (default: GPU = rank)."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    alive = live_workers(root)
    if alive and _all_done(root, alive):
        await_exit(root)  # previous job finished; its processes are only shutting down
        alive = live_workers(root)
    if alive:
        job = read_json(root / 'job.json')
        if job['kind'] != kind or job['work'] != work:
            raise RuntimeError('Workers of a different job are still running; wait for them or restart the kernel')
        return job
    for path in list(root.glob('status*.json')) + list(root.glob('worker*.json')):
        path.unlink()
    job = dict(id=uuid.uuid4().hex, kind=kind, work=work, extra=extra or {}, created_at=time.time())
    attempt = root / 'attempts' / job['id']
    attempt.mkdir(parents=True, exist_ok=True)
    atomic_json(root / 'job.json', job)
    source = Path(__file__).resolve().parents[1]
    for rank in range(len(work)):
        gpu = rank if gpus is None else gpus[rank]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1')
        env['PYTHONPATH'] = str(source) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        atomic_json(root / f'status{rank}.json', dict(rank=rank, job=job['id'], state='launched', heartbeat=time.time()))
        log = attempt / f'worker{rank}.log'
        with log.open('ab') as stream:
            p = subprocess.Popen([sys.executable, '-m', 'internvl_driving_pruners.worker', '--root', str(root),
                                  '--rank', str(rank), '--job', job['id']], cwd=str(source), env=env,
                                 stdout=stream, stderr=subprocess.STDOUT)
        _PROCESSES[p.pid] = p
        atomic_json(root / f'worker{rank}.json', dict(pid=p.pid, rank=rank, job=job['id'], log=str(log)))
    return job


def wait(root, poll_interval=2, stale_seconds=300):
    """Show per-GPU progress until all workers are done; raise on failure with the log path."""
    from tqdm.auto import tqdm
    root = Path(root).resolve()
    job = read_json(root / 'job.json')
    n = len(job['work'])
    bars = [tqdm(total=1, desc=f'GPU {r}', position=r) for r in range(n)]
    try:
        while True:
            states = []
            for rank in range(n):
                state = read_json(root / f'status{rank}.json')
                record = read_json(root / f'worker{rank}.json')
                if state.get('job') != job['id']:
                    raise RuntimeError('Stale status file; relaunch')
                if state.get('state') == 'failed':
                    raise RuntimeError(f"GPU {rank} failed: {state.get('error')}\nlog: {record['log']}")
                if state.get('state') != 'done' and not pid_alive(record['pid']):
                    raise RuntimeError(f"GPU {rank} exited without finishing; log: {record['log']}")
                if state.get('state') != 'done' and time.time() - state.get('heartbeat', 0) > stale_seconds:
                    raise RuntimeError(f"GPU {rank} heartbeat stale; log: {record['log']}")
                bar = bars[rank]
                total = max(int(state.get('total') or 1), 1)
                if bar.total != total:
                    bar.reset(total=total)
                bar.n = min(int(state.get('processed') or 0), total)
                bar.set_postfix_str(f"{state.get('stage', '')} {state.get('detail', '')}"[:80])
                bar.refresh()
                states.append(state)
            if all(s.get('state') == 'done' for s in states):
                for bar in bars:
                    bar.set_postfix_str('done; waiting for workers to exit')
                await_exit(root)
                return [read_json(root / f'status{r}.json') for r in range(n)]
            time.sleep(poll_interval)
    finally:
        for bar in bars:
            bar.close()
