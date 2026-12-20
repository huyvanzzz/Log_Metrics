"""Read-only Colab viewer, one snapshot per request from drivemm_watch.py."""
import json
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time


def clock(seconds):
    minutes, secs = divmod(max(0, int(seconds)), 60)
    return f'{minutes // 60:02d}:{minutes % 60:02d}:{secs:02d}'


def describe(status, now):
    state = status.get('state', 'waiting for worker')
    lines = [f'Status       {state.upper()}']
    if 'heartbeat' in status:
        lines.append(f"Last update  {clock(now - status['heartbeat'])} ago")
    if status.get('total'):
        done, total = status['done'], status['total']
        lines.extend([f'Progress     {done:,} / {total:,} ({done / total:.2%})',
                      f"Batch size   {status['batch_size']}"])
        if status.get('capture'):
            lines.append(f'Attention    last {done:,}  |  mean {done:,}  (committed)')
        if 'started' in status:
            end = status['heartbeat'] if state == 'complete' else now
            elapsed = max(0, end - status['started'])
            count = done - status['resumed']
            lines.append(f"Elapsed      {clock(elapsed)}  (generation since resume)")
            if elapsed and count:
                speed = count / elapsed
                lines.append(f'Speed        {speed:.3f} questions/s  |  ETA {clock((total-done)/speed)}')
            else:
                lines.append('Speed / ETA  waiting for a new batch')
    if status.get('error'):
        lines.append(str(status['error']))
    return lines


def resources():
    import psutil
    memory = psutil.virtual_memory()
    disk = shutil.disk_usage('/content')
    gib = 1024 ** 3
    lines = [f'RAM          {(memory.total-memory.available)/gib:.1f} / {memory.total/gib:.1f} GiB',
             f'Local disk   {disk.used/gib:.1f} / {disk.total/gib:.1f} GiB']
    try:
        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total',
                                       '--format=csv,noheader,nounits'], text=True, timeout=4)
        for row in gpu.splitlines():
            name, usage, used, total = row.split(', ')
            lines.append(f'GPU          {name}  {usage}%  |  VRAM {used} / {total} MiB')
    except (OSError, ValueError, subprocess.SubprocessError):
        lines.append('GPU          nvidia-smi unavailable')
    return lines


def main(mode, root, sync=None):
    if mode == 'logs':
        path = root / 'worker.log'
        if not path.exists():
            print('Waiting for', path)
            return
        with path.open('rb') as handle:
            handle.seek(max(0, path.stat().st_size - 16384))
            text = handle.read().decode('utf8', 'replace')
        lines = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', text).splitlines()
        print('\n'.join([line for line in lines if line.strip()][-40:]))
        return
    if mode == 'gpu':
        print(subprocess.check_output(['nvidia-smi'], text=True))
        return
    try:
        status = json.loads((root / 'status.json').read_text())
    except FileNotFoundError:
        status = {}
    except (OSError, ValueError) as exc:
        status = dict(state='status unavailable', error=str(exc))
    lines = describe(status, time.time())
    if sync:
        try:
            run = Path(json.loads((root / 'execution.json').read_bytes())['drive'])
            if json.loads((run / 'run.json').read_bytes())['fingerprint'] == sync['fingerprint']:
                pending = max(0, status.get('done', 0) - sync['synced'])
                lines.append(f"Windows sync {sync['synced']:,}/{sync['total']:,} | pending {pending:,} "
                             f"| last sync {clock(time.time() - sync['updated'])} ago")
        except (OSError, ValueError, KeyError):
            pass
    if status.get('state') in ('loading', 'calibrating', 'running'):
        try:
            pid = json.loads((root / 'cache_worker0.json').read_text())['pid']
            if not Path(f'/proc/{int(pid)}').exists():
                lines.append('WARNING: Worker exited. Showing last saved status. Check logs.')
        except (OSError, ValueError, KeyError):
            pass
    print('DriveMM | ' + str(root), *lines, '', *resources(),
          '', 'Ctrl+C closes this viewer only', sep='\n', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]))
