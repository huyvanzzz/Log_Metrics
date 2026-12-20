"""Launch and supervise a full run on an explicitly named, already allocated Colab L4."""
import argparse
import base64
from contextlib import closing
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from zipfile import ZipFile, ZIP_DEFLATED, BadZipFile

from filelock import FileLock

if __package__:
    from . import drivemm_sync as sync
    from .build_drivemm_baseline_notebook import OFFICIAL_PIP, PACKAGES
else:
    import drivemm_sync as sync
    from build_drivemm_baseline_notebook import OFFICIAL_PIP, PACKAGES

ROOT = sync.ROOT
OUTPUT = '/content/drivemm_attention'
TOTAL = 16817
REPORT = ROOT / 'notebooks/drivemm_attention_report_full.ipynb'


def endpoint(args):
    prefix = f'[{args.session}] '
    record = next((s for s in sync.call(args, 'status').splitlines() if s.startswith(prefix)), '')
    if ' | Hardware: L4 |' not in record:
        raise RuntimeError('Expected an existing, explicitly named L4 session')
    return record[len(prefix):].split(' | ')[0]


def bootstrap(job, restore):
    # Transfer only runtime modules. No workspace data, keys, or local configuration.
    buffer = io.BytesIO()
    with ZipFile(buffer, 'w', ZIP_DEFLATED) as pack:
        for package in PACKAGES:
            for path in (ROOT / package).glob('*.py'):
                pack.write(path, path.relative_to(ROOT))
        pack.write(ROOT / 'drivemm_baseline/requirements.txt', 'drivemm_baseline/requirements.txt')
        pack.write(ROOT / 'scripts/drivemm_full_remote.py', 'driver.py')
    code = f"""
from pathlib import Path
import base64, io, subprocess, sys, zipfile
output = Path({OUTPUT!r})
if Path('/content/drivemm_full').exists():
    raise RuntimeError('Existing results, use --attach for this job')
output.mkdir()
(output/'job').write_text({job['id']!r})
source = output/'source'
zipfile.ZipFile(io.BytesIO(base64.b64decode({base64.b64encode(buffer.getvalue())!r}))).extractall(source)
with (output/'worker.log').open('ab') as log:
    proc = subprocess.Popen([sys.executable, '-u', 'driver.py', {OFFICIAL_PIP!r}, {'restore' if restore else 'new'!r}],
                            cwd=source, start_new_session=True, stdin=subprocess.DEVNULL,
                            stdout=log, stderr=subprocess.STDOUT)
(output/'driver.pid').write_text(str(proc.pid))
print('Driver PID', proc.pid)
"""
    return code


def launch(args, job, restore):
    code = bootstrap(job, restore)
    with tempfile.TemporaryDirectory() as folder:
        key = Path(folder) / 'id_ed25519'
        subprocess.run(['ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-C', 'drivemm-full', '-f', str(key)], check=True)
        subprocess.run([str(sync.CLI), 'ssh', '-s', args.session, '-i', str(key), '--', 'python', '-'],
                       input=code.encode(), check=True, timeout=180)


def remote_state(args, job):
    code = f"""
from pathlib import Path
import json
p = Path({OUTPUT!r})
if (p/'job').read_text() == {job['id']!r}:
    status = json.loads((p/'status.json').read_bytes()) if (p/'status.json').exists() else {{}}
    verified = (p/'verified').read_text() if (p/'verified').exists() else ''
    state = status.get('state', 'starting')
    if not verified and (p/'driver.pid').exists() and not Path('/proc', (p/'driver.pid').read_text()).exists():
        state = 'error'
    print('DRIVEMM_JOB=' + json.dumps([state, (p/'execution.json').exists(), verified]))
else:
    print('DRIVEMM_JOB=wrong')
"""
    reply = sync.call(args, 'exec', '--timeout', '60', code=f'exec({code!r}, {{}})\n')
    info = next((line[12:] for line in reply.splitlines() if line.startswith('DRIVEMM_JOB=')), None)
    if not info:
        raise ConnectionError('Missing progress response')
    if info == 'wrong':
        raise ValueError('Different remote job. No shutdown.')
    return json.loads(info)


def finalize(args, job):
    status = json.loads((args.folder / 'sync.json').read_bytes())
    if (not status['complete'] or status['synced'] != TOTAL or status['total'] != TOTAL
            or status['session'] != args.session):
        raise ValueError('Incomplete local copy')
    # Re-read every local NPZ, verify hashes, IDs and predictions, then render all plots.
    subprocess.run([sys.executable, 'scripts/build_drivemm_smoke8_report.py', '--full'], cwd=ROOT, check=True)
    if not REPORT.is_file():
        raise ValueError('Report missing')
    state, ready, verified = remote_state(args, job)
    if (state != 'complete' or not ready or verified != status['fingerprint'] or
            endpoint(args) != job['endpoint'] or args.session != job['session']):
        raise ValueError('Runtime or result mismatch. No shutdown.')
    print('Verified report and complete local results. Stopping', args.session, flush=True)
    print(sync.call(args, 'stop'), flush=True)


def supervise(args, job, db):
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / 'results.zip'
        while True:
            tick = time.monotonic()
            try:
                state, ready, verified = remote_state(args, job)
                print(time.ctime(), state, flush=True)
                if state == 'restoring':
                    args.bundle = 'drivemm-restore.zip'
                    sync.push(args, db, bundle)
                    sync.remote(args, "(output/'restored').touch()")
                elif ready:
                    args.bundle = 'drivemm-sync.zip'
                    if sync.pull(args, db, bundle) and verified:
                        break
                if state == 'error':
                    raise RuntimeError('Remote error. Check logs_drivemm.bat. Session not stopped.')
                started = time.monotonic()
            except (ConnectionError, subprocess.TimeoutExpired, BadZipFile) as exc:
                print(type(exc).__name__, 'retrying connection', flush=True)
                if time.monotonic() - started > 900:
                    print('Connection unavailable for 15 minutes. Check session manually.', flush=True)
            time.sleep(max(1, 30 - (time.monotonic() - tick)))
    finalize(args, job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-s', '--session', required=True, help='Dedicated L4 session to stop after verified completion')
    parser.add_argument('--attach', action='store_true', help='Reconnect the supervisor to its running job')
    args = parser.parse_args()
    args.folder, args.output = sync.DEFAULT, OUTPUT
    args.folder.mkdir(parents=True, exist_ok=True)
    info = args.folder / 'job.json'
    with FileLock(str(info) + '.lock', timeout=0), closing(sync.connect(args.folder)) as db:
        current = endpoint(args)
        if args.attach:
            job = json.loads(info.read_bytes())
            if job['endpoint'] != current or job['session'] != args.session:
                raise ValueError('Cannot attach to a different session')
        else:
            if (args.folder / 'metrics.json').exists():
                raise ValueError('Full run already scored. Use --attach to finish syncing the same session.')
            if info.exists() and json.loads(info.read_bytes())['endpoint'] == current:
                raise ValueError('Use --attach for the current job')
            job = dict(id=uuid.uuid4().hex, endpoint=current, session=args.session)
            restore = db.execute('SELECT count(*) FROM batches').fetchone()[0] > 0
            sync.atomic(info, json.dumps(job).encode())
            launch(args, job, restore)
        supervise(args, job, db)


if __name__ == '__main__':
    main()
