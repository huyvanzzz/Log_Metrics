"""Mirror committed DriveMM batches from an existing Colab runtime into one indexed SQLite file."""
import argparse
from contextlib import closing
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import time
from zipfile import ZipFile, BadZipFile

if __package__:
    from . import drivemm_transfer as wire
else:
    import drivemm_transfer as wire

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'attention_outputs' / 'drivemm_full'
CLI = ROOT / '.cache' / 'colab-cli' / 'Scripts' / 'colab.exe'


def atomic(path, data):
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_bytes(data)
    temp.replace(path)


def connect(folder):
    folder.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(folder / 'attention.sqlite', timeout=30)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY CHECK(id=1), fingerprint TEXT, total INTEGER);
        CREATE TABLE IF NOT EXISTS batches (name TEXT PRIMARY KEY, receipt BLOB, npz BLOB);
        CREATE TABLE IF NOT EXISTS questions (eval_id INTEGER PRIMARY KEY, sample_id TEXT UNIQUE,
            batch TEXT, position INTEGER, prediction TEXT);
    """)
    return db


def load_attention(eval_id, folder=DEFAULT):
    """Return one question's last and mean FP16 arrays without loading other batches."""
    import numpy as np
    uri = (Path(folder) / 'attention.sqlite').resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True, timeout=30)) as db:
        row = db.execute('SELECT position, npz FROM questions JOIN batches ON batch=name WHERE eval_id=?',
                         (int(eval_id),)).fetchone()
    if not row:
        raise KeyError(f'eval_id {eval_id} is not synced yet')
    with np.load(io.BytesIO(row[1]), allow_pickle=False) as data:
        if int(data['eval_id'][row[0]]) != int(eval_id):
            raise ValueError('Wrong question in local batch')
        return {key: data[key][row[0]].copy() for key in ('last', 'mean')}


def ingest(db, folder, bundle, expected):
    if wire.digest(bundle.read_bytes()) != expected:
        raise ConnectionError('Transfer checksum mismatch')
    with ZipFile(bundle) as archive:
        config = wire.read_config(archive.read('run.json'))
        fp, total = config['fingerprint'], len(config['sample_ids'])
        if (folder / 'run.json').exists() and wire.read_config((folder / 'run.json').read_bytes())['fingerprint'] != fp:
            raise ValueError('Local folder belongs to another run')
        with db:
            db.execute('INSERT OR IGNORE INTO run VALUES(1,?,?)', (fp, total))
            if db.execute('SELECT fingerprint,total FROM run').fetchone() != (fp, total):
                raise ValueError('Refusing to mix different runs')
            for name, raw, rows, _, payload in wire.batches(archive, config):
                old = db.execute('SELECT receipt FROM batches WHERE name=?', (name,)).fetchone()
                if old:
                    if old[0] != raw:
                        raise ValueError('Conflicting local receipt')
                    continue
                db.execute('INSERT INTO batches VALUES(?,?,?)', (name, raw, payload))
                db.executemany('INSERT INTO questions VALUES(?,?,?,?,?)',
                               [(r['eval_id'], r['sample_id'], name, i, r['prediction']) for i, r in enumerate(rows)])
            done = db.execute('SELECT count(*) FROM questions').fetchone()[0]
        complete = done == total and all(name in archive.namelist() for name in ('metrics.json','predictions.jsonl'))
        for name in wire.REPORTS:
            if name in archive.namelist() and (complete or name not in ('metrics.json', 'predictions.jsonl')):
                atomic(folder / name, archive.read(name))
    return dict(fingerprint=fp, synced=done, total=total, complete=complete, updated=time.time())


def restore_packages(db, target, limit=24 * 1024 ** 2):
    cursor = iter(db.execute('SELECT name,receipt,npz FROM batches ORDER BY name'))
    item = next(cursor, None)
    while item:
        with ZipFile(target, 'w') as pack:
            size = 0
            while item and (not size or size + len(item[2]) <= limit):
                name, raw, payload = item
                info = json.loads(raw)['records'][0]['attention']
                wire.check_blob(info, payload)
                pack.writestr('receipts/' + name, raw)
                pack.writestr('attention/' + info['file'], payload)
                size += len(payload)
                item = next(cursor, None)
        yield wire.digest(target.read_bytes())


def call(args, action, *params, code=None):
    target = ['-s', args.session] if args.session else []
    cmd = [str(CLI), action, *target, *params]
    proc = subprocess.run(cmd, input=code.encode() if code else None, capture_output=True,
                          timeout=360, env=dict(os.environ, PYTHONUTF8='1'))
    if proc.returncode:
        # Do not echo CLI diagnostics that can contain signed runtime URLs.
        raise ConnectionError(f'colab {action} failed ({proc.returncode}). Check session and network.')
    return proc.stdout.decode('utf8', 'replace')


def remote(args, operation):
    source = Path(wire.__file__).read_text(encoding='utf8')
    source += f"\noutput = Path({args.output!r})\nroot = run_directory(output)\n"
    source += f"bundle = Path('/content/{args.bundle}')\n" + operation
    return call(args, 'exec', '--timeout', '120', code=f'exec({source!r}, {{}})\n')


def pull(args, db, target):
    known = [name for name, in db.execute('SELECT name FROM batches')]
    reply = remote(args, f"print('DRIVEMM_SHA=' + snapshot(root, set({known!r}), bundle))")
    marker = next((x for x in reply.splitlines() if x.startswith('DRIVEMM_SHA=')), None)
    if not marker:
        raise ConnectionError('Missing snapshot response')
    call(args, 'download', 'content/' + args.bundle, str(target))
    status = ingest(db, args.folder, target, marker.split('=', 1)[1])
    status.update(session=args.session, output=args.output)
    atomic(args.folder / 'sync.json', json.dumps(status).encode())
    print(f"{status['synced']:,}/{status['total']:,} synced | {args.folder}", flush=True)
    return status['complete']


def push(args, db, target):
    for checksum in restore_packages(db, target):
        call(args, 'upload', str(target), 'content/' + args.bundle)
        remote(args, f"""
if (output / 'cache_worker0.json').exists():
    pid = int(json.loads((output / 'cache_worker0.json').read_bytes())['pid'])
    if Path(f'/proc/{{pid}}').exists():
        raise RuntimeError('Stop worker before restoring')
if digest(bundle.read_bytes()) != {checksum!r}:
    raise ValueError('Upload checksum mismatch')
restore(root, bundle)
""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-s', '--session')
    parser.add_argument('--output', default='/content/drivemm_attention')
    parser.add_argument('--folder', type=Path, default=DEFAULT)
    parser.add_argument('--interval', type=int, default=30)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--once', action='store_true')
    mode.add_argument('--restore', action='store_true', help='Restore after prepare, before launching a new worker')
    args = parser.parse_args()
    args.bundle = 'drivemm-restore.zip' if args.restore else 'drivemm-sync.zip'
    if args.restore and not (args.folder / 'attention.sqlite').is_file():
        parser.error('No local checkpoint')
    with tempfile.TemporaryDirectory() as temp, closing(connect(args.folder)) as db:
        target = Path(temp) / args.bundle
        if args.restore:
            push(args, db, target)
            return
        while True:
            start = time.monotonic()
            try:
                if pull(args, db, target) or args.once:
                    return
            except (ConnectionError, subprocess.TimeoutExpired, BadZipFile) as exc:
                if args.once:
                    raise
                print(f'{type(exc).__name__}: waiting for prepared runtime or reconnection', flush=True)
            time.sleep(max(1, args.interval - (time.monotonic() - start)))


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
