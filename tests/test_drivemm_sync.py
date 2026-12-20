import argparse
from contextlib import closing
import json
import shutil
from zipfile import ZipFile

import numpy as np
import pytest

from drivemm_baseline import store
from scripts import drivemm_sync as sync, drivemm_transfer as wire


def sample(root):
    config = store.init_run(root, {'capture': 'test'}, sample_ids=['a', 'b', 'c'], layers=1,
                            frame_of={'0': 0, '1': 0, '2': 1})
    (root / 'attention').mkdir()
    for ids in [[0, 1], [2]]:
        path = root / 'attention' / f'{ids[0]:06d}-{len(ids)}.npz'
        v = np.array(ids, dtype='float16')[:, None, None, None] * np.ones((1, 1, 6, 729), dtype='float16')
        np.savez(path, eval_id=ids, last=v, mean=v + 1, fingerprint=config['fingerprint'])
        info = dict(file=path.name, bytes=path.stat().st_size, sha256=wire.digest(path.read_bytes()))
        rows = [dict(eval_id=e, sample_id=config['sample_ids'][e], prediction=str(e),
                     attention=dict(info, row=i)) for i, e in enumerate(ids)]
        store.commit(root, config, config['frame_of'][str(ids[0])], rows, 2)
    (root / 'attention/uncommitted.npz').write_bytes(b'partial')
    (root / 'metrics.json').write_text('{}')
    (root / 'predictions.jsonl').write_text('{}\n')
    return config


def test_interrupt_retry_and_restore(tmp_path):
    remote, local, pack = tmp_path / 'remote', tmp_path / 'local', tmp_path / 'sync.zip'
    cfg = sample(remote)
    with closing(sync.connect(local)) as db:
        digest = wire.snapshot(remote, set(), pack, limit=1)
        result = sync.ingest(db, local, pack, digest)
        assert result['synced'] == 2 and not result['complete']
        assert not (local / 'metrics.json').exists()
        assert sync.ingest(db, local, pack, digest)['synced'] == 2
        with pytest.raises(KeyError):
            sync.load_attention(2, local)
        assert np.all(sync.load_attention(1, local)['mean'] == 2)
    with closing(sync.connect(local)) as db:
        known = {n for n, in db.execute('select name from batches')}
        digest = wire.snapshot(remote, known, pack)
        with ZipFile(pack) as z:
            assert [p for p in z.namelist() if p.endswith('.npz')] == ['attention/000002-1.npz']
        assert sync.ingest(db, local, pack, digest)['complete']
        new = tmp_path / 'new'
        new.mkdir()
        shutil.copy(remote / 'run.json', new)
        for _ in sync.restore_packages(db, pack, limit=1):
            wire.restore(new, pack)
            wire.restore(new, pack)
        assert store.committed(new, cfg) == store.committed(remote, cfg)
        for path in new.rglob('*'):
            if path.is_file():
                assert path.read_bytes() == (remote / path.relative_to(new)).read_bytes()


def test_corrupt_shard_rolls_back(tmp_path):
    root, local, pack = tmp_path / 'source', tmp_path / 'local', tmp_path / 'x.zip'
    sample(root)
    wire.snapshot(root, set(), pack)
    with closing(sync.connect(local)) as db:
        with pytest.raises(ConnectionError, match='Transfer checksum'):
            sync.ingest(db, local, pack, 'bad')
        (root / 'attention/000002-1.npz').write_bytes(b'corrupt')
        with pytest.raises(ValueError, match='attention checksum'):
            wire.snapshot(root, set(), pack)
        assert db.execute('select count(*) from questions').fetchone()[0] == 0


def test_remote_command_and_resync(tmp_path, monkeypatch, capsys):
    root, local = tmp_path / 'remote', tmp_path / 'local'
    sample(root)
    args = argparse.Namespace(session='demo', folder=local, output='/content/drivemm_attention', bundle='test.zip')
    def call(args, action, *params, code=None):
        if action == 'exec':
            import ast
            src = ast.literal_eval(ast.parse(code).body[0].value.args[0])
            src = src.replace('root = run_directory(output)', f'root = Path({str(root)!r})')
            src = src.replace("Path('/content/test.zip')", f"Path({str(tmp_path / 'test.zip')!r})")
            exec(src, {})
            return capsys.readouterr().out
        assert action == 'download'
        shutil.copy(tmp_path / 'test.zip', params[1])
    monkeypatch.setattr(sync, 'call', call)
    with closing(sync.connect(local)) as db:
        assert sync.pull(args, db, tmp_path / 'local.zip')
        assert sync.pull(args, db, tmp_path / 'local.zip')
        assert json.loads((local / 'sync.json').read_bytes())['synced'] == 3
