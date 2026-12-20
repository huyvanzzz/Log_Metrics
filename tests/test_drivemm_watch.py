import argparse
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import drivemm_watch as local, drivemm_watch_remote as remote


@pytest.mark.parametrize('mode', ['monitor', 'logs', 'gpu'])
def test_launcher(mode):
    args = argparse.Namespace(mode=mode, session='example', output='/content/drivemm_attention')
    cmd = local.command('colab', args)
    assert cmd == ['colab', 'exec', '-s', 'example', '--timeout', '30']
    args.session = None
    assert '-s' not in local.command('colab', args)
    bat = Path(local.__file__).parents[1] / f'{mode}_drivemm.bat'
    assert f'drivemm_watch.py {mode}' in bat.read_text()
    subprocess.run(['cmd.exe', '/d', '/c', f'{bat.name} --help <nul'], cwd=bat.parent,
                   check=True) if sys.platform == 'win32' else None


def test_resume_rate_and_complete():
    status = dict(state='running', total=200, done=110, resumed=100, batch_size=2,
                  started=100, heartbeat=104, capture=True)
    text = '\n'.join(remote.describe(status, 105))
    assert '55.00%' in text and '2.000 questions/s' in text and 'ETA 00:00:45' in text
    assert 'last 110' in text and 'mean 110' in text
    status.update(state='complete', done=200, capture=False)
    text = '\n'.join(remote.describe(status, 1000))
    assert '00:00:04' in text and 'Attention' not in text


def test_monitor_exit(tmp_path, monkeypatch, capsys):
    (tmp_path / 'status.json').write_text('{"state":"error","error":"test error"}')
    monkeypatch.setattr(remote, 'resources', lambda: ['test GPU'])
    remote.main('monitor', tmp_path)
    text = capsys.readouterr().out
    assert 'test error' in text and 'test GPU' in text


def test_logs(tmp_path, capsys):
    (tmp_path / 'worker.log').write_text('loading\r\x1b[Aready\n')
    remote.main('logs', tmp_path)
    assert capsys.readouterr().out == 'loading\nready\n'


def test_gpu(monkeypatch, tmp_path, capsys):
    def snapshot(cmd, text):
        assert cmd == ['nvidia-smi'] and text
        return 'L4'
    monkeypatch.setattr(remote.subprocess, 'check_output', snapshot)
    remote.main('gpu', tmp_path)
    assert 'L4' in capsys.readouterr().out
