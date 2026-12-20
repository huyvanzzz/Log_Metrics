import json
from types import SimpleNamespace
import subprocess
import pytest
from scripts import drivemm_background as bg


@pytest.mark.parametrize('failure', ['missing', 'report', 'endpoint', 'fingerprint', 'state', 'session', None])
def test_shutdown_only_after_verified_full_report(tmp_path, monkeypatch, failure):
    args = SimpleNamespace(session='drivemm-full', folder=tmp_path)
    job = dict(id='abcdef', session=args.session, endpoint='endpoint-A')
    status = dict(complete=True, synced=16816 if failure == 'missing' else 16817,
                  total=16817, session=args.session, fingerprint='abc')
    (tmp_path/'sync.json').write_text(json.dumps(status))
    calls = []
    monkeypatch.setattr(bg, 'REPORT', tmp_path/'report.ipynb')

    def fake_report(*a, **kw):
        calls.append('report')
        if failure == 'report':
            raise subprocess.CalledProcessError(1, 'report')
        bg.REPORT.write_text('OK')

    def fake_call(args, action, *params, **kw):
        calls.append(action)
        if action == 'exec':
            return 'DRIVEMM_JOB=' + json.dumps(['running' if failure == 'state' else 'complete',
                                               True, 'other' if failure == 'fingerprint' else 'abc'])
        if action == 'status':
            name = 'other' if failure == 'session' else args.session
            endpoint = 'endpoint-B' if failure == 'endpoint' else job['endpoint']
            return f'[{name}] {endpoint} | Hardware: L4 | Shape: default | Variant: GPU'
        assert action == 'stop' and args.session == job['session']
        return 'stopped'

    monkeypatch.setattr(bg.subprocess, 'run', fake_report)
    monkeypatch.setattr(bg.sync, 'call', fake_call)
    if failure:
        with pytest.raises((RuntimeError, ValueError, subprocess.CalledProcessError)):
            bg.finalize(args, job)
        assert 'stop' not in calls
    else:
        bg.finalize(args, job)
        assert calls == ['report', 'exec', 'status', 'stop']


def test_ssh_payload_is_a_detached_job_and_uses_existing_session(monkeypatch):
    calls = []
    def fake_cmd(cmd, **options):
        calls.append(cmd)
        if cmd[1] == 'ssh':
            assert cmd[2:4] == ['-s', 'drivemm-full']
            assert cmd[-3:] == ['--', 'python', '-']
            code = options['input'].decode()
            compile(code, '<remote>', 'exec')
            assert 'start_new_session=True' in code and 'driver.py' in code
    monkeypatch.setattr(bg.subprocess, 'run', fake_cmd)
    bg.launch(SimpleNamespace(session='drivemm-full'), {'id': 'test'}, False)
    assert len(calls) == 2
