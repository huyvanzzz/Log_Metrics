import time
import pytest
from internvl_benchmark.store import atomic_json


def setup_status(root, state='running'):
    atomic_json(root/'active.json', dict(id='a', fingerprint='fp', assignments=['top_k', 'base']))
    for rank in (0, 1):
        atomic_json(root/f'worker{rank}.json', dict(pid=100+rank, attempt='a', log=f'worker{rank}.log'))
        atomic_json(root/f'status{rank}.json', dict(attempt='a', state=state, heartbeat=time.time()))


def test_wait_interrupt_leaves_workers_reconnectable(tmp_path, monkeypatch):
    from internvl_sum24 import runtime, state
    setup_status(tmp_path)
    monkeypatch.setattr(state, 'read_run', lambda *a, **k: dict(fingerprint='fp'))
    monkeypatch.setattr(runtime, 'pid_alive', lambda pid: True)
    def interrupt(seconds): raise KeyboardInterrupt()
    monkeypatch.setattr(runtime.time, 'sleep', interrupt)
    with pytest.raises(KeyboardInterrupt): runtime.wait_workers(tmp_path)
    assert not (tmp_path/'attempts'/'a'/'abort.json').exists()


def test_wait_rejects_dead_peer_and_writes_abort(tmp_path, monkeypatch):
    from internvl_sum24 import runtime, state
    setup_status(tmp_path)
    monkeypatch.setattr(state, 'read_run', lambda *a, **k: dict(fingerprint='fp'))
    monkeypatch.setattr(runtime, 'pid_alive', lambda pid: False)
    with pytest.raises(RuntimeError, match='exited.*worker0.log'): runtime.wait_workers(tmp_path)
    assert (tmp_path/'attempts'/'a'/'abort.json').exists()


def test_done_peer_old_heartbeat_permitted_but_incomplete_receipt_rejected(tmp_path, monkeypatch):
    from internvl_sum24 import runtime, state
    setup_status(tmp_path, 'done')
    atomic_json(tmp_path/'status0.json', dict(attempt='a', state='done', heartbeat=0))
    monkeypatch.setattr(state, 'read_run', lambda *a, **k: dict(fingerprint='fp'))
    monkeypatch.setattr(runtime, 'pid_alive', lambda pid: False)
    monkeypatch.setattr(runtime, 'numeric_complete', lambda *a: False)
    monkeypatch.setattr(runtime, 'probing_stage_complete', lambda *a: False)
    monkeypatch.setattr(state, 'config_complete', lambda *a: False)
    with pytest.raises(RuntimeError, match='incomplete numeric'): runtime.wait_workers(tmp_path)


def test_launch_two_persistent_gpu_assignments_and_reconnect(tmp_path, monkeypatch):
    from internvl_sum24 import runtime, state
    monkeypatch.setattr(state, 'read_run', lambda *a, **k: dict(fingerprint='fp'))
    monkeypatch.setattr(runtime, 'numeric_complete', lambda *a: False)
    monkeypatch.setattr(runtime, 'probing_stage_complete', lambda *a: False)
    monkeypatch.setattr(state, 'config_complete', lambda *a: False)
    monkeypatch.setattr(runtime, 'ensure_idle', lambda *a: None)
    monkeypatch.setattr(runtime.tempfile, 'gettempdir', lambda: str(tmp_path/'registry'))
    atomic_json(tmp_path/'execution.json', {})
    calls = []
    class Process:
        def __init__(self, pid): self.pid = pid
        def poll(self): return None
    def launch(command, **kwargs):
        calls.append((command, kwargs)); return Process(10100+len(calls))
    monkeypatch.setattr(runtime.subprocess, 'Popen', launch)
    try:
        schedule = runtime.launch_workers(tmp_path)
        assert schedule['assignments'] == ['top_k', 'base']
        assert [kwargs['env']['CUDA_VISIBLE_DEVICES'] for _, kwargs in calls] == ['0', '1']
        assert all('internvl_sum24.worker' in command for command, _ in calls)
        assert runtime.launch_workers(tmp_path) == schedule and len(calls) == 2
    finally:
        for pid in (10101, 10102): runtime._PROCESSES.pop(pid, None)


def test_probing_barrier_requires_both_durable_receipts(tmp_path, monkeypatch):
    from internvl_sum24 import worker, runtime
    completed = {0}; calls = []
    monkeypatch.setattr(runtime, 'probing_stage_complete', lambda root, run, rank: rank in completed)
    def wait(seconds): calls.append(seconds); completed.add(1)
    monkeypatch.setattr(worker.time, 'sleep', wait)
    worker.probing_barrier(tmp_path, {}, 0, 'a', check=lambda: None)
    assert len(calls) == 1


def test_attempt_guard_rejects_failed_dead_or_superseded_peers(tmp_path, monkeypatch):
    from internvl_sum24 import worker, runtime
    setup_status(tmp_path)
    monkeypatch.setattr(runtime, 'pid_alive', lambda pid: False)
    with pytest.raises(RuntimeError, match='exited abruptly'): worker.check_attempt(tmp_path, 0, 'a')
    atomic_json(tmp_path/'status1.json', dict(attempt='a', state='failed', error='OOM'))
    with pytest.raises(RuntimeError, match='failed.*OOM'): worker.check_attempt(tmp_path, 0, 'a')
    with pytest.raises(RuntimeError, match='superseded'): worker.check_attempt(tmp_path, 0, 'old')


def test_preflight_barrier_waits_for_all_pending_participants(tmp_path, monkeypatch):
    from internvl_sum24 import worker
    checks = []
    def wait(seconds):
        checks.append('waiting')
        atomic_json(tmp_path/'attempts'/'a'/'benchmark_ready1.json', dict(fingerprint='fp', rank=1))
    monkeypatch.setattr(worker.time, 'sleep', wait)
    worker.preflight_barrier(tmp_path, dict(fingerprint='fp'), 0, 'a', 'benchmark', [0, 1])
    assert checks == ['waiting']
    worker.preflight_barrier(tmp_path, dict(fingerprint='fp'), 0, 'b', 'benchmark', [0])
    assert checks == ['waiting']


def test_completed_peer_is_excluded_from_attempt_guard(tmp_path, monkeypatch):
    from internvl_sum24 import worker, runtime
    setup_status(tmp_path)
    atomic_json(tmp_path/'active.json', dict(id='a', participants=[1]))
    atomic_json(tmp_path/'status0.json', dict(attempt='old', state='failed', heartbeat=0))
    monkeypatch.setattr(runtime, 'pid_alive', lambda pid: True)
    worker.check_attempt(tmp_path, 1, 'a')


def test_numeric_portable_receipt_avoids_probing_journal_dependency(tmp_path, monkeypatch):
    from internvl_sum24 import runtime, reporting
    monkeypatch.setattr(reporting, 'verify_numeric', lambda *a: True)
    monkeypatch.setattr(runtime, 'probing_stage_complete', lambda *a: pytest.fail('journal dependency'))
    assert runtime.numeric_complete(tmp_path, {})


def test_resume_launches_only_pending_gpu(tmp_path, monkeypatch):
    from internvl_sum24 import runtime, state
    monkeypatch.setattr(state, 'read_run', lambda *a, **k: dict(fingerprint='fp'))
    monkeypatch.setattr(runtime, 'numeric_complete', lambda *a: False)
    monkeypatch.setattr(runtime, 'probing_stage_complete', lambda *a: True)
    monkeypatch.setattr(state, 'config_complete', lambda root, run, name: name == 'top_k')
    monkeypatch.setattr(runtime, 'ensure_idle', lambda *a: None)
    monkeypatch.setattr(runtime.tempfile, 'gettempdir', lambda: str(tmp_path/'registry'))
    atomic_json(tmp_path/'execution.json', {})
    calls = []
    class Process:
        pid = 10201
        def poll(self): return None
    def launch(command, **kwargs): calls.append(kwargs); return Process()
    monkeypatch.setattr(runtime.subprocess, 'Popen', launch)
    try:
        schedule = runtime.launch_workers(tmp_path)
        assert schedule['participants'] == [1] and schedule['probing_participants'] == []
        assert schedule['benchmark_participants'] == [1]
        assert len(calls) == 1 and calls[0]['env']['CUDA_VISIBLE_DEVICES'] == '1'
    finally: runtime._PROCESSES.pop(10201, None)
