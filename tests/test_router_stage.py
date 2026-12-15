import sys
import pytest
from internvl_benchmark.store import atomic_json, identity, read_json
from internvl_router import stage
from internvl_router.config import SCHEMA

MODULE = 'tests.router_fake_worker'
# The shared process helpers (pid_alive uses os.kill(pid, 0)) are POSIX-only by design, as is Kaggle.
pytestmark = pytest.mark.skipif(sys.platform == 'win32', reason='POSIX process semantics (Kaggle); verified on Linux/WSL')


def make_run(root, flag):
    run = dict(schema=SCHEMA, policy={}, identities={}, files={})
    run['fingerprint'] = identity(dict(run))
    atomic_json(root / 'run.json', run)
    (root / 'fail.flag').write_text(flag)
    return run


def test_two_worker_stage_launches_waits_and_reconnects(tmp_path):
    run = make_run(tmp_path, 'OK')
    schedule = stage.launch(tmp_path, 'train', run, module=MODULE, participants=[0, 1])
    # a second launch while workers are alive reuses the live schedule (or, if both already exited, starts a new attempt)
    stage.wait(tmp_path, 'train', run, totals={0: 5, 1: 5}, labels={0: 'a', 1: 'b'}, complete=lambda: True, poll=.2)
    for rank in (0, 1):
        assert read_json(tmp_path / 'stages' / 'train' / f'status{rank}.json')['state'] == 'done'
    stage.wait(tmp_path, 'train', run, totals={0: 5, 1: 5}, labels={0: 'a', 1: 'b'}, complete=lambda: True, poll=.2)   # reconnect after the end
    stage.ensure_idle(tmp_path)
    assert schedule['participants'] == [0, 1] and (tmp_path / 'stages' / 'train' / 'attempts' / schedule['id'] / 'ready0.json').exists()


def test_a_failing_worker_aborts_the_wait_with_its_error(tmp_path):
    run = make_run(tmp_path, 'FAIL')
    stage.launch(tmp_path, 'train', run, module=MODULE, participants=[0, 1])
    with pytest.raises(RuntimeError, match='boom'):
        stage.wait(tmp_path, 'train', run, totals={0: 5, 1: 5}, labels={0: 'a', 1: 'b'}, complete=lambda: True, poll=.2)
    abort = list((tmp_path / 'stages' / 'train' / 'attempts').glob('*/abort.json'))
    assert len(abort) == 1 and 'boom' in read_json(abort[0])['error']


def test_done_without_durable_receipts_is_an_error(tmp_path):
    run = make_run(tmp_path, 'OK')
    stage.launch(tmp_path, 'train', run, module=MODULE, participants=[0, 1])
    with pytest.raises(RuntimeError, match='receipts'):
        stage.wait(tmp_path, 'train', run, totals={0: 5, 1: 5}, labels={0: 'a', 1: 'b'}, complete=lambda: False, poll=.2)


def test_wait_rejects_a_schedule_of_another_run(tmp_path):
    run = make_run(tmp_path, 'OK')
    stage.launch(tmp_path, 'train', run, module=MODULE, participants=[0, 1])
    with pytest.raises(RuntimeError, match='identity'):
        stage.wait(tmp_path, 'train', dict(run, fingerprint='other'), totals={0: 5, 1: 5}, labels={0: 'a', 1: 'b'}, complete=lambda: True, poll=.2)
    stage.wait(tmp_path, 'train', run, totals={0: 5, 1: 5}, labels={0: 'a', 1: 'b'}, complete=lambda: True, poll=.2)
