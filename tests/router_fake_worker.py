"""Tiny subprocess worker used only by tests/test_router_stage.py (not a test module)."""
import argparse
from internvl_router.stage import ready_barrier, worker_session
from internvl_router.state import read_run


def run(path, rank, attempt):
    def body(run_, schedule, update, check):
        update(stage='work', processed=0)
        ready_barrier(path, 'train', rank, attempt, run_['fingerprint'], schedule, check, timeout=60)
        if rank == 1 and 'FAIL' in open(f'{path}/fail.flag').read():
            raise RuntimeError('boom')
        update(stage='work', processed=5)
        update(state='done', stage='done', processed=5)

    worker_session(path, 'train', rank, attempt, body, run_reader=lambda root: read_run(root))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    run(args.output, args.rank, args.attempt)
