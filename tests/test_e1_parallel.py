import json
import multiprocessing
from pathlib import Path

import pytest

from scripts.e1_parallel import claim, schedule


class Journal:
    def __init__(self, committed):
        self.committed = committed

    def load(self, index):
        return {} if index in self.committed else None


def test_queue_priority_and_resume():
    batches = [[0, 1], [2, 3], [4]]
    lengths = [1600, 1640, 1580, 1600, 1700]
    ks = [8, 8, 512, 512, 128]
    assert schedule(batches, lengths, ks, Journal([])) == [1, 2, 0]
    assert schedule(batches, lengths, ks, Journal([1])) == [2, 0]
    assert not schedule(batches, lengths, ks, Journal([0, 1, 2]))
    with pytest.raises(ValueError, match='duplicate'):
        schedule([[0, 0], [2, 3], [4]], lengths, ks, Journal([]))
    with pytest.raises(ValueError, match='single-K'):
        schedule([[0, 2], [1, 3], [4]], lengths, ks, Journal([]))


def take_batches(directory, pending, barrier, result):
    first = claim(directory, pending)
    barrier.wait(timeout=20)
    taken = [first]
    while (index := claim(directory, pending)) is not None:
        taken.append(index)
    result.put(taken)


def test_two_workers_no_duplicate_after_interruption(tmp_path):
    ctx = multiprocessing.get_context('spawn')
    count = 16817
    batches = [list(range(i, min(i+8, count))) for i in range(0, count, 8)]
    ks = [8 << ((i // 8) % 7) for i in range(count)]
    lengths = [1600 + i % 81 for i in range(count)]
    complete = [0, 7, 42]
    pending = schedule(batches, lengths, ks, Journal(complete))
    (tmp_path/'cursor').write_text('0')
    barrier, result = ctx.Barrier(2), ctx.Queue()
    workers = [ctx.Process(target=take_batches, args=(tmp_path, pending, barrier, result)) for _ in range(2)]
    for worker in workers:
        worker.start()
    groups = [result.get(timeout=40) for _ in workers]
    for worker in workers:
        worker.join(timeout=10)
        assert worker.exitcode == 0
    merged = sorted((i, ks[i]) for b in complete + groups[0] + groups[1] for i in batches[b])
    assert merged == list(enumerate(ks))


def test_notebook_generation_after_global_calibration():
    path = Path(__file__).resolve().parents[1]/'notebooks/kaggle_router_e1_generation_k153.ipynb'
    cells = json.loads(path.read_text(encoding='utf8'))['cells']
    code = [''.join(c['source']) for c in cells if c['cell_type'] == 'code']
    for cell in code:
        compile(cell, str(path), 'exec')
    assert 'GENERATION_GPUS = 2' in code[1]
    assert 'classes = route(' in code[-3]
    assert 'parallel_generate(TEST, OFFICIAL, SOURCE' in code[-2]
    assert 'score_rows(records)' in code[-1]

