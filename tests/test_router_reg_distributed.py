"""POOL=1 frame-sharded two-process training: frame assignment, GPU-resident frames, gloo gradient sums, resume, barriers,
frame-sorted evaluation and the two-phase worker body (all on CPU, two spawned processes with a gloo file store)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import numpy as np
import pytest
import torch
import torch.multiprocessing as mp
from internvl_benchmark.store import read_json
from internvl_router.training import DeviceData, seed_everything
from internvl_router_reg import distributed, reporting, runtime
from internvl_router_reg.config import LOSSES, variant
from internvl_router_reg.frames import CacheBatches, GpuFrames, assign_frames
from internvl_router_reg.model import CurveRouter
from internvl_router_reg.training import train
from internvl_router_reg.train_worker import predict
from test_router_reg_core import RECIPE, toy
from test_router_reg_weighted import NO_DROPOUT, SOURCE, cached_dataset

DROPOUT = dict(NO_DROPOUT, dropout=0.1)


def spawn(fn, *args):
    mp.spawn(fn, args=args, nprocs=2, join=True)


# ---- frame assignment and GPU-resident frames -------------------------------------------------------------------------------

def test_assign_frames_is_deterministic_complete_and_balanced():
    g = np.random.default_rng(0)
    frame_row = g.integers(0, 50, 900)
    split = np.where(g.uniform(size=900) < 0.8, 0, 1).astype(np.int8)
    arrays = dict(frame_row=frame_row, split=split)
    rank_of, owned = assign_frames(arrays, 2)
    again = assign_frames(arrays, 2)
    assert np.array_equal(rank_of, again[0]) and all(np.array_equal(a, b) for a, b in zip(owned, again[1]))
    train_frames = np.unique(frame_row[split == 0])
    assert sorted(np.concatenate(owned).tolist()) == train_frames.tolist()          # every train frame on exactly one rank
    assert abs(len(owned[0]) - len(owned[1])) <= 1
    counts = np.bincount(frame_row[split == 0], minlength=50)
    load = [counts[o].sum() for o in owned]
    assert abs(load[0] - load[1]) <= counts.max()                                   # snake order keeps the question load even
    assert (rank_of[np.setdiff1d(np.arange(50), train_frames)] == -1).all()


def test_gpu_frames_hold_exactly_the_owned_frames(tmp_path):
    from test_router_training import FakeReader
    dataset, receipt = cached_dataset(tmp_path)
    owned = np.array([3, 0, 2])
    data = GpuFrames(dataset, receipt, tmp_path / 'prepared', 'cpu', owned, verify_every=1, log=lambda *_: None)
    reference = torch.from_numpy(np.stack(FakeReader(6).frames))
    arrays = dataset['arrays']
    rows = np.flatnonzero(np.isin(arrays['frame_row'], owned))[:7]
    visual, question, mask = data.batch(rows)
    direct = DeviceData(dataset, tmp_path / 'prepared' / 'pooled.npy', 'cpu').batch(rows)
    assert torch.equal(visual, reference[arrays['frame_row'][rows]]) and torch.equal(question, direct[1]) and torch.equal(mask, direct[2])
    assert data.cells == 256 and data.bytes == 3 * 6 * 256 * 2048 * 2 and data.checked == 3
    with pytest.raises(ValueError, match='not held'):
        data.batch(np.flatnonzero(arrays['frame_row'] == 1)[:1])
    with pytest.raises(ValueError, match='only holds train'):
        data.batch(rows, 'test')
    mapped = np.load(tmp_path / 'prepared' / 'pooled.npy', mmap_mode='r+')
    mapped[2] = 0
    mapped.flush()
    del mapped
    with pytest.raises(ValueError, match='does not match pooled'):
        GpuFrames(dataset, receipt, tmp_path / 'prepared', 'cpu', owned, verify_every=1, log=lambda *_: None)


# ---- gloo gradient sums -----------------------------------------------------------------------------------------------------

def _combine(rank, store, out):
    with distributed.group(store, rank, 2) as sync:
        vector = torch.from_numpy(np.random.default_rng(rank).normal(size=1000).astype(np.float32))
        total = sync.combine(vector)
        torch.save(dict(total=total, objects=sync.gather_object(dict(rank=rank)), first=sync.from_rank0(rank * 10 + 7)), f'{out}{rank}.pt')


def test_combine_is_the_fixed_order_sum_and_identical_on_every_rank(tmp_path):
    spawn(_combine, str(tmp_path / 'store'), str(tmp_path / 'r'))
    results = [torch.load(tmp_path / f'r{r}.pt') for r in range(2)]
    vectors = [torch.from_numpy(np.random.default_rng(r).normal(size=1000).astype(np.float32)) for r in range(2)]
    assert torch.equal(results[0]['total'], vectors[0] + vectors[1]) and torch.equal(results[0]['total'], results[1]['total'])
    assert results[0]['objects'] == [dict(rank=0), dict(rank=1)] and results[0]['first'] == results[1]['first'] == 7


def test_gradient_vector_round_trip_and_digest():
    model = torch.nn.Linear(3, 2)
    params = list(model.parameters())
    assert torch.equal(distributed.gradient_vector(params), torch.zeros(8))           # missing gradients count as zero
    vector = torch.arange(8, dtype=torch.float32)
    distributed.assign_gradients(params, vector)
    assert torch.equal(distributed.gradient_vector(params), vector)
    with pytest.raises(ValueError):
        distributed.assign_gradients(params, torch.zeros(9))
    assert distributed.parameter_digest(params) == distributed.parameter_digest(params)


# ---- distributed training equals one process --------------------------------------------------------------------------------

def _owns(mode):
    if mode == 'parity':
        return [np.arange(40) % 2 == r for r in range(2)]
    lone = np.zeros(40, dtype=bool)
    lone[5] = True                                       # rank 1 owns one row: most batches have no rows for it
    return [~lone, lone]


def _train_job(arch, folder, *, alpha, sync=None, owns=None, stop_after=None, epochs=2):
    visual, question, target = toy()
    seed_everything(42)
    model = CurveRouter(cells=4, max_question=3, arch=arch)
    fn = lambda r: (torch.from_numpy(visual[r]), torch.from_numpy(question[r]), torch.ones(len(r), 3, dtype=torch.bool))
    calls = []

    def evaluate(m):
        calls.append(1)
        with torch.no_grad():
            value = float(((torch.sigmoid(m(*fn(np.arange(40, 48)))) - torch.from_numpy(target[40:48])) ** 2).mean())
        return dict(loss=value, mse=value, wloss=value, wmse=value, deg_pct=0., gain_pct=0., mean_k=64.)

    rows = np.arange(40)
    result = train(folder, loss_name='mse', model=model, batch_fn=fn, train_rows=rows, train_targets=target[rows], evaluate=evaluate,
                   recipe=dict(RECIPE, batch_size=16, epochs=epochs), fingerprint='fp', alpha=alpha, micro_batch=6, sync=sync,
                   owns=owns, stop_after=stop_after)
    return model, result, calls


def _distributed_train(rank, store, folder, out, alpha, mode, arch, stop_after, epochs):
    captured = []
    clip = torch.nn.utils.clip_grad_norm_

    def spy(params, *a, **k):
        params = list(params)
        if not captured:
            captured.append(torch.cat([p.grad.reshape(-1).clone() for p in params]))
        return clip(params, *a, **k)

    torch.nn.utils.clip_grad_norm_ = spy
    with distributed.group(store, rank, 2) as sync:
        model, result, calls = _train_job(arch, folder, alpha=alpha, sync=sync, owns=_owns(mode)[rank], stop_after=stop_after,
                                          epochs=epochs)
    torch.save(dict(state=model.state_dict(), result=result, calls=len(calls), grad=captured[0] if captured else None),
               f'{out}{rank}.pt')


def _single_first_gradient(tmp_path, alpha, arch=NO_DROPOUT):
    captured = []
    clip = torch.nn.utils.clip_grad_norm_

    def spy(params, *a, **k):
        params = list(params)
        if not captured:
            captured.append(torch.cat([p.grad.reshape(-1).clone() for p in params]))
        return clip(params, *a, **k)

    torch.nn.utils.clip_grad_norm_ = spy
    try:
        model, result, _ = _train_job(arch, tmp_path / 'single', alpha=alpha, epochs=1)
    finally:
        torch.nn.utils.clip_grad_norm_ = clip
    return captured[0], result


@pytest.mark.parametrize('mode', ['parity', 'lone'])
@pytest.mark.parametrize('alpha', [0.0, 5.0])
def test_two_ranks_compute_the_single_process_batch_gradient(tmp_path, alpha, mode):
    spawn(_distributed_train, str(tmp_path / 'store'), str(tmp_path / 'dist'), str(tmp_path / 'r'), alpha, mode, NO_DROPOUT, None, 2)
    ranks = [torch.load(tmp_path / f'r{r}.pt', weights_only=False) for r in range(2)]
    for (name, a), (_, b) in zip(ranks[0]['state'].items(), ranks[1]['state'].items()):
        assert torch.equal(a, b), name                                          # identical parameters on both ranks
    assert torch.equal(ranks[0]['grad'], ranks[1]['grad'])
    single, _ = _single_first_gradient(tmp_path, alpha)
    assert torch.allclose(ranks[0]['grad'], single, atol=1e-7, rtol=1e-4)      # same batch gradient as one process
    assert ranks[0]['calls'] == 2 and ranks[1]['calls'] == 0                    # rank 0 alone evaluates
    timeless = lambda r: dict(r, history=[{k: v for k, v in row.items() if k != 'seconds'} for row in r['history']])
    assert timeless(ranks[0]['result']) == timeless(ranks[1]['result']) and ranks[0]['result']['complete']
    folder = tmp_path / 'dist'
    assert len((folder / 'training.jsonl').read_text().splitlines()) == 2 and (folder / 'training_complete.json').exists()
    saved = torch.load(folder / 'checkpoints' / 'latest.pt', weights_only=False)
    assert isinstance(saved['rng'], list) and len(saved['rng']) == 2


def test_distributed_resume_continues_exactly_with_each_ranks_rng(tmp_path):
    spawn(_distributed_train, str(tmp_path / 'store-a'), str(tmp_path / 'full'), str(tmp_path / 'f'), 5.0, 'parity', DROPOUT, None, 3)
    spawn(_distributed_train, str(tmp_path / 'store-b'), str(tmp_path / 'split'), str(tmp_path / 's'), 5.0, 'parity', DROPOUT, 1, 3)
    partial = torch.load(tmp_path / 's0.pt', weights_only=False)['result']
    assert partial == dict(complete=False, epochs_done=1)
    spawn(_distributed_train, str(tmp_path / 'store-c'), str(tmp_path / 'split'), str(tmp_path / 's'), 5.0, 'parity', DROPOUT, None, 3)
    full, resumed = (torch.load(tmp_path / f'{p}0.pt', weights_only=False) for p in ('f', 's'))
    strip = lambda history: [{k: v for k, v in row.items() if k != 'seconds'} for row in history]
    assert strip(full['result']['history']) == strip(resumed['result']['history'])
    for (name, a), (_, b) in zip(full['state'].items(), resumed['state'].items()):
        assert torch.equal(a, b), name


def test_a_single_process_checkpoint_cannot_be_resumed_by_two_ranks(tmp_path):
    _train_job(NO_DROPOUT, tmp_path / 'dist', alpha=0.0, stop_after=1)
    with pytest.raises(Exception):
        spawn(_distributed_train, str(tmp_path / 'store'), str(tmp_path / 'dist'), str(tmp_path / 'r'), 0.0, 'parity', NO_DROPOUT, None, 2)


# ---- barriers and watchdog --------------------------------------------------------------------------------------------------

def test_file_barrier_waits_for_every_rank_and_runs_check(tmp_path):
    order, checks = [], []

    def late():
        time.sleep(0.5)
        order.append('rank1')
        distributed.file_barrier(tmp_path, 'b', 1, 2, lambda: None, poll=0.05)

    thread = threading.Thread(target=late)
    thread.start()
    distributed.file_barrier(tmp_path, 'b', 0, 2, lambda: checks.append(1), poll=0.05)
    order.append('rank0 passed')
    thread.join()
    assert order == ['rank1', 'rank0 passed'] and checks
    with pytest.raises(RuntimeError, match='peer'):
        distributed.file_barrier(tmp_path, 'c', 0, 2, lambda: (_ for _ in ()).throw(RuntimeError('peer failed')), poll=0.05)
    with pytest.raises(RuntimeError, match='timed out'):
        distributed.file_barrier(tmp_path, 'd', 0, 2, lambda: None, poll=0.05, timeout=0.2)


def test_watchdog_ends_a_blocked_process_when_the_peer_fails(tmp_path):
    flag, marker = tmp_path / 'peer_failed', tmp_path / 'on_fail'
    code = (
        'import pathlib, time, sys\n'
        'from internvl_router_reg import distributed\n'
        f'flag, marker = pathlib.Path({str(flag)!r}), pathlib.Path({str(marker)!r})\n'
        'def check():\n'
        '    if flag.exists(): raise RuntimeError("GPU1 failed")\n'
        'distributed.watchdog(check, lambda e: marker.write_text(str(e)), interval=0.1)\n'
        'time.sleep(60)\n'
        'sys.exit(0)\n')
    process = subprocess.Popen([sys.executable, '-c', code], cwd=str(Path(__file__).resolve().parents[1]))
    time.sleep(1.0)
    flag.write_text('x')
    assert process.wait(timeout=30) == 1 and marker.read_text() == 'GPU1 failed'


# ---- frame-sorted evaluation ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('workers', [0, 2])
def test_predict_sorts_cache_rows_by_frame_and_restores_the_order(tmp_path, workers):
    dataset, receipt = cached_dataset(tmp_path)
    arrays = dataset['arrays']
    cached = CacheBatches(dataset, receipt, tmp_path / 'prepared', 'cpu', workers=workers)
    resident = DeviceData(dataset, tmp_path / 'prepared' / 'pooled.npy', 'cpu')
    seed_everything(0)
    model = CurveRouter(cells=256, max_question=dataset['meta']['max_question'], arch=dict(NO_DROPOUT, d_in=2048)).eval()
    rows = np.arange(len(arrays['split']))
    cached.reads = 0
    logits = predict(model, cached, rows, 'router', 16)
    # sorted: 4 frames x 10 rows in chunks of 16 -> {0,1}, {1,2,3}, {3}: each frame once, plus once per chunk boundary it
    # spans (unique + chunks - 1 = 6); unsorted every chunk would read all 4 frames (12)
    assert cached.reads == 6
    reference = []
    with torch.no_grad():
        for r in rows:
            visual, question, mask = cached.batch(np.array([r]))
            reference.append(model(visual, question, mask))
    assert np.allclose(logits, torch.cat(reference).numpy(), atol=1e-5)
    test_logits = predict(model, cached, np.arange(6)[::-1], 'test', 4)
    assert test_logits.shape == (6, 7)
    assert predict(model, cached, np.array([], dtype=np.int64), 'router', 16).shape == (0, 7)
    cached.close()
    assert resident.cells == 64


# ---- two-phase worker body on two processes ---------------------------------------------------------------------------------

def _worker_body(rank, root, receipt, run):
    from internvl_router.data import load_dataset
    from internvl_router_reg.train_worker import pool1_steps, train_loss, train_pool1
    from internvl_router_reg.config import LOSSES as losses
    root = Path(root)
    dataset = load_dataset(root / 'prepared', verify=False)
    events = []
    update = lambda **kw: events.append(kw)
    train_loss(root, run, losses[rank], dataset, 'cpu', update, lambda: None, cache_receipt=receipt, pools=[2])
    barrier = lambda name: distributed.file_barrier(root / 'barriers', name, rank, 2, lambda: None, poll=0.05)
    barrier('prepared-pool-done')
    with distributed.group(root / 'pg-train', rank, 2) as sync:
        results = train_pool1(root, run, sync, dataset, 'cpu', update, lambda: None, cache_receipt=receipt, barrier=barrier,
                              offset=pool1_steps(dataset, run['policy']['recipe']), workers=0, log=lambda *_: None)
    (root / f'events{rank}.json').write_text(json.dumps(dict(results={k: bool(v.get('complete')) for k, v in results.items()},
                                                           processed=max(e.get('processed', 0) for e in events))))


def test_two_phase_worker_trains_four_variants_on_two_processes(tmp_path):
    from test_router_prepare_reporting import build_run
    from test_router_reg_pipeline import N_TEST, reg_run
    dataset, receipt = cached_dataset(tmp_path)
    base = build_run(tmp_path, N_TEST)
    run = reg_run(tmp_path, base, pools=(2, 1), alpha=5.0)
    run['policy']['recipe'] = dict(run['policy']['recipe'], epochs=1)
    spawn(_worker_body, str(tmp_path), receipt, run)
    for loss in LOSSES:
        for pool in (2, 1):
            assert reporting.variant_complete(tmp_path, run, loss, pool), variant(loss, pool)
            offline = read_json(tmp_path / 'train' / variant(loss, pool) / 'offline.json')
            assert offline['ranks'] == (2 if pool == 1 else 1) and offline['cells'] == (256 if pool == 1 else 64)
    events = [json.loads((tmp_path / f'events{r}.json').read_text()) for r in range(2)]
    assert events[0]['results'] == events[1]['results'] == {l: True for l in LOSSES}
    steps = -(-28 // 8)                                                      # 28 train rows, batch 8, 1 epoch
    assert events[0]['processed'] == events[1]['processed'] == 3 * steps         # prepared pool + both POOL=1 variants
    winners = runtime.write_winners(tmp_path, run)
    assert set(winners) == set(LOSSES)
