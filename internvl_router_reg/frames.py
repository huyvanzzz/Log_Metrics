"""POOL=1 router input read straight from the mounted projected cache (no 24 GB pooled copy in /kaggle/working).

The frames are exactly those of prepared/pooled.npy, in the same order: `source_index` of pooled.json maps each pooled frame
row to its cache feature index. A sample of frames is checked against pooled.npy (pool_frame(cache frame, POOL) must equal
the stored pooled frame byte for byte) before anything is trained on them.

Training (GpuFrames): the train frames are split between the two GPUs (assign_frames) and each GPU keeps its share resident
in device memory, so no frame is read from disk during training.

Evaluation (CacheBatches): frames are read from the cache by a persistent thread pool a few chunks ahead (memmap copies release
the GIL); the chunks are fixed by the caller, so the result does not depend on the number of threads."""
from collections import deque
import time
from pathlib import Path
import numpy as np
from internvl_benchmark.store import read_json
from internvl_router.data import padded_batch
from internvl_router.pooled import pool_frame

CELLS = 256


class CacheFrames:
    """Dataset item i = cache frame source_index[i] as a float16 tensor [6,256,2048]."""

    def __init__(self, receipt, source_index):
        self.receipt, self.source_index, self.reader = receipt, [int(i) for i in source_index], None

    def __len__(self):
        return len(self.source_index)

    def frame(self, row):
        if self.reader is None:
            from internvl_benchmark.cache import CacheReader
            self.reader = CacheReader(self.receipt)
        return np.array(self.reader[self.source_index[int(row)]], dtype=np.float16, copy=True)

    def __getitem__(self, row):
        import torch
        return torch.from_numpy(self.frame(row))

    def __getstate__(self):
        state = self.__dict__.copy()
        state['reader'] = None
        return state


def pooled_identity(pooled_dir):
    state = read_json(Path(pooled_dir) / 'pooled.json')
    if not state.get('complete'):
        raise ValueError('Pooled features are incomplete')
    return state['identity']


def verify_frames(frames, pooled_dir, pool, *, every=64):
    """pool_frame(cache frame, pool) must equal pooled.npy for every `every`-th frame and the last one."""
    mapped = np.load(Path(pooled_dir) / 'pooled.npy', mmap_mode='r', allow_pickle=False)
    if mapped.shape[0] != len(frames):
        raise ValueError('Cache frame list and pooled.npy differ in length')
    checked = sorted(set(range(0, len(frames), every)) | {len(frames) - 1})
    for i in checked:
        if not np.array_equal(pool_frame(frames.frame(i), pool), mapped[i]):
            raise ValueError(f'Cache frame {i} does not match pooled.npy; the mounted cache is not the prepared one')
    return len(checked)


class CacheBatches:
    """Same batch(rows, which) interface as internvl_router.training.DeviceData, visual [B,6,256,2048] from the cache; the
    question embedding subset stays on the device. stream(chunks, which) prefetches the chunks in order with workers."""

    def __init__(self, dataset, receipt, pooled_dir, device, *, workers=2, verify_every=64):
        import torch
        self.device = torch.device(device)
        self.arrays = dataset['arrays']
        state = pooled_identity(pooled_dir)
        self.frames = CacheFrames(receipt, state['source_index'])
        self.checked = verify_frames(self.frames, pooled_dir, state['pool'], every=verify_every)
        self.embedding = torch.from_numpy(dataset['embedding']).to(self.device)
        self.cells, self.workers = CELLS, int(workers)
        self.names = dict(router=('frame_row', 'q_offsets', 'q_tokens'), test=('test_frame_row', 'test_q_offsets', 'test_q_tokens'))
        self.executor = None
        self.reads = 0

    def frame_rows(self, rows, which='router'):
        return self.arrays[self.names[which][0]][np.asarray(rows)]

    def _load(self, unique):
        import torch
        frames = torch.from_numpy(np.stack([self.frames.frame(int(i)) for i in unique]))
        self.reads += len(unique)
        return frames.pin_memory() if self.device.type == 'cuda' else frames

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None

    def _plan(self, rows, which):
        frame_key = self.names[which][0]
        rows = np.asarray(rows)
        unique, inverse = np.unique(self.arrays[frame_key][rows].astype(np.int64), return_inverse=True)
        return rows, unique, inverse.reshape(-1)

    def _finish(self, rows, which, frames, inverse):
        import torch
        _, offsets, tokens = self.names[which]
        ids, mask = padded_batch(self.arrays[offsets], self.arrays[tokens], rows)
        ids, mask = torch.from_numpy(ids).to(self.device), torch.from_numpy(mask).to(self.device)
        frames = frames.to(self.device, non_blocking=True)
        return frames[torch.from_numpy(inverse).to(self.device)], self.embedding[ids], mask

    def batch(self, rows, which='router'):
        rows, unique, inverse = self._plan(rows, which)
        return self._finish(rows, which, self._load(unique), inverse)

    def stream(self, chunks, which='router'):
        """Yield batch(chunk, which) for every chunk, in order, reading up to 2*workers chunks ahead on the thread pool."""
        plans = [self._plan(rows, which) for rows in chunks]
        if not self.workers:
            for rows, unique, inverse in plans:
                yield self._finish(rows, which, self._load(unique), inverse)
            return
        if self.executor is None:
            from concurrent.futures import ThreadPoolExecutor
            self.frames.frame(0)                                 # open the reader once, before the threads share it
            self.executor = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix='frames')
        pending = deque()
        upcoming = iter(plans)
        for plan in upcoming:
            pending.append((plan, self.executor.submit(self._load, plan[1])))
            if len(pending) >= 2 * self.workers:
                break
        while pending:
            (rows, _, inverse), future = pending.popleft()
            nxt = next(upcoming, None)
            if nxt is not None:
                pending.append((nxt, self.executor.submit(self._load, nxt[1])))
            yield self._finish(rows, which, future.result(), inverse)


def assign_frames(arrays, world=2):
    """Train frames -> rank, balanced: frames sorted by their number of train questions (descending, ties by frame row) are
    dealt in snake order 0,1,1,0,... Returns `rank_of` (-1 for frames without train rows) and the frame rows of each rank."""
    train = arrays['frame_row'][arrays['split'] == 0].astype(np.int64)
    counts = np.bincount(train, minlength=int(arrays['frame_row'].max()) + 1)
    frames = np.flatnonzero(counts)
    frames = frames[np.lexsort((frames, -counts[frames]))]
    position = np.arange(len(frames))
    lane = position % world
    rank = np.where((position // world) % 2 == 0, lane, world - 1 - lane)
    rank_of = np.full(len(counts), -1, dtype=np.int64)
    rank_of[frames] = rank
    return rank_of, [np.sort(frames[rank == r]) for r in range(world)]


class GpuFrames:
    """The train frames of one rank, resident on `device` as one fp16 tensor [n,6,256,2048]; batch(rows) like DeviceData.
    Frames are read in cache order (sequential reads) and every `verify_every`-th one is checked against pooled.npy."""

    def __init__(self, dataset, receipt, pooled_dir, device, owned, *, verify_every=64, chunk=16, log=print):
        import torch
        self.device = torch.device(device)
        self.arrays = dataset['arrays']
        state = pooled_identity(pooled_dir)
        frames = CacheFrames(receipt, state['source_index'])
        mapped = np.load(Path(pooled_dir) / 'pooled.npy', mmap_mode='r', allow_pickle=False)
        owned = np.asarray(owned, dtype=np.int64)
        if len(np.unique(owned)) != len(owned) or len(owned) and (owned.min() < 0 or owned.max() >= len(frames)):
            raise ValueError('Owned frames must be unique pooled frame rows')
        order = owned[np.argsort(np.asarray(frames.source_index)[owned], kind='stable')]
        self.slot = np.full(len(frames), -1, dtype=np.int64)
        self.data = torch.empty((len(order), 6, CELLS, 2048), dtype=torch.float16, device=self.device)
        started, checked = time.monotonic(), 0
        for start in range(0, len(order), chunk):
            rows = order[start:start + chunk]
            block = np.stack([frames.frame(r) for r in rows])
            for row, frame in zip(rows, block):
                if row % verify_every == 0 or (checked == 0 and row == rows[0]):
                    if not np.array_equal(pool_frame(frame, state['pool']), mapped[row]):
                        raise ValueError(f'Cache frame {row} does not match pooled.npy; the mounted cache is not the prepared one')
                    checked += 1
            self.data[start:start + len(rows)] = torch.from_numpy(block).to(self.device)
            self.slot[rows] = np.arange(start, start + len(rows))
        self.checked, self.seconds = checked, time.monotonic() - started
        self.bytes = self.data.numel() * self.data.element_size()
        self.embedding = torch.from_numpy(dataset['embedding']).to(self.device)
        self.cells = CELLS
        log(f'GpuFrames: {len(order)} frames, {self.bytes / 2 ** 30:.2f} GiB on {self.device}, loaded in {self.seconds:.0f} s, '
            f'{checked} checked against pooled.npy')

    def batch(self, rows, which='router'):
        import torch
        if which != 'router':
            raise ValueError('GpuFrames only holds train frames')
        rows = np.asarray(rows)
        slots = self.slot[self.arrays['frame_row'][rows]]
        if (slots < 0).any():
            raise ValueError('A row\'s frame is not held on this GPU')
        ids, mask = padded_batch(self.arrays['q_offsets'], self.arrays['q_tokens'], rows)
        ids, mask = torch.from_numpy(ids).to(self.device), torch.from_numpy(mask).to(self.device)
        return self.data[torch.from_numpy(slots).to(self.device)], self.embedding[ids], mask
