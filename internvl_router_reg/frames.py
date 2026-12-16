"""POOL=1 router input read straight from the mounted projected cache (no 24 GB pooled copy in /kaggle/working).

The frames are exactly those of prepared/pooled.npy, in the same order: `source_index` of pooled.json maps each pooled frame
row to its cache feature index. A sample of frames is checked against pooled.npy (pool_frame(cache frame, POOL) must equal
the stored pooled frame byte for byte) before anything is trained on them.

Loading follows internvl_lora.data: a Dataset that opens its CacheReader lazily in each worker and never pickles it, and a
DataLoader with spawn workers and pinned memory. The batches are fixed by the main process (a batch_sampler of unique frame
rows per micro-batch), so the workers only read frames and the result does not depend on the number of workers."""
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


def stack(items):
    import torch
    return torch.stack(items)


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
        import torch
        rows, unique, inverse = self._plan(rows, which)
        frames = torch.stack([self.frames[int(i)] for i in unique])
        return self._finish(rows, which, frames, inverse)

    def stream(self, chunks, which='router'):
        """Yield batch(chunk, which) for every chunk, in order, reading frames ahead with the DataLoader workers."""
        import torch
        from torch.utils.data import DataLoader
        plans = [self._plan(rows, which) for rows in chunks]
        if not plans:
            return
        kwargs = dict(multiprocessing_context='spawn', prefetch_factor=2) if self.workers else {}
        loader = DataLoader(self.frames, batch_sampler=[unique.tolist() for _, unique, _ in plans], num_workers=self.workers,
                            pin_memory=self.device.type == 'cuda', collate_fn=stack, **kwargs)
        for (rows, _, inverse), frames in zip(plans, loader):
            yield self._finish(rows, which, frames, inverse)
