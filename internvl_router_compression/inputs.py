"""Frame-addressed input, preserving E1 QA order and frozen native text embeddings."""
from pathlib import Path
import shutil
import numpy as np
import torch
from tqdm.auto import tqdm

from internvl_benchmark.store import read_json, atomic_json
from internvl_router.data import load_dataset, padded_batch


def visual_source(work, projected, stage='auto'):
    """Stage each unique QA frame once on local scratch if space permits."""
    from internvl_analysis.runtime import find_cache
    root = Path(find_cache(projected))
    layout = read_json(work/'pooled.json')['identity']
    index = read_json(root/'index.json')
    source = [index[key] for key in layout['frame_keys']]
    if source != layout['source_index']:
        raise ValueError('Projected frame mapping changed after E1 input preparation')
    array = np.load(root/'projected.npy', mmap_mode='r', allow_pickle=False)
    if array.dtype != np.float16 or array.shape[1:] != (6, 256, 2048):
        raise ValueError('Expected original connector tokens [frame,6,256,2048] FP16')
    size = len(source) * array[0].nbytes
    path = work/'frames.npy'
    meta = work/'frames.json'
    if meta.exists():
        if read_json(meta) != layout or not path.exists():
            raise ValueError('Different raw frame cache. Use fresh scratch space.')
    elif stage is True or (stage == 'auto' and shutil.disk_usage(work).free > size + 6*2**30):
        print(f'Staging {len(source)} frames on scratch ({size/2**30:.2f} GiB)')
        pending = work/'frames.partial.npy'
        dest = np.lib.format.open_memmap(pending, mode='w+', dtype=array.dtype,
                                         shape=(len(source), *array.shape[1:]))
        for i in tqdm(np.argsort(source), desc='Copy unique projected frames'):
            dest[i] = array[source[i]]
        dest.flush()
        del dest
        pending.replace(path)
        atomic_json(meta, layout)
    else:
        print('Reading projected.npy from the validated input mount')
        return dict(path=str(root/'projected.npy'), index=source)
    return dict(path=str(path), index=list(range(len(source))))


class Inputs:
    """Keep the frozen vocabulary on device. Gather raw frames only for the active minibatch."""
    def __init__(self, work, source, device):
        dataset = load_dataset(work)
        self.a = dataset['arrays']
        self.device = torch.device(device)
        self.embedding = torch.as_tensor(dataset['embedding'], device=device)
        self.frames = np.asarray(source['index'])[self.a['frame_row']]
        self.raw = np.load(source['path'], mmap_mode='r', allow_pickle=False)
        self.pooled = np.load(work/'pooled.npy', mmap_mode='r', allow_pickle=False)
        if (self.raw.shape[1:] != (6,256,2048) or self.raw.dtype != np.float16
                or self.pooled.shape != (len(source['index']),6,16,2048)
                or self.frames.min() < 0 or self.frames.max() >= len(self.raw)):
            raise ValueError('Invalid raw/pooled frame dimensions')

    def batch(self, name, rows):
        ids, mask = padded_batch(self.a['q_offsets'], self.a['q_tokens'], rows)
        ids = torch.as_tensor(ids, device=self.device)
        if name == 'E1':
            frames = self.pooled[self.a['frame_row'][rows]]
        else:
            frames = self.raw[self.frames[rows]]
        visual = torch.from_numpy(frames).to(self.device)
        return visual, self.embedding[ids], torch.as_tensor(mask, device=self.device)
