"""Reuse the checked CRB pooled data and QA order; never synthesize training labels."""
import json
from pathlib import Path
import numpy as np
import torch
from internvl_benchmark.store import digest, identity, atomic_json
from internvl_router.data import load_dataset, padded_batch
from internvl_router.pooled import verify_pooled
from internvl_router.labels import degradation


def bind_ids(folder, records):
    folder = Path(folder)
    a = load_dataset(folder)['arrays']
    ids = [identity(dict(frame=r['frame_key'], question=r['question'], answer=r['answer'], row=i))
           for i, r in enumerate(records)]
    from internvl_router.labels import delta_matrix
    if len(ids) != len(a['prompt_length']) or not np.allclose(delta_matrix(records), a['delta'], rtol=0, atol=0):
        raise ValueError('QA order/delta differ from prepared data')
    atomic_json(folder/'qa_ids.json', dict(ids=ids, dataset_sha=digest(folder/'dataset.npz'),
                ids_sha=identity(ids), definition='sha256(frame,question,answer,original_row)'))


class Inputs:
    def __init__(self, folder, device='cpu', *, production=True):
        self.folder = Path(folder)
        dataset = load_dataset(self.folder)
        self.a = a = dataset['arrays']
        self.meta = dataset['meta']
        verify_pooled(self.folder, expected_pool=4)
        self.visual = np.load(self.folder/'pooled.npy', mmap_mode='r')
        if self.visual.shape[1:] != (6,16,2048) or self.visual.dtype != np.float16:
            raise ValueError('E1 requires six cameras, 16 pooled cells and 2048 channels')
        receipt = json.loads((self.folder/'qa_ids.json').read_text())
        self.ids = np.asarray(receipt['ids'])
        if receipt['dataset_sha'] != digest(self.folder/'dataset.npz') or receipt['ids_sha'] != identity(receipt['ids']) or len(set(self.ids)) != len(self.ids):
            raise ValueError('QA identity receipt mismatch')
        if len(self.ids) != len(a['prompt_length']) or (a['frame_row'] < 0).any() or a['frame_row'].max() >= len(self.visual):
            raise ValueError('QA/frame mapping invalid')
        self.device = torch.device(device)
        self.embedding = torch.as_tensor(dataset['embedding'], device=self.device)
        self.target = degradation(a['delta']).astype('float32')
        if self.target.shape != (len(self.ids),7) or not np.isfinite(a['delta']).all() or not np.isfinite(self.target).all():
            raise ValueError('Invalid training labels: baseline has no mask; repair source, do not impute')
        self.rows = [np.flatnonzero(a['split'] == i) for i in range(3)]
        if not all(len(x) for x in self.rows) or not np.isin(a['split'], [0,1,2]).all():
            raise ValueError('Need train/val/test split')
        frame_split={}
        for frame,split in zip(a['frame_row'],a['split']):
            if frame_split.setdefault(int(frame),int(split))!=split:
                raise ValueError('Frame leakage across splits')
        if production:
            from internvl_router_crb.reference import SPLIT
            if not np.array_equal(a['split'], SPLIT):
                raise ValueError('Core runs require exact original E1 split; smoke data must be explicit')
        self.fingerprint = identity(dict(manifest=digest(self.folder/'manifest.json'),
            pooled=digest(self.folder/'pooled.npy'), layout=digest(self.folder/'pooled.json'),
            ids=receipt['ids_sha'], split=identity(a['split'].tolist())))

    def batch(self, rows):
        rows = np.asarray(rows)
        ids, mask = padded_batch(self.a['q_offsets'], self.a['q_tokens'], rows)
        q = self.embedding[torch.as_tensor(ids, device=self.device)]
        visual = torch.as_tensor(np.array(self.visual[self.a['frame_row'][rows]], copy=True), device=self.device)
        return visual, q, torch.as_tensor(mask, dtype=torch.bool, device=self.device)
