"""Gather only selected raw tokens; fixed per-QA random masks and source positions."""
from pathlib import Path
import numpy as np
import torch
from internvl_benchmark.store import read_json
from internvl_router.data import load_dataset,padded_batch
from . import VARIANTS
from .selection import pool_plan,selected_geometry,random_indices


class Inputs:
    def __init__(self, work, variant, device, selection_seed=42):
        work = Path(work)
        self.variant = variant
        self.kind,self.count = VARIANTS[variant]
        self.seed = selection_seed
        dataset = load_dataset(work)
        self.a = dataset['arrays']
        self.device = torch.device(device)
        self.embedding = torch.as_tensor(dataset['embedding'],device=self.device)
        source = read_json(work/'selection_source.json')['identity']
        self.namespace = source['namespace']
        self.mapping = np.asarray(source['frames']['index'])[self.a['frame_row']]
        self.raw = np.load(source['frames']['path'],mmap_mode='r',allow_pickle=False) if self.kind!='pool' else None
        self.order = np.load(work/'importance.npy',mmap_mode='r',allow_pickle=False) if self.kind=='importance' else None
        self.pooled = None
        if self.kind=='pool':
            name = 'pooled.npy' if self.count==96 else f'adaptive{self.count}.npy'
            self.pooled = np.load(work/name,mmap_mode='r',allow_pickle=False)
            _,self.cam,self.weights = pool_plan(self.count)

    def batch(self, rows):
        rows = np.asarray(rows)
        ids,mask = padded_batch(self.a['q_offsets'],self.a['q_tokens'],rows)
        if self.kind=='pool':
            tokens = self.pooled[self.a['frame_row'][rows]].reshape(len(rows),self.count,2048)
            cameras = np.broadcast_to(self.cam,(len(rows),self.count)).copy()
            weights = np.broadcast_to(self.weights,(len(rows),self.count,16)).copy()
        else:
            indices = (np.sort(self.order[rows,:self.count],axis=1) if self.kind=='importance'
                       else random_indices(rows,self.count,self.seed,self.namespace))
            tokens = np.empty((len(rows),self.count,2048),np.float16)
            for i,row in enumerate(rows):
                tokens[i] = self.raw[self.mapping[row]].reshape(1536,2048)[indices[i]]
            cameras,weights = selected_geometry(indices)
        visual = (torch.as_tensor(tokens,device=self.device),torch.as_tensor(cameras,device=self.device),
                  torch.as_tensor(weights,device=self.device))
        return visual,self.embedding[torch.as_tensor(ids,device=self.device)],torch.as_tensor(mask,device=self.device)
