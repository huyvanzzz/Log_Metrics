"""Deterministic committed-cursor replay and bounded CPU feature loading."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def epoch_order(count, epoch, seed=42):
    if count<0 or epoch<0: raise ValueError('Negative count/epoch')
    generator=torch.Generator(device='cpu').manual_seed(seed+epoch)
    return torch.randperm(count,generator=generator).tolist()

class FeatureDataset(Dataset):
    def __init__(self,dataset,receipt): self.dataset=dataset; self.receipt=receipt; self.reader=None
    def __len__(self): return len(self.dataset)
    def __getitem__(self,index):
        if self.reader is None:
            from .cache import open_cache
            self.reader=open_cache(self.receipt)
        row=self.dataset[index]
        return dict(row,projected=np.array(self.reader[row['feature_index']],dtype=np.float16,copy=True))
    def __getstate__(self):
        state=self.__dict__.copy();state['reader']=None;return state

def collate(rows):
    length=max(len(row['input_ids']) for row in rows)
    ids=torch.full((len(rows),length),2,dtype=torch.long)
    labels=torch.full_like(ids,-100); mask=torch.zeros_like(ids)
    for i,row in enumerate(rows):
        n=len(row['input_ids'])
        ids[i,:n]=torch.as_tensor(np.asarray(row['input_ids']).copy(),dtype=torch.long)
        labels[i,:n]=torch.as_tensor(np.asarray(row['labels']).copy(),dtype=torch.long)
        mask[i,:n]=1
    return {'input_ids':ids,'labels':labels,'attention_mask':mask,
            'image_positions':torch.as_tensor(np.stack([r['image_positions'] for r in rows]),dtype=torch.long),
            'projected':torch.from_numpy(np.stack([r['projected'] for r in rows])),
            'sample_ids':[r['sample_id'] for r in rows]}


def preflight_batch(dataset,cache_receipt):
    """Two shortest distinct real lengths keep the native eager oracle bounded."""
    if len(dataset)<2:raise ValueError('Right-padding preflight needs two different sequence lengths')
    if hasattr(dataset,'parent') and hasattr(dataset.parent,'offsets'):
        lengths=np.diff(dataset.parent.offsets)[dataset.start:dataset.end]
    else:
        lengths=np.asarray([len(dataset[i]['input_ids']) for i in range(len(dataset))])
    first=int(np.argmin(lengths));different=np.flatnonzero(lengths!=lengths[first])
    if not len(different):raise ValueError('Right-padding preflight needs two different sequence lengths')
    second=int(different[np.argmin(lengths[different])])
    features=FeatureDataset(dataset,cache_receipt)
    return collate([features[first],features[second]])

def make_loader(dataset,cache_receipt,batch_size,*,epoch=0,start=0,shuffle=True,workers=2):
    if not 0<=start<=len(dataset): raise ValueError('Invalid committed sample cursor')
    if batch_size<=0 or workers<0: raise ValueError('Invalid loader settings')
    order=epoch_order(len(dataset),epoch) if shuffle else list(range(len(dataset)))
    kwargs={'persistent_workers':True,'prefetch_factor':2,'multiprocessing_context':'spawn'} if workers else {}
    return DataLoader(FeatureDataset(dataset,cache_receipt),batch_size=batch_size,
                      sampler=order[start:],num_workers=workers,pin_memory=True,
                      collate_fn=collate,generator=torch.Generator(device='cpu').manual_seed(42+epoch),**kwargs)
