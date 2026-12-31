"""Use existing frozen MP4/text features; only add a 96-way teacher distribution."""
from pathlib import Path
import numpy as np
from .math import pool_importance


def prepare_importance(work,output,nll,target):
    import router_kaggle as rk
    from internvl_benchmark.store import read_json,atomic_json,digest
    from internvl_router_token_inputs.prepare import find_target
    work=Path(work);output=Path(output)
    policy=read_json(Path(nll).with_name('manifest.json'))['policy']
    rows,_,subset=rk.read_subset(nll,'main')
    if subset!=policy['subset_id']:
        raise ValueError('NLL/teacher QA order differs')
    root=find_target(target,policy)
    source={k:policy[k] for k in ('subset_id','cache_id','model','dependency_revision')}
    scores=rk.open_target(root,rows,source)
    signature=dict(nll=read_json(Path(nll).with_name('export.json'))['sha256'],attention=policy['targets_sha256'],
                   dataset=digest(work/'manifest.json'),pool='camera-wise nonoverlapping 4x4 sum; normalize over 96')
    receipt=work/'importance96.json'
    if receipt.exists():
        old=read_json(receipt)
        if old['identity']!=signature or old['sha256']!=digest(work/'importance96.npz'):
            raise ValueError('Stale importance supervision cache')
        return old
    p,valid=pool_importance(scores)
    np.savez(work/'importance96.npz',p=p,valid=valid)
    audit=dict(identity=signature,sha256=digest(work/'importance96.npz'),count=len(p),
        nonnegative_scores=True,invalid_teacher_rows=int((~valid).sum()),source=str(root),
        zero_teacher_policy='exclude from alignment; still use MSE')
    atomic_json(receipt,audit)
    atomic_json(output/'attention_teacher_audit.json',audit)
    return audit


class Inputs:
    def __init__(self,work,device,text_only=False):
        import torch
        from internvl_router_crb.training import Inputs as BaseInputs
        self.base=BaseInputs(Path(work),'E0' if text_only else 'E1',device)
        self.a=self.base.a
        self.device=device
        path=Path(work)/'importance96.npz'
        self.teacher=None;self.teacher_valid=None
        if path.exists():
            with np.load(path,allow_pickle=False) as f:
                self.teacher=torch.as_tensor(f['p'],device=device)
                self.teacher_valid=torch.as_tensor(f['valid'],device=device)

    def batch(self,rows,visual_rows=None):
        visual,question,mask=self.base.batch(rows)
        if visual_rows is not None and visual is not None:
            visual=self.base.batch(visual_rows)[0]
        return visual,question,mask
