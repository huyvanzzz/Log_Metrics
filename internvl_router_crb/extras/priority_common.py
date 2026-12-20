import io
import json
import zipfile
import hashlib
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from internvl_router.config import K_VALUES
from internvl_router.labels import degradation
from internvl_router.model import Block
from internvl_router.training import predict_logits, precision, seed_everything
from internvl_router_reg.losses import predict_numpy
from internvl_router_reg.policy import calibrate_lambda, cost_matrix
from internvl_router_crb.model import ResidualRouter, make_model
from internvl_router_crb.training import Inputs, MAX_Q, RECIPE10, load_best
from internvl_router_crb.metrics import evaluate
from internvl_router_crb.diagnostics import permutation, corrections
from internvl_benchmark.store import digest, atomic_json

DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
precision()
gc.collect()
torch.cuda.empty_cache()


class PriorityRouter(ResidualRouter):
    def __init__(self, name):
        super().__init__(MAX_Q, frozen=True)
        self.camera = nn.Embedding(6, 256)
        self.spatial = nn.Embedding(16, 256)
        for emb in (self.camera, self.spatial):
            nn.init.normal_(emb.weight, std=0.02)
        self.attention = nn.MultiheadAttention(256, 4, dropout=0.1, batch_first=True)
        self.blocks = nn.ModuleList(Block(256, 4, 512, 0.1) for _ in range(2 if name == 'E9' else 0))
        self.gate = nn.Linear(512, 1 if name == 'E11' else 7) if name in ('E8','E11','E12') else None

    def parts(self, visual, question, mask):
        if visual.shape[1:] != (6,16,2048):
            raise ValueError('Expected MP4 features')
        with torch.no_grad():
            cls = self.text.encoder(question, mask)
            prior = self.text.head(cls)
        h = self.projection(visual.float())
        h = (h + self.camera.weight[None,:,None,:] + self.spatial.weight[None,None,:,:]).flatten(1,2)
        for block in self.blocks:
            h = block(h, torch.ones(h.shape[:2], dtype=torch.bool, device=h.device))
        cross = self.attention(cls[:,None,:], h, h, need_weights=False)[0][:,0]
        raw = self.residual(cross)
        gate = self.gate(torch.cat([cls, cross], -1)).sigmoid() if self.gate is not None else torch.ones_like(raw)
        return prior, raw, gate

    def components(self, *args):
        prior, raw, gate = self.parts(*args)
        return prior, raw * gate


def priority_score(a, rows, logits):
    # Only regression and allocation metrics are reported here. Router FLOPs differ across variants.
    m = evaluate('E0', logits, a, rows)
    r = m['router']
    prob = predict_numpy(logits)
    target = degradation(a['delta'][rows])
    marginal = abs(np.diff(prob, axis=1)-np.diff(target, axis=1))
    return dict(soft_bce=m['soft_bce'], mae=m['mae'], mse=m['mse'], global_r2=m['global_r2'],
                mean_r2=m['r2'], marginal_mae=float(marginal.mean()), mean_k=r['mean_k'],
                reached=m['reached'], deg_pct=r['deg_pct'], cvar95_pct=r['cvar95_pct'], lam=m['lam'],
                **{f'r2_{k}':val for k,val in zip(K_VALUES,m['r2_per_k'])},
                **{f'mae_{k}_{k*2}':val for k,val in zip(K_VALUES[:-1],marginal.mean(0))})


@torch.no_grad()
def record_priority(model, data, rows, path):
    model.eval()
    chunks = [model.parts(*data.batch(rows[i:i+128])) for i in range(0,len(rows),128)]
    prior, raw, gate = [torch.cat(x).cpu().numpy() for x in zip(*chunks)]
    residual = gate * raw
    logits = prior + residual
    costs = cost_matrix(data.a['prompt_length'][rows])
    fit = calibrate_lambda(predict_numpy(logits), costs, 64)
    np.savez_compressed(path, rows=rows, text_logits=prior, raw_residual_logits=raw,
                        gate_values=gate, gated_residual_logits=residual, final_logits=logits,
                        k=np.asarray(K_VALUES)[fit['classes']], d_hat=predict_numpy(logits))
    return logits, prior, gate


def export_priority(out, records):
    import matplotlib.pyplot as plt
    df = pd.DataFrame(records)
    df.to_csv(out/'comparison.csv', index=False)
    keys = ['soft_bce','mae','mean_r2','marginal_mae','mean_k','deg_pct','cvar95_pct','reached']
    display(df[['variant','checkpoint','epoch','split',*keys]])
    test = df[df.split=='test'].copy()
    test['label'] = test.variant+' · '+test.checkpoint
    fig, axes = plt.subplots(2,2,figsize=(14,max(7,len(test)*.72)),constrained_layout=True)
    for ax, key in zip(axes.flat, ('soft_bce','marginal_mae','deg_pct','cvar95_pct')):
        ax.scatter(test[key], test.label, color='#007c79')
        ax.set_title(key+' ↓')
        ax.ticklabel_format(axis='x', useOffset=False)
        ax.grid(alpha=.2)
    fig.savefig(out/'comparison.png',dpi=135)
    display(fig)
    plt.close(fig)
    dest = out.with_suffix('.zip')
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for f in out.rglob('*'):
            if f.is_file() and f.suffix != '.tmp':
                archive.write(f, f.relative_to(out.parent))
    print('Saved',dest)
    try:
        from IPython.display import FileLink
    except ImportError:
        return
    display(FileLink(str(dest)))
