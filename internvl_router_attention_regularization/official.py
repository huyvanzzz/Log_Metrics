"""Six validation-selected winners; inference uses neither teacher targets nor auxiliary loss."""
from pathlib import Path
import numpy as np


def route(work,folder,output,expected_dataset,budget):
    import torch
    from internvl_benchmark.store import atomic_json,digest
    from internvl_router_reg.policy import calibrate_lambda,cost_matrix
    from .runtime import load,predict,sigmoid
    from .data import Inputs
    work=Path(work);folder=Path(folder);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    model,state=load(folder,expected_dataset)
    cfg=state['identity']['job']['config']
    data=Inputs(work,'cuda:0',cfg['text_only'])
    z=predict(model,data,np.arange(len(data.a['prompt_length'])))
    d=sigmoid(z)
    fit=calibrate_lambda(d,cost_matrix(data.a['prompt_length']),budget)
    classes=fit.pop('classes')
    if not fit['reached']: raise ValueError(f'Official budget not reached: {fit}')
    fit.update(family=cfg['family'],alpha=cfg['alpha'],beta=cfg['beta'],text_dropout=cfg['text_dropout'],
               best_epoch=state['epoch'],checkpoint_sha256=digest(folder/'best.pt'))
    atomic_json(output/'lambda.json',fit)
    np.savez_compressed(output/'router_predictions.npz',logits=z,d_hat=d,classes=classes)
    del model,data
    torch.cuda.empty_cache()
    return classes
