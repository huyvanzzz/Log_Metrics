import numpy as np
import torch
from internvl_benchmark.store import atomic_json, read_json, identity, digest
from internvl_router.config import RECIPE
from internvl_router.data import load_dataset, padded_batch
from internvl_router.training import DeviceData, precision, seed_everything, predict_logits
from internvl_router.labels import degradation
from internvl_router_reg.training import train
from internvl_router_reg.losses import predict_numpy
from internvl_router_reg.policy import calibrate_lambda, cost_matrix
from . import VISION, ATTENTION, BUDGET, EPOCHS
from .data import MAX_Q
from .model import Ablation
from .metrics import evaluate

RECIPE10 = dict(RECIPE, epochs=EPOCHS)


class Inputs:
    def __init__(self, work, variant, device):
        dataset = load_dataset(work)
        self.a = dataset['arrays']
        self.device = device
        self.vision = DeviceData(dataset, work/'pooled.npy', device) if variant in VISION else None
        self.text_only = variant in ('E0', 'E2')
        if self.text_only:
            self.embedding = torch.as_tensor(dataset['embedding'], device=device)
        self.stats = torch.as_tensor(self.a['stats'], device=device) if variant in ATTENTION else None

    def batch(self, rows):
        visual = question = mask = stats = None
        if self.vision is not None:
            visual, question, mask = self.vision.batch(rows)
        elif self.text_only:
            ids, mask = padded_batch(self.a['q_offsets'], self.a['q_tokens'], rows)
            question = self.embedding[torch.as_tensor(ids, device=self.device)]
            mask = torch.as_tensor(mask, device=self.device)
        if self.stats is not None:
            stats = self.stats[torch.as_tensor(rows, device=self.device)]
        return (visual, stats), question, mask


def load_best(trained, variant, device):
    meta = read_json(trained/variant/'model.json')
    path = trained/variant/'checkpoints/best.pt'
    if (digest(path) != meta['best_sha'] or meta['variant'] != variant or
            digest(trained/'scaler.json') != meta['scaler'] or meta['recipe'] != RECIPE10):
        raise ValueError(f'Incompatible checkpoint for {variant}')
    state = torch.load(path, weights_only=True, map_location='cpu')
    if state['fingerprint'] != meta['fingerprint'] or state['loss'] != 'soft_bce':
        raise ValueError('Checkpoint training identity mismatch')
    model = Ablation(variant, MAX_Q)
    model.load_state_dict(state['model'], strict=True)
    return model.eval().to(device)


def fit(work, output, variant, device='cuda:0'):
    precision()
    seed_everything(RECIPE10['seed'])
    folder = output/variant
    folder.mkdir(exist_ok=True, parents=True)
    data = Inputs(work, variant, device)
    model = Ablation(variant, MAX_Q).to(device)
    a = data.a
    tr, val, test = [np.flatnonzero(a['split'] == i) for i in range(3)]
    meta = dict(variant=variant, recipe=RECIPE10, scaler=digest(output/'scaler.json'),
                dataset=digest(work/'manifest.json'), parameters=sum(p.numel() for p in model.parameters()),
                code=read_json(work/'version.json'))
    fingerprint = identity(meta)
    validation = {}

    def validate(m):
        metric = evaluate(variant, predict_logits(m, data.batch, val), a, val)
        validation.update({k: metric[k] for k in ('mae','r2','soft_bce')},
                          cvar95_pct=metric['router']['cvar95_pct'])
        return dict(loss=metric['soft_bce'], mse=metric['mse'], deg_pct=metric['router']['deg_pct'],
                    gain_pct=metric['gain_vs_fixed_pct'], mean_k=metric['router']['mean_k'])

    def progress(**event):
        if event['stage'] == 'epoch':
            atomic_json(folder/f"val_{event['epoch']:02d}.json", validation)
            print(variant, event, validation, flush=True)

    done = train(folder, loss_name='soft_bce', model=model, batch_fn=data.batch, train_rows=tr,
                 train_targets=degradation(a['delta'][tr]), evaluate=validate, recipe=RECIPE10,
                 fingerprint=fingerprint, progress=progress)
    meta.update(fingerprint=fingerprint, best_sha=digest(folder/'checkpoints/best.pt'), best=done['best'])
    atomic_json(folder/'model.json', meta)
    model = load_best(output, variant, device)
    report = dict(meta=meta, history=done['history'])
    for event in report['history']:
        path = folder/f"val_{event['epoch']:02d}.json"
        if path.exists():
            event.update(read_json(path))
    for split, rows in (('val',val), ('test',test)):
        logits = predict_logits(model, data.batch, rows)
        report[split] = evaluate(variant, logits, a, rows, sweep=True)
        np.savez(folder/f'offline_{split}.npz', rows=rows, logits=logits, d_hat=predict_numpy(logits))
    atomic_json(folder/'offline.json', report)


def route(work, trained, output, variant, device='cuda:0'):
    precision()
    data = Inputs(work, variant, device)
    model = load_best(trained, variant, device)
    prompts = data.a['prompt_length']
    logits = predict_logits(model, data.batch, np.arange(len(prompts)))
    if not np.isfinite(logits).all():
        raise ValueError('Nonfinite test logits')
    fit = calibrate_lambda(predict_numpy(logits), cost_matrix(prompts), BUDGET)
    classes = fit.pop('classes')
    if not fit['reached']:
        raise ValueError(f'{variant} failed to reach the mean budget: {fit}')
    folder = output/variant
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder/'lambda.json', fit)
    np.save(folder/'logits.npy', logits)
    print(variant, fit)
    return classes
