"""Paired evaluation. Only validation MSE selects a checkpoint or triggers the Lite follow-up."""
import time
import numpy as np
import torch

from internvl_benchmark.store import atomic_json, digest, identity, read_json
from internvl_router.labels import degradation
from internvl_router.training import seed_everything, precision
from internvl_router_reg.training import train
from internvl_router_reg.metrics import gain_vs_fixed, policy_summary, lambda_sweep, fixed_curve, oracle_sweep
from internvl_router_reg.losses import predict_numpy
from internvl_router_crb.training import RECIPE10
from internvl_router_crb.metrics import router_cost, update_cost
from internvl_router_spatial.experiment import metrics, predict, profile, allocate
from .model import make_model
from . import LITE


def compute_cost(name, lengths):
    """Matmul FLOPs per QA. Count the visual projection once even for all seven budgets."""
    if name == 'E1':
        return router_cost('E1', lengths)
    d = 256
    length = np.asarray(lengths, np.float64)
    budgets = 7 if name in ('E3', LITE) else 1
    # Projection of full image and native text, keys, query projection and P times values.
    macs = (1536 + length)*2048*d + 1536*d*d + budgets*(16*d*d + 2*1536*16*d)
    if name in ('E2', 'E3', LITE):
        macs += budgets*3*d*d
    if name == LITE:
        macs += budgets*(d*d + 2*96*d + 2*d*d)
    else:
        size = length + 97
        macs += budgets*2*(4*size*d*d + 2*size*size*d + 2*size*d*512)
    macs += budgets*d*64 + 64*7
    return 2*macs


def evaluate(model, data, name, rows, batch, budget, sweep=False):
    a = data.a
    logits = predict(model, data, name, rows, batch)
    delta = a['delta'][rows]
    prompt = a['prompt_length'][rows]
    lengths = np.diff(a['q_offsets'])[rows]
    result, classes = metrics(logits, delta, prompt, budget)
    cost = float(compute_cost(name, lengths).mean())
    outcome = policy_summary(classes, delta, prompt, lengths, cells=16)
    update_cost(outcome['flops'], cost)
    fixed = fixed_curve(delta, prompt, lengths, cells=16)
    result.update(gain_pct=gain_vs_fixed(outcome, fixed), router_gflops=cost/1e9,
                  total_tflops=outcome['flops']['total']/1e12,
                  mean_r2=float(np.mean([v for k,v in result.items() if k.startswith('r2_') and v is not None])))
    curves = {}
    if sweep:
        points = lambda_sweep(predict_numpy(logits), delta, prompt, lengths, cells=16)
        for point in points:
            update_cost(point['flops'], cost)
        curves = dict(fixed=fixed, sweep=points, oracle=oracle_sweep(delta, prompt, lengths, cells=16))
    return result, logits, classes, curves


def fit(inputs, output, name, seed, budget, device, *, chunk=2, spatial_position=False, recipe=RECIPE10):
    from internvl_router_reg.policy import K_ARRAY
    from internvl_router.checkpoint import load
    precision()
    seed_everything(seed)
    recipe = dict(recipe, seed=seed)
    options = dict(chunk=chunk, spatial_position=spatial_position)
    folder = output/f'{name}_{seed}'
    a = inputs.a
    tr, val, test = [np.flatnonzero(a['split'] == i) for i in range(3)]
    fingerprint = identity(dict(model=name, options=options, recipe=recipe, target_k=budget,
                                data=read_json(output/'audit.json'), version=read_json(output/'version.json')))
    receipt = folder/'result.json'
    best = folder/'checkpoints/best.pt'
    if receipt.exists():
        saved = read_json(receipt)
        if saved['fingerprint'] != fingerprint or saved['best_sha'] != digest(best):
            raise ValueError(f'Incompatible checkpoint in {folder}')
        return saved['metrics']
    model = make_model(name, **options).to(device)
    gpu = torch.device(device).type == 'cuda'
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)

    def validation(m):
        stats, _, _, _ = evaluate(m, inputs, name, val, recipe['batch_size'], budget)
        return stats

    def progress(**event):
        if event['stage'] == 'epoch':
            print(name, seed, event, flush=True)

    started = time.perf_counter()
    done = train(folder, loss_name='soft_bce', model=model,
                 batch_fn=lambda rows: inputs.batch(name, rows), train_rows=tr,
                 train_targets=degradation(a['delta'][tr]), evaluate=validation,
                 recipe=recipe, fingerprint=fingerprint, progress=progress)
    elapsed = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device)/2**20 if gpu else None
    state = load(best)
    if state['fingerprint'] != fingerprint:
        raise ValueError('Best checkpoint fingerprint mismatch')
    model.load_state_dict(state['model'])
    timings = profile(model, inputs, name, test)
    timings.update(train_peak_mib=peak, best_epoch=done['best']['epoch'],
                   seconds_this_session=elapsed, epoch_s=float(np.mean([r['seconds'] for r in done['history']])))
    results = []
    for split, rows in [('val', val), ('test', test)]:
        stats, logits, classes, curves = evaluate(model, inputs, name, rows, recipe['batch_size'], budget, sweep=True)
        np.savez(folder/f'{split}.npz', rows=rows, logits=logits, selected_k=K_ARRAY[classes],
                 target=degradation(a['delta'][rows]))
        atomic_json(folder/f'{split}_curves.json', curves)
        results.append(dict(variant=name, seed=seed, split=split, **stats, **timings))
    atomic_json(receipt, dict(fingerprint=fingerprint, recipe=recipe, options=options, best_sha=digest(best),
                              metrics=results))
    return results


def lite_gate(results, seeds):
    """Require paired validation runs on all requested seeds before launching the extra experiment."""
    validation = {(r['variant'], r['seed']): r['mse'] for r in results if r['split'] == 'val'}
    references = ('E1', 'E1-Meta')
    if not all((name, seed) in validation for seed in seeds for name in (*references, 'E3')):
        return dict(run=False, reason='Need E1, E1-Meta and E3 validation results on the same seeds')
    means = {name: float(np.mean([validation[name, seed] for seed in seeds])) for name in (*references, 'E3')}
    return dict(run=means['E3'] < min(means[k] for k in references), validation_mse=means)


def route(inputs, output, name, seed, budget, device):
    from internvl_router.checkpoint import load
    folder = output/f'{name}_{seed}'
    receipt = read_json(folder/'result.json')
    path = folder/'checkpoints/best.pt'
    if digest(path) != receipt['best_sha']:
        raise ValueError('Best checkpoint checksum differs')
    saved = load(path)
    if saved['fingerprint'] != receipt['fingerprint']:
        raise ValueError('Training identity differs')
    model = make_model(name, **receipt['options']).to(device)
    model.load_state_dict(saved['model'])
    prompt = inputs.a['prompt_length']
    logits = predict(model, inputs, name, np.arange(len(prompt)), receipt['recipe']['batch_size'])
    policy = allocate(predict_numpy(logits), prompt, budget)
    classes = policy.pop('classes')
    if not policy['reached']:
        raise ValueError(f'{name} missed mean K by more than 1: {policy}')
    top = output/'official'/folder.name
    top.mkdir(parents=True, exist_ok=True)
    atomic_json(top/'lambda.json', policy)
    np.save(top/'logits.npy', logits)
    print(folder.name, policy)
    return classes, receipt['best_sha']
