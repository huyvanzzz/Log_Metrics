"""Pinned E1 training recipe, policy calibration, test interventions and official routing."""
import time
import numpy as np
import torch
from internvl_benchmark.store import atomic_json, digest, identity, read_json
from internvl_router.checkpoint import load
from internvl_router.labels import degradation, cvar
from internvl_router.training import seed_everything, precision
from internvl_router_reg.losses import predict_numpy
from internvl_router_reg.metrics import r2_per_k
from internvl_router_reg.policy import K_ARRAY, calibrate_lambda, cost_matrix
from internvl_router_reg.training import train
from internvl_router_crb.training import RECIPE10
from . import VARIANTS
from .model import make_router


def allocate(prediction, prompt, budget):
    return calibrate_lambda(prediction, cost_matrix(prompt), budget)


def metrics(logits, delta, prompt, budget):
    pred = predict_numpy(logits)
    truth = degradation(delta)
    policy = allocate(pred, prompt, budget)
    oracle = allocate(truth, prompt, budget)
    chosen = policy['classes']
    realized = truth[np.arange(len(pred)), chosen]
    error = pred - truth
    variance = ((truth - truth.mean()) ** 2).sum()
    result = dict(mse=float((error ** 2).mean()), mae=float(np.abs(error).mean()),
                  global_r2=float(1 - (error ** 2).sum() / variance) if variance else None,
                  loss=float((np.logaddexp(0., logits.astype(float)) - logits * truth).mean()),
                  allocation_accuracy=float((chosen == oracle['classes']).mean()),
                  mean_k=policy['mean_k'], reached=policy['reached'], lam=policy['lam'],
                  deg_pct=float(realized.mean() * 100), cvar95_pct=float(cvar(realized) * 100))
    for k, score in zip(K_ARRAY, r2_per_k(pred, truth)):
        result[f'r2_{k}'] = float(score) if np.isfinite(score) else None
    return result, chosen


@torch.inference_mode()
def predict(model, inputs, name, rows, batch_size, **changes):
    model.eval()
    result = []
    for start in range(0, len(rows), batch_size):
        ids = rows[start:start + batch_size]
        kwargs = {k: v[start:start + batch_size] if isinstance(v, np.ndarray) else v
                  for k, v in changes.items()}
        result.append(model(*inputs.batch(name, ids, **kwargs)).cpu().numpy())
    logits = np.concatenate(result)
    if logits.shape != (len(rows), 7) or not np.isfinite(logits).all():
        raise ValueError('Invalid predicted curve')
    return logits


def interventions(name, rows, frames, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    donor = np.empty_like(rows)
    donor[order] = rows[np.roll(order, 1)]
    if name in ('E3', 'E5b', 'E5c'):
        yield 'shuffle_coverage', dict(coverage_rows=donor)
        yield 'uniform_coverage', dict(uniform=True)
    if name == 'E5c':
        yield 'shuffle_distance', dict(distance_rows=donor)
    if name.startswith('E5'):
        yield 'zero_visual', dict(zero_visual=True)
        # A cyclic shift by the largest group separates every frame from itself.
        _, frame_ids = np.unique(frames[rows], return_inverse=True)
        shuffled_frames = rng.permutation(frame_ids.max() + 1)
        sorted_ids = np.argsort(shuffled_frames[frame_ids], kind='stable')
        width = np.bincount(frames[rows]).max()
        if 2 * width > len(rows):
            raise ValueError('Cannot shuffle across distinct frames')
        other = np.empty_like(rows)
        other[sorted_ids] = rows[np.roll(sorted_ids, width)]
        yield 'shuffle_branch', dict(visual_rows=other, coverage_rows=other, distance_rows=other)


@torch.inference_mode()
def profile(model, inputs, name, rows):
    device = next(model.parameters()).device
    args = inputs.batch(name, rows[:1])
    model.eval()
    for _ in range(5):
        model(*args)
    gpu = device.type == 'cuda'
    if gpu:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
    start = time.perf_counter()
    for _ in range(50):
        model(*args)
    if gpu:
        torch.cuda.synchronize(device)
    return dict(router_ms=(time.perf_counter()-start)*1000/50,
                forward_extra_mib=(torch.cuda.max_memory_allocated(device)-base)/2**20 if gpu else None,
                parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))


def fit(inputs, output, name, seed, budget, device, recipe=RECIPE10):
    if name not in VARIANTS:
        raise ValueError(name)
    precision()
    recipe = dict(recipe, seed=seed)
    seed_everything(seed)
    model = make_router(name).to(device)
    folder = output/f'{name}_{seed}'
    arrays = inputs.a
    tr, val, test = [np.flatnonzero(arrays['split'] == i) for i in range(3)]
    targets = degradation(arrays['delta'][tr])
    audit = read_json(output/'audit.json')
    # Exclude machine-specific extraction timings when resuming on a fresh Kaggle session.
    features = audit.pop('features')
    audit['feature_sha'] = features['sha']
    fingerprint = identity(dict(variant=name, recipe=recipe, budget=budget,
                                audit=audit, version=read_json(output/'version.json')))
    if torch.device(device).type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    def evaluate(model):
        logits = predict(model, inputs, name, val, recipe['batch_size'])
        stats, _ = metrics(logits, arrays['delta'][val], arrays['prompt_length'][val], budget)
        fixed = degradation(arrays['delta'][val, list(K_ARRAY).index(budget)]).mean() * 100
        return dict(stats, gain_pct=100 * (1 - stats['deg_pct'] / max(fixed, 1e-12)))

    def progress(**event):
        if event['stage'] == 'epoch':
            print(name, seed, event, flush=True)

    done = train(folder, loss_name='soft_bce', model=model,
                 batch_fn=lambda rows: inputs.batch(name, rows), train_rows=tr, train_targets=targets,
                 evaluate=evaluate, recipe=recipe, fingerprint=fingerprint, progress=progress)
    peak = torch.cuda.max_memory_allocated(device)/2**20 if torch.device(device).type == 'cuda' else None
    best = folder/'checkpoints/best.pt'
    saved = load(best)
    if saved['fingerprint'] != fingerprint:
        raise ValueError('Wrong checkpoint for this dataset or seed')
    model.load_state_dict(saved['model'])
    timings = profile(model, inputs, name, test)
    timings.update(train_peak_mib=peak, best_epoch=done['best']['epoch'])
    results = []
    for split, rows in [('val', val), ('test', test)]:
        cases = [('original', {})]
        if split == 'test':
            cases.extend(interventions(name, rows, arrays['frame_row'], seed))
        for action, kwargs in cases:
            logits = predict(model, inputs, name, rows, recipe['batch_size'], **kwargs)
            scores, classes = metrics(logits, arrays['delta'][rows], arrays['prompt_length'][rows], budget)
            results.append(dict(variant=name, seed=seed, split=split, intervention=action,
                                **scores, **(timings if action == 'original' else {})))
            if action == 'original':
                np.savez(folder/f'{split}.npz', rows=rows, logits=logits, selected_k=K_ARRAY[classes],
                         target=degradation(arrays['delta'][rows]))
    atomic_json(folder/'result.json', dict(fingerprint=fingerprint, recipe=recipe, best_sha=digest(best),
                                           metrics=results))
    return results


def route(inputs, output, name, seed, budget, device):
    folder = output/f'{name}_{seed}'
    receipt = read_json(folder/'result.json')
    path = folder/'checkpoints/best.pt'
    if digest(path) != receipt['best_sha']:
        raise ValueError('Best checkpoint checksum differs')
    state = load(path)
    if state['fingerprint'] != receipt['fingerprint']:
        raise ValueError('Wrong training run')
    model = make_router(name).to(device)
    model.load_state_dict(state['model'])
    prompt = inputs.a['prompt_length']
    logits = predict(model, inputs, name, np.arange(len(prompt)), receipt['recipe']['batch_size'])
    fit = allocate(predict_numpy(logits), prompt, budget)
    classes = fit.pop('classes')
    print(name, seed, fit)
    if not fit['reached']:
        raise ValueError('Cannot match requested mean K within one token')
    root = output/'official'/folder.name
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root/'lambda.json', fit)
    np.save(root/'logits.npy', logits)
    return classes, receipt['best_sha']
