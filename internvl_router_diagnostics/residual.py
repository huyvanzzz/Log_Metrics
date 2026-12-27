"""Experiment 5: Within-template Residual Prediction (R0, R1, R2) trained with MSE loss."""
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from internvl_benchmark.store import atomic_json, digest, identity, read_json
from internvl_router import checkpoint as store
from internvl_router.config import validate_recipe
from internvl_router.training import precision, seed_everything, predict_logits
from internvl_router_crb.data import MAX_Q
from internvl_router_crb.training import Inputs, RECIPE10
from . import BUDGET, K_VALUES
from .analysis import degradation_np, evaluate_curve_predictions
from .models import make_residual_model, router_cost_diag


def residual_metrics(pred_r, true_r):
    """MSE, MAE, per-K R2, mean R2, and global R2 on residual targets."""
    pred = np.asarray(pred_r, dtype=np.float64)
    truth = np.asarray(true_r, dtype=np.float64)
    err = pred - truth
    mse = float(np.mean(err ** 2))
    mae = float(np.mean(np.abs(err)))
    r2_per_k = []
    for j in range(truth.shape[1]):
        var = float(np.sum((truth[:, j] - truth[:, j].mean()) ** 2))
        r2_per_k.append(float(1.0 - np.sum(err[:, j] ** 2) / var) if var > 0 else float('nan'))
    total_var = float(np.sum((truth - truth.mean()) ** 2))
    global_r2 = float(1.0 - np.sum(err ** 2) / total_var) if total_var > 0 else float('nan')
    return dict(
        res_mse=mse,
        res_mae=mae,
        res_r2_per_k=r2_per_k,
        res_r2_mean=float(np.nanmean(r2_per_k)),
        res_r2_global=global_r2,
        pred_std=float(pred.std()),
        truth_std=float(truth.std()),
    )


def evaluate_residual_variant(variant, pred_r, template_pred, arrays, rows, *, sweep=False):
    """Evaluate both residual accuracy and reconstructed degradation budget allocation."""
    delta = arrays['delta'][rows]
    truth_d = degradation_np(delta)
    tpl_d = np.asarray(template_pred, dtype=np.float64)
    true_r = truth_d - tpl_d
    res = residual_metrics(pred_r, true_r)

    recon_d = np.clip(tpl_d + np.asarray(pred_r, dtype=np.float64), 0.0, 1.0)
    prompt = arrays['prompt_length'][rows]
    qlen = np.diff(arrays['q_offsets'])[rows]
    cost = float(router_cost_diag(variant, qlen).mean())
    curve = evaluate_curve_predictions(
        variant, recon_d, delta, prompt, qlen, router_flops_val=cost, target_mean_k=BUDGET, sweep=sweep
    )
    curve.update(res)
    return curve


def train_residual_loop(folder, *, model, batch_fn, train_rows, train_targets, evaluate, recipe, fingerprint):
    """Strict-FP32 MSE training loop for linear residual outputs, resumable at epoch boundaries."""
    recipe = validate_recipe(recipe)
    folder = Path(folder)
    (folder / 'checkpoints').mkdir(parents=True, exist_ok=True)
    complete = folder / 'training_complete.json'
    if complete.exists():
        done = read_json(complete)
        if done['fingerprint'] != fingerprint:
            raise ValueError('Completed residual training belongs to another identity')
        return done
    precision()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=recipe['lr'], weight_decay=recipe['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=recipe['gamma'])
    train_rows = np.asarray(train_rows)
    targets = torch.from_numpy(np.asarray(train_targets, dtype=np.float32))
    epochs_done, best, history = 0, None, []
    latest = folder / 'checkpoints' / 'latest.pt'
    if latest.exists():
        saved = store.load(latest)
        if saved['fingerprint'] != fingerprint or saved['loss'] != 'residual_mse':
            raise ValueError('Residual checkpoint identity differs; choose a new OUTPUT')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        epochs_done, best, history = saved['epochs_done'], saved['best'], saved['history']
        store.restore_rng(saved['rng'])
        del saved
    else:
        seed_everything(recipe['seed'])

    log = folder / 'training.jsonl'
    batch = recipe['batch_size']
    steps = math.ceil(len(train_rows) / batch)
    for epoch in range(epochs_done, recipe['epochs']):
        generator = torch.Generator().manual_seed(recipe['seed'] + epoch)
        order = torch.randperm(len(train_rows), generator=generator).numpy()
        model.train()
        started, total, seen = time.monotonic(), 0.0, 0
        for step in range(steps):
            index = order[step * batch:(step + 1) * batch]
            visual, question, mask = batch_fn(train_rows[index])
            pred = model(visual, question, mask)
            loss = F.mse_loss(pred, targets[index].to(pred.device), reduction='mean')
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite residual MSE loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, recipe['clip'], error_if_nonfinite=True)
            optimizer.step()
            value = float(loss.detach())
            total, seen = total + value * len(index), seen + len(index)
        scheduler.step()
        model.eval()
        metrics = evaluate(model)
        row = dict(
            epoch=epoch + 1,
            train_mse=total / max(seen, 1),
            val_res_mse=metrics['res_mse'],
            val_res_r2=metrics['res_r2_mean'],
            val_recon_mse=metrics['mse'],
            val_deg_pct=metrics['router']['deg_pct'],
            val_gain_pct=metrics['gain_vs_fixed_pct'],
            val_mean_k=metrics['router']['mean_k'],
            lr=optimizer.param_groups[0]['lr'],
            seconds=time.monotonic() - started,
        )
        improved = best is None or metrics['res_mse'] < best['res_mse']
        if improved:
            best = dict(epoch=epoch + 1, res_mse=metrics['res_mse'], res_r2=metrics['res_r2_mean'])
        history.append(row)
        state = store.checkpoint_state(
            model, optimizer, scheduler, epochs_done=epoch + 1, best=best, history=history,
            fingerprint=fingerprint, loss='residual_mse',
        )
        if improved:
            store.atomic_save(
                dict(model=model.state_dict(), epoch=epoch + 1, metrics=best,
                     fingerprint=fingerprint, loss='residual_mse'),
                folder / 'checkpoints' / 'best.pt',
            )
        store.atomic_save(state, latest)
        with log.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, sort_keys=True) + '\n')
        print(f"  epoch {epoch + 1:02d}/{recipe['epochs']} | train_mse={row['train_mse']:.6f} "
              f"| val_res_mse={row['val_res_mse']:.6f} | val_res_r2={row['val_res_r2']:.4f} "
              f"| val_deg={row['val_deg_pct']:.3f}%", flush=True)
    result = dict(complete=True, fingerprint=fingerprint, loss='residual_mse',
                  epochs=recipe['epochs'], best=best, history=history)
    atomic_json(complete, result)
    return result


def fit_residual(work, output, variant, template_preds, *, device='cuda:0', recipe=None):
    """Train and evaluate one residual variant (R0, R1, or R2) on the pinned split."""
    recipe = dict(RECIPE10 if recipe is None else recipe)
    precision()
    seed_everything(recipe['seed'])
    work, output = Path(work), Path(output)
    folder = output / 'exp5_residual' / variant
    folder.mkdir(parents=True, exist_ok=True)
    input_mode = 'E0' if variant == 'R0' else 'E1'
    data = Inputs(work, input_mode, device)
    model = make_residual_model(variant, MAX_Q).to(device)
    a = data.a
    tr, val, test = [np.flatnonzero(a['split'] == i) for i in range(3)]
    truth_d = degradation_np(a['delta'])
    tpl_all = np.asarray(template_preds, dtype=np.float64)
    if tpl_all.shape != truth_d.shape:
        raise ValueError(f'Expected template_preds shape {truth_d.shape}, got {tpl_all.shape}')
    train_residual = truth_d[tr] - tpl_all[tr]

    meta = dict(
        variant=variant,
        loss='residual_mse',
        recipe=recipe,
        inputs_meta=digest(output / 'inputs_meta.json'),
        dataset=digest(work / 'manifest.json'),
        template_sha=identity(np.round(tpl_all, 8).tolist()),
        parameters=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    fingerprint = identity(meta)

    def validate(m):
        pred_r = predict_logits(m, data.batch, val)
        return evaluate_residual_variant(variant, pred_r, tpl_all[val], a, val, sweep=False)

    print(f'=== Training {variant} (params={meta["trainable"]:,}) ===', flush=True)
    done = train_residual_loop(
        folder, model=model, batch_fn=data.batch, train_rows=tr,
        train_targets=train_residual, evaluate=validate, recipe=recipe, fingerprint=fingerprint,
    )
    best_path = folder / 'checkpoints' / 'best.pt'
    state = torch.load(best_path, weights_only=True, map_location='cpu')
    model.load_state_dict(state['model'], strict=True)
    model.eval().to(device)

    meta.update(fingerprint=fingerprint, best_sha=digest(best_path), best=done['best'])
    atomic_json(folder / 'model.json', meta)
    report = dict(meta=meta, history=done['history'])
    for split_name, rows in (('val', val), ('test', test)):
        pred_r = predict_logits(model, data.batch, rows)
        report[split_name] = evaluate_residual_variant(variant, pred_r, tpl_all[rows], a, rows, sweep=True)
        recon_d = np.clip(tpl_all[rows] + pred_r, 0.0, 1.0)
        np.savez(
            folder / f'offline_{split_name}.npz',
            rows=rows,
            pred_residual=pred_r,
            true_residual=truth_d[rows] - tpl_all[rows],
            template_pred=tpl_all[rows],
            d_hat=recon_d,
        )
    atomic_json(folder / 'offline.json', report)
    return report
