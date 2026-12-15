"""Train worker: one loss per GPU. Train -> best checkpoint -> offline evaluation -> official-test K from lambda calibration."""
import argparse
from pathlib import Path
import numpy as np
from internvl_benchmark.store import atomic_json, identity
from internvl_router.config import K_VALUES, validate_recipe
from internvl_router.data import load_dataset
from internvl_router.labels import degradation
from internvl_router.pooled import verify_pooled_sample
from internvl_router.stage import worker_session
from internvl_router.training import DeviceData, load_best, precision, predict_logits, seed_everything
from .config import LOSSES
from .losses import loss_fn, predict_numpy
from .metrics import curve_metrics, lambda_sweep, oracle_sweep
from .model import CurveRouter, parameter_count
from .policy import calibrate_lambda, cost_matrix
from .state import read_reg_run
from .training import train


def loss_folder(root, loss):
    return Path(root) / 'train' / loss


def split_rows(arrays, split):
    return np.flatnonzero(arrays['split'] == split)


def evaluate_split(model, data, arrays, rows, loss, cells, target_mean_k):
    """Metrics of the policy at the target mean K on `rows` (aligned arrays), plus the saved logits and predictions."""
    import torch
    logits = predict_logits(model, lambda r: data.batch(r, 'router'), rows)
    d_hat = predict_numpy(logits)
    delta = arrays['delta'][rows]
    qlen = arrays['q_offsets'][rows + 1] - arrays['q_offsets'][rows]
    metrics = curve_metrics(d_hat, delta, arrays['prompt_length'][rows], qlen, cells=cells, target_mean_k=target_mean_k)
    metrics['loss'] = float(loss_fn(loss)(torch.from_numpy(logits), torch.from_numpy(degradation(delta).astype(np.float32))))
    if not np.isfinite(metrics['loss']):
        raise FloatingPointError('Non-finite evaluation loss')
    return metrics, logits, d_hat


def train_and_evaluate(root, run, loss, dataset, pooled_path, device, update, check, *, stop_after=None):
    """Whole worker body without process plumbing (also used by CPU tests with a tiny dataset)."""
    meta, arrays = dataset['meta'], dataset['arrays']
    recipe = validate_recipe(run['policy']['recipe'])
    target = run['policy']['target_mean_k']
    precision()
    seed_everything(recipe['seed'])
    data = DeviceData(dataset, pooled_path, device)
    model = CurveRouter(cells=meta['cells'], max_question=meta['max_question']).to(device)
    folder = loss_folder(root, loss)
    folder.mkdir(parents=True, exist_ok=True)
    fingerprint = run['identities']['train'][loss]
    targets = degradation(arrays['delta']).astype(np.float32)
    train_rows, val_rows, test_rows = (split_rows(arrays, s) for s in (0, 1, 2))
    steps = -(-len(train_rows) // recipe['batch_size'])
    total_steps = steps * recipe['epochs']
    update(stage='train', processed=0, parameters=parameter_count(model))

    def progress(**kw):
        if kw.get('stage') == 'train':
            update(stage='train', processed=(kw['epoch'] - 1) * steps + kw['step'], detail=f"epoch {kw['epoch']}/{kw['epochs']} loss {kw['loss']:.4f}")
        elif kw.get('stage') == 'epoch':
            update(detail=f"epoch {kw['epoch']}/{kw['epochs']} val_mse {kw['val_mse']:.5f} gain {kw['val_gain_pct']:.1f}%")

    def evaluate(m):
        metrics = evaluate_split(m, data, arrays, val_rows, loss, meta['cells'], target)[0]
        return dict(loss=metrics['loss'], mse=metrics['mse'], deg_pct=metrics['router']['deg_pct'], gain_pct=metrics['gain_vs_fixed_pct'],
                    mean_k=metrics['router']['mean_k'])

    result = train(folder, loss_name=loss, model=model, batch_fn=lambda r: data.batch(r, 'router'), train_rows=train_rows,
                   train_targets=targets[train_rows], evaluate=evaluate, recipe=recipe, fingerprint=fingerprint,
                   stop_after=stop_after, progress=progress, check=check)
    if not result['complete']:
        return result
    update(stage='offline_eval', processed=total_steps)
    load_best(folder, model, fingerprint=fingerprint, loss_name=loss)
    model.eval()
    offline = dict(loss=loss, best=result['best'], history=result['history'], parameters=parameter_count(model), target_mean_k=target,
                   sweep={}, oracle_sweep={})
    for name, rows in (('val', val_rows), ('test', test_rows)):
        metrics, logits, d_hat = evaluate_split(model, data, arrays, rows, loss, meta['cells'], target)
        qlen = arrays['q_offsets'][rows + 1] - arrays['q_offsets'][rows]
        offline[name] = metrics
        offline['sweep'][name] = lambda_sweep(d_hat, arrays['delta'][rows], arrays['prompt_length'][rows], qlen, cells=meta['cells'])
        offline['oracle_sweep'][name] = oracle_sweep(arrays['delta'][rows], arrays['prompt_length'][rows], qlen, cells=meta['cells'])
        np.savez(folder / f'offline_{name}.npz', rows=rows, logits=logits, d_hat=d_hat)
    # Official test rows: no labels. lambda is calibrated on their own predictions so the mean K reaches the target.
    official = np.arange(len(arrays['test_frame_row']))
    logits = predict_logits(model, lambda r: data.batch(r, 'test'), official)
    d_hat = predict_numpy(logits)
    calibrated = calibrate_lambda(d_hat, cost_matrix(arrays['test_prompt_length']), target)
    classes = calibrated['classes']
    np.save(folder / 'official_logits.npy', logits)
    np.save(folder / 'official_classes.npy', classes.astype(np.int8))
    summary = dict(lam=calibrated['lam'], target_mean_k=target, mean_k=calibrated['mean_k'], reached=calibrated['reached'],
                   bracketed=calibrated['bracketed'], rows=int(len(classes)),
                   histogram=np.bincount(classes, minlength=len(K_VALUES)).tolist())
    atomic_json(folder / 'lambda.json', summary)
    offline['official'] = summary
    atomic_json(folder / 'offline.json', offline)
    return dict(result, offline=True)


def run_worker(path, rank, attempt):
    def body(run, schedule, update, check):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required')
        torch.cuda.set_device(0)
        root = Path(path)
        loss = LOSSES[rank]
        dataset = load_dataset(root / 'prepared', verify=True)
        if identity(dataset['manifest']) != run['identities']['dataset']:
            raise ValueError('Prepared dataset identity differs from the run')
        verify_pooled_sample(root / 'prepared')
        train_and_evaluate(root, run, loss, dataset, root / 'prepared' / 'pooled.npy', 'cuda:0', update, check)
        update(state='done', stage='done')

    worker_session(path, 'train', rank, attempt, body, run_reader=lambda root: read_reg_run(root, check_execution=True, stage='train'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--rank', type=int, choices=(0, 1), required=True)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    run_worker(args.output, args.rank, args.attempt)
