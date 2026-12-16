"""Train worker: one loss per GPU, one variant per router pool in turn (train/<loss>_pool<P>/).

Per variant: train -> best checkpoint -> offline evaluation -> official-test K from lambda calibration. The prepared pool reads
pooled.npy on the device (DeviceData); POOL=1 reads the mounted projected cache through frames.CacheBatches."""
import argparse
from pathlib import Path
import numpy as np
from internvl_benchmark.store import atomic_json, identity, read_json
from internvl_router.config import K_VALUES, validate_recipe
from internvl_router.data import load_dataset
from internvl_router.labels import degradation
from internvl_router.pooled import verify_pooled_sample
from internvl_router.stage import worker_session
from internvl_router.training import DeviceData, load_best, precision, seed_everything
from .config import LOSSES, OUTPUTS, eval_batch, micro_batch, variant
from .losses import loss_fn, predict_numpy, weights
from .metrics import curve_metrics, lambda_sweep, oracle_sweep
from .model import CurveRouter, parameter_count
from .policy import calibrate_lambda, cost_matrix
from .state import read_reg_run
from .training import train


def loss_folder(root, loss, pool):
    return Path(root) / 'train' / variant(loss, pool)


def split_rows(arrays, split):
    return np.flatnonzero(arrays['split'] == split)


def predict(model, data, rows, which, batch_size):
    """Eval-mode logits [len(rows),7] float32; uses the prefetching data.stream when the source has one."""
    import torch
    rows = np.asarray(rows)
    chunks = [rows[start:start + batch_size] for start in range(0, len(rows), batch_size)]
    inputs = data.stream(chunks, which) if hasattr(data, 'stream') else (data.batch(c, which) for c in chunks)
    was_training = model.training
    model.eval()
    out = []
    try:
        with torch.no_grad():
            for visual, question, mask in inputs:
                out.append(model(visual, question, mask).float().cpu())
    finally:
        model.train(was_training)
    return torch.cat(out).numpy() if out else np.zeros((0, OUTPUTS), np.float32)


def evaluate_split(model, data, arrays, rows, loss, cells, target_mean_k, *, alpha=0.0, batch_size=128):
    """Metrics of the policy at the target mean K on `rows` (aligned arrays), plus the saved logits and predictions.
    `wmse`/`wloss` are weighted by w = 1 + alpha*d; with alpha 0 they are the plain mse/loss."""
    import torch
    logits = predict(model, data, rows, 'router', batch_size)
    d_hat = predict_numpy(logits)
    delta = arrays['delta'][rows]
    qlen = arrays['q_offsets'][rows + 1] - arrays['q_offsets'][rows]
    metrics = curve_metrics(d_hat, delta, arrays['prompt_length'][rows], qlen, cells=cells, target_mean_k=target_mean_k)
    d = degradation(delta)
    tensor, target = torch.from_numpy(logits), torch.from_numpy(d.astype(np.float32))
    metrics['loss'] = float(loss_fn(loss)(tensor, target))
    if alpha:
        metrics['wloss'] = float(loss_fn(loss)(tensor, target, weight=weights(target, alpha)))
        metrics['wmse'] = float((weights(d, alpha) * (d_hat - d) ** 2).mean())
    else:
        metrics['wloss'], metrics['wmse'] = metrics['loss'], metrics['mse']
    metrics['alpha'] = float(alpha)
    if not np.isfinite(metrics['loss']) or not np.isfinite(metrics['wloss']):
        raise FloatingPointError('Non-finite evaluation loss')
    return metrics, logits, d_hat


def gpu_memory(device):
    """Peak allocated / reserved MiB since the last reset (CUDA only; None elsewhere)."""
    import torch
    if torch.device(device).type != 'cuda':
        return None
    return dict(peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1),
                peak_reserved_mib=round(torch.cuda.max_memory_reserved(device) / 2 ** 20, 1))


def train_and_evaluate(root, run, loss, pool, dataset, data, device, update, check, *, stop_after=None, offset=0):
    """Whole body of one variant without process plumbing (also used by CPU tests with a tiny dataset). `data` is a
    DeviceData (prepared pool) or a frames.CacheBatches (POOL=1); `offset` is the progress already counted for this rank."""
    import torch
    meta, arrays = dataset['meta'], dataset['arrays']
    recipe = validate_recipe(run['policy']['recipe'])
    target = run['policy']['target_mean_k']
    alpha = run['policy']['weight_alpha']
    name = variant(loss, pool)
    cells = data.cells
    micro, evaluation = micro_batch(pool, recipe['batch_size']), eval_batch(pool)
    precision()
    seed_everything(recipe['seed'])
    model = CurveRouter(cells=cells, max_question=meta['max_question']).to(device)
    folder = loss_folder(root, loss, pool)
    folder.mkdir(parents=True, exist_ok=True)
    fingerprint = run['identities']['train'][name]
    targets = degradation(arrays['delta']).astype(np.float32)
    train_rows, val_rows, test_rows = (split_rows(arrays, s) for s in (0, 1, 2))
    steps = -(-len(train_rows) // recipe['batch_size'])
    total_steps = steps * recipe['epochs']
    update(stage='train', processed=offset, parameters=parameter_count(model), detail=name)
    if torch.device(device).type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    memory = []

    def progress(**kw):
        if kw.get('stage') == 'train':
            if kw['epoch'] == 1 and kw['step'] == 1 and gpu_memory(device):
                print(f'{name}: GPU memory after the first step {gpu_memory(device)}', flush=True)
            update(stage='train', processed=offset + (kw['epoch'] - 1) * steps + kw['step'],
                   detail=f"{name} epoch {kw['epoch']}/{kw['epochs']} loss {kw['loss']:.4f}")
        elif kw.get('stage') == 'epoch':
            memory.append(gpu_memory(device))
            update(detail=f"{name} epoch {kw['epoch']}/{kw['epochs']} val_wmse {kw['val_wmse']:.5f} gain {kw['val_gain_pct']:.1f}%")
            print(f"{name}: epoch {kw['epoch']}/{kw['epochs']} val_mse {kw['val_mse']:.5f} val_wmse {kw['val_wmse']:.5f} "
                  f"gain {kw['val_gain_pct']:.1f}% memory {memory[-1]}", flush=True)

    def evaluate(m):
        metrics = evaluate_split(m, data, arrays, val_rows, loss, cells, target, alpha=alpha, batch_size=evaluation)[0]
        return dict(loss=metrics['loss'], mse=metrics['mse'], wloss=metrics['wloss'], wmse=metrics['wmse'], deg_pct=metrics['router']['deg_pct'],
                    gain_pct=metrics['gain_vs_fixed_pct'], mean_k=metrics['router']['mean_k'])

    try:
        result = train(folder, loss_name=loss, model=model, batch_fn=lambda r: data.batch(r, 'router'), train_rows=train_rows,
                       train_targets=targets[train_rows], evaluate=evaluate, recipe=recipe, fingerprint=fingerprint, alpha=alpha,
                       micro_batch=micro, batch_stream=(lambda chunks: data.stream(chunks, 'router')) if hasattr(data, 'stream') else None,
                       stop_after=stop_after, progress=progress, check=check)
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError(f'{name}: CUDA out of memory at micro-batch {micro} (recipe unchanged; nothing was adapted): {error}') from error
    if not result['complete']:
        return result
    update(stage='offline_eval', processed=offset + total_steps, detail=name)
    load_best(folder, model, fingerprint=fingerprint, loss_name=loss)
    model.eval()
    offline = dict(loss=loss, pool=pool, variant=name, cells=cells, weight_alpha=alpha, micro_batch=micro, best=result['best'],
                   history=result['history'], parameters=parameter_count(model), target_mean_k=target, gpu_memory=memory,
                   sweep={}, oracle_sweep={})
    for split, rows in (('val', val_rows), ('test', test_rows)):
        metrics, logits, d_hat = evaluate_split(model, data, arrays, rows, loss, cells, target, alpha=alpha, batch_size=evaluation)
        qlen = arrays['q_offsets'][rows + 1] - arrays['q_offsets'][rows]
        offline[split] = metrics
        offline['sweep'][split] = lambda_sweep(d_hat, arrays['delta'][rows], arrays['prompt_length'][rows], qlen, cells=cells)
        offline['oracle_sweep'][split] = oracle_sweep(arrays['delta'][rows], arrays['prompt_length'][rows], qlen, cells=cells)
        np.savez(folder / f'offline_{split}.npz', rows=rows, logits=logits, d_hat=d_hat)
    # Official test rows: no labels. lambda is calibrated on their own predictions so the mean K reaches the target.
    official = np.arange(len(arrays['test_frame_row']))
    logits = predict(model, data, official, 'test', evaluation)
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


def train_loss(root, run, loss, dataset, device, update, check, *, cache_receipt=None, workers=2, stop_after=None):
    """Every pool of `run['policy']['pools']` for one loss, in order; finished variants are skipped (resume)."""
    from .frames import CacheBatches
    from .reporting import variant_complete
    recipe = validate_recipe(run['policy']['recipe'])
    per_variant = -(-int((dataset['arrays']['split'] == 0).sum()) // recipe['batch_size']) * recipe['epochs']
    prepared = Path(root) / 'prepared'
    results = {}
    for index, pool in enumerate(run['policy']['pools']):
        if variant_complete(root, run, loss, pool):
            continue
        check()
        if pool == run['policy']['pool']:
            data = DeviceData(dataset, prepared / 'pooled.npy', device)
        else:
            data = CacheBatches(dataset, cache_receipt, prepared, device, workers=workers)
        try:
            results[pool] = train_and_evaluate(root, run, loss, pool, dataset, data, device, update, check, stop_after=stop_after,
                                               offset=index * per_variant)
        finally:
            del data
            import gc
            gc.collect()
            import torch
            if torch.device(device).type == 'cuda':
                torch.cuda.empty_cache()
        if not results[pool].get('complete'):
            return results
    return results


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
        execution = read_json(root / 'execution.json')
        train_loss(root, run, loss, dataset, 'cuda:0', update, check, cache_receipt=execution['cache_receipt'])
        update(state='done', stage='done')

    worker_session(path, 'train', rank, attempt, body, run_reader=lambda root: read_reg_run(root, check_execution=True, stage='train'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--rank', type=int, choices=(0, 1), required=True)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    run_worker(args.output, args.rank, args.attempt)
