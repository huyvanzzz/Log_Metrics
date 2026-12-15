"""Train worker: one loss per GPU. Train -> best checkpoint -> offline evaluation -> official-test K prediction."""
import argparse
from pathlib import Path
import numpy as np
from internvl_benchmark.store import atomic_json, identity, read_json
from .config import K_VALUES, LOSSES, validate_recipe
from .data import load_dataset
from .losses import decode
from .metrics import threshold_sweep
from .pooled import verify_pooled_sample
from .stage import worker_session
from .state import read_run
from .training import DeviceData, evaluate_rows, load_best, precision, predict_logits, seed_everything, train


def loss_folder(root, loss):
    return Path(root) / 'train' / loss


def split_rows(arrays, split):
    return np.flatnonzero(arrays['split'] == split)


def evaluate_split(model, data, arrays, rows, loss, threshold, cells):
    batch = lambda r: data.batch(r, 'router')
    qlen = arrays['q_offsets'][rows + 1] - arrays['q_offsets'][rows]
    return evaluate_rows(model, batch, rows, loss_name=loss, classes=arrays['cls'][rows], delta=arrays['delta'][rows],
                         prompt_length=arrays['prompt_length'][rows], question_tokens=qlen, cells=cells, threshold=threshold)


def train_and_evaluate(root, run, loss, dataset, pooled_path, device, update, check, *, stop_after=None):
    """Whole worker body without process plumbing (also used by CPU tests with a tiny dataset)."""
    from .model import Router, parameter_count
    meta, arrays = dataset['meta'], dataset['arrays']
    recipe = validate_recipe(run['policy']['recipe'])
    threshold = run['policy']['decode_threshold']
    precision()
    seed_everything(recipe['seed'])
    data = DeviceData(dataset, pooled_path, device)
    model = Router(cells=meta['cells'], max_question=meta['max_question']).to(device)
    folder = loss_folder(root, loss)
    folder.mkdir(parents=True, exist_ok=True)
    fingerprint = run['identities']['train'][loss]
    train_rows = split_rows(arrays, 0)
    val_rows = split_rows(arrays, 1)
    test_rows = split_rows(arrays, 2)
    steps = -(-len(train_rows) // recipe['batch_size'])
    total_steps = steps * recipe['epochs']
    update(stage='train', processed=0, parameters=parameter_count(model))

    def progress(**kw):
        if kw.get('stage') == 'train':
            update(stage='train', processed=(kw['epoch'] - 1) * steps + kw['step'], detail=f"epoch {kw['epoch']}/{kw['epochs']} loss {kw['loss']:.4f}")
        elif kw.get('stage') == 'epoch':
            update(detail=f"epoch {kw['epoch']}/{kw['epochs']} val_mae {kw['val_mae']:.3f} meanK {kw['val_mean_k']:.1f}")

    def evaluate(m):
        return evaluate_split(m, data, arrays, val_rows, loss, threshold, meta['cells'])[0]

    result = train(folder, loss_name=loss, model=model, batch_fn=lambda r: data.batch(r, 'router'), train_rows=train_rows,
                   train_classes=arrays['cls'][train_rows], evaluate=evaluate, recipe=recipe, fingerprint=fingerprint,
                   stop_after=stop_after, progress=progress, check=check)
    if not result['complete']:
        return result
    update(stage='offline_eval', processed=total_steps)
    load_best(folder, model, fingerprint=fingerprint, loss_name=loss)
    model.eval()
    offline = dict(loss=loss, best=result['best'], history=result['history'], parameters=parameter_count(model),
                   threshold=threshold, sweep={})
    for name, rows in (('val', val_rows), ('test', test_rows)):
        metrics, logits, pred = evaluate_split(model, data, arrays, rows, loss, threshold, meta['cells'])
        qlen = arrays['q_offsets'][rows + 1] - arrays['q_offsets'][rows]
        offline[name] = metrics
        offline['sweep'][name] = threshold_sweep(loss, logits, arrays['delta'][rows], arrays['prompt_length'][rows], qlen, cells=meta['cells'])
        np.savez(folder / f'offline_{name}.npz', rows=rows, logits=logits, pred=pred, classes=arrays['cls'][rows])
    # Official test rows: no NLL labels, only the router's decision.
    official = np.arange(len(arrays['test_frame_row']))
    logits = predict_logits(model, lambda r: data.batch(r, 'test'), official)
    import torch
    classes = decode(loss, torch.from_numpy(logits), threshold).numpy().astype(np.int8)
    np.save(folder / 'official_logits.npy', logits)
    np.save(folder / 'official_classes.npy', classes)
    offline['official'] = dict(rows=int(len(classes)), histogram=np.bincount(classes, minlength=len(K_VALUES)).tolist(),
                               mean_k=float(np.asarray(K_VALUES)[classes].mean()))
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

    worker_session(path, 'train', rank, attempt, body, run_reader=lambda root: read_run(root, check_execution=True, stage='train'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--rank', type=int, choices=(0, 1), required=True)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    run_worker(args.output, args.rank, args.attempt)
