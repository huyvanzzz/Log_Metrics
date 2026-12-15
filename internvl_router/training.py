"""Router training loop: strict FP32, resumable at epoch boundaries, best checkpoint by validation MAE."""
import json
import math
import time
from pathlib import Path
import numpy as np
from internvl_benchmark.store import atomic_json, read_json
from . import checkpoint as store
from .config import K_VALUES, validate_recipe
from .data import padded_batch
from .losses import decode, loss_fn
from .metrics import evaluate_predictions


def precision():
    import torch
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def seed_everything(seed):
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DeviceData:
    """Pooled frames and the frozen question-embedding subset, resident on one device."""

    def __init__(self, dataset, pooled_path, device, *, chunk=64):
        import torch
        self.device = torch.device(device)
        self.arrays = dataset['arrays']
        mapped = np.load(pooled_path, mmap_mode='r', allow_pickle=False)
        self.pooled = torch.empty(mapped.shape, dtype=torch.float16, device=self.device)
        for start in range(0, len(mapped), chunk):
            self.pooled[start:start + chunk] = torch.from_numpy(np.array(mapped[start:start + chunk])).to(self.device)
        self.embedding = torch.from_numpy(dataset['embedding']).to(self.device)
        self.cells = mapped.shape[2]
        self.names = dict(router=('frame_row', 'q_offsets', 'q_tokens'), test=('test_frame_row', 'test_q_offsets', 'test_q_tokens'))

    def batch(self, rows, which='router'):
        import torch
        frame_key, offsets, tokens = self.names[which]
        rows = np.asarray(rows)
        ids, mask = padded_batch(self.arrays[offsets], self.arrays[tokens], rows)
        frames = torch.from_numpy(self.arrays[frame_key][rows].astype(np.int64)).to(self.device)
        ids, mask = torch.from_numpy(ids).to(self.device), torch.from_numpy(mask).to(self.device)
        return self.pooled[frames], self.embedding[ids], mask


def predict_logits(model, batch_fn, rows, batch_size=128):
    """Eval-mode logits for `rows`, float32 numpy."""
    import torch
    was_training = model.training
    model.eval()
    out = []
    try:
        with torch.no_grad():
            for start in range(0, len(rows), batch_size):
                visual, question, mask = batch_fn(rows[start:start + batch_size])
                out.append(model(visual, question, mask).float().cpu())
    finally:
        model.train(was_training)
    return torch.cat(out).numpy() if out else np.zeros((0, 6), np.float32)


def evaluate_rows(model, batch_fn, rows, *, loss_name, classes, delta, prompt_length, question_tokens, cells, threshold):
    """Loss over the full row set plus decoded-policy metrics (classes/delta/... are aligned with `rows`)."""
    import torch
    logits = predict_logits(model, batch_fn, rows)
    tensor = torch.from_numpy(logits)
    pred = decode(loss_name, tensor, threshold).numpy()
    loss = float(loss_fn(loss_name)(tensor, torch.from_numpy(np.asarray(classes))))
    if not math.isfinite(loss):
        raise FloatingPointError('Non-finite evaluation loss')
    metrics = evaluate_predictions(classes, pred, delta, prompt_length, question_tokens, cells=cells)
    metrics['loss'] = loss
    return metrics, logits, pred


def train(folder, *, loss_name, model, batch_fn, train_rows, train_classes, evaluate, recipe, fingerprint,
          stop_after=None, progress=lambda **kw: None, check=lambda: None, device='cpu'):
    """Train `recipe['epochs']` epochs; latest/best checkpoints and training.jsonl live in `folder`.

    `evaluate(model) -> dict(loss, mae, ...)` runs after every epoch. `stop_after` stops early (tests, cooperative stop)."""
    import torch
    recipe = validate_recipe(recipe)
    folder = Path(folder)
    (folder / 'checkpoints').mkdir(parents=True, exist_ok=True)
    complete = folder / 'training_complete.json'
    if complete.exists():
        done = read_json(complete)
        if done['fingerprint'] != fingerprint:
            raise ValueError('Completed training belongs to another identity')
        return done
    precision()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=recipe['lr'], weight_decay=recipe['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=recipe['gamma'])
    criterion = loss_fn(loss_name)
    train_rows = np.asarray(train_rows)
    train_classes = torch.from_numpy(np.asarray(train_classes))
    epochs_done, best, history = 0, None, []
    latest = folder / 'checkpoints' / 'latest.pt'
    if latest.exists():
        saved = store.load(latest)
        if saved['fingerprint'] != fingerprint or saved['loss'] != loss_name:
            raise ValueError('Checkpoint identity differs; choose a new OUTPUT')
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
        check()
        generator = torch.Generator().manual_seed(recipe['seed'] + epoch)
        order = torch.randperm(len(train_rows), generator=generator).numpy()
        model.train()
        started, total, seen = time.monotonic(), 0.0, 0
        for step in range(steps):
            check()
            index = order[step * batch:(step + 1) * batch]
            visual, question, mask = batch_fn(train_rows[index])
            logits = model(visual, question, mask)
            loss = criterion(logits, train_classes[index].to(logits.device))
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss; no update was applied')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, recipe['clip'], error_if_nonfinite=True)
            optimizer.step()
            value = float(loss.detach())
            total, seen = total + value * len(index), seen + len(index)
            if step % 25 == 0 or step == steps - 1:
                progress(stage='train', epoch=epoch + 1, epochs=recipe['epochs'], step=step + 1, steps=steps,
                         loss=value, grad_norm=float(norm))
        scheduler.step()
        model.eval()
        metrics = evaluate(model)
        row = dict(epoch=epoch + 1, train_loss=total / max(seen, 1), val_loss=metrics['loss'], val_mae=metrics['mae'],
                   val_accuracy=metrics['accuracy'], val_mean_k=metrics['router']['mean_k'], val_deg_pct=metrics['router']['deg_pct'],
                   val_cvar95_pct=metrics['router']['cvar95_pct'], lr=optimizer.param_groups[0]['lr'],
                   seconds=time.monotonic() - started)
        improved = best is None or (metrics['mae'], metrics['loss']) < (best['mae'], best['loss'])
        if improved:
            best = dict(epoch=epoch + 1, mae=metrics['mae'], loss=metrics['loss'])
        history.append(row)
        state = store.checkpoint_state(model, optimizer, scheduler, epochs_done=epoch + 1, best=best, history=history,
                                       fingerprint=fingerprint, loss=loss_name)
        # Best first, latest last: a crash between the two leaves the previous latest resumable.
        if improved:
            store.atomic_save(dict(model=model.state_dict(), epoch=epoch + 1, metrics=dict(mae=metrics['mae'], loss=metrics['loss']),
                                   fingerprint=fingerprint, loss=loss_name), folder / 'checkpoints' / 'best.pt')
        store.atomic_save(state, latest)
        with log.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, sort_keys=True) + '\n')
        progress(stage='epoch', epoch=epoch + 1, epochs=recipe['epochs'], **{k: row[k] for k in ('val_loss', 'val_mae', 'val_mean_k', 'val_deg_pct')})
        if stop_after is not None and epoch + 1 >= stop_after and epoch + 1 < recipe['epochs']:
            return dict(complete=False, epochs_done=epoch + 1)
    result = dict(complete=True, fingerprint=fingerprint, loss=loss_name, epochs=recipe['epochs'], best=best, history=history)
    atomic_json(complete, result)
    return result


def load_best(folder, model, *, fingerprint, loss_name):
    saved = store.load(Path(folder) / 'checkpoints' / 'best.pt')
    if saved['fingerprint'] != fingerprint or saved['loss'] != loss_name:
        raise ValueError('Best checkpoint identity differs')
    model.load_state_dict(saved['model'])
    return saved
