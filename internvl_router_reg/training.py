"""Regression training loop: strict FP32, resumable at epoch boundaries, best checkpoint by weighted validation MSE of d_hat.

Same structure as internvl_router.training.train (checkpoint files, RNG handling, cooperative stop); the targets are float
degradation vectors [N,7] and the best epoch is the lowest (val_wmse, val_wloss), the weighted MSE/loss with w = 1 + alpha*d
(alpha 0: exactly the plain (val_mse, val_loss)).

Each optimizer batch (the recipe batch size, same per-epoch permutation) may be split into micro-batches whose losses are
weighted sums divided by the element count of the whole batch, so the accumulated gradient equals the full-batch gradient;
clipping and the step follow the last micro-batch. alpha 0 without a split is the original update, bit for bit.

With `sync` (distributed.Sync, one process per GPU) every rank builds the same batches, computes only the rows whose frames it
holds (`owns`), and the gradients are summed over the ranks in a fixed order before the identical clip and step; the result is
the same batch-size update as one process. Rank 0 alone evaluates and writes files; every rank keeps its own RNG stream."""
import json
import math
import time
from pathlib import Path
import numpy as np
from internvl_benchmark.store import atomic_json, read_json
from internvl_router import checkpoint as store
from internvl_router.config import validate_recipe
from internvl_router.training import precision, seed_everything
from .config import OUTPUTS
from .losses import loss_fn, weights


def train(folder, *, loss_name, model, batch_fn, train_rows, train_targets, evaluate, recipe, fingerprint, alpha=0.0,
          micro_batch=None, batch_stream=None, stop_after=None, progress=lambda **kw: None, check=lambda: None, sync=None, owns=None):
    """`evaluate(model) -> dict(loss, mse, wloss, wmse, deg_pct, gain_pct, mean_k)` runs after every epoch.

    `batch_stream(list of row arrays)`, when given, yields the (visual, question, mask) of each micro-batch in order (a
    prefetching loader); otherwise `batch_fn(rows)` is called per micro-batch. With `sync`, `owns[i]` says whether train row i
    is computed by this rank, and `evaluate` is only called on rank 0."""
    import torch
    from .distributed import assign_gradients, gradient_vector, parameter_digest
    rank = sync.rank if sync else 0
    if sync is not None:
        owns = np.asarray(owns, dtype=bool)
        if owns.shape != (len(train_rows),):
            raise ValueError('owns must flag every train row')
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
    train_targets = torch.from_numpy(np.asarray(train_targets, dtype=np.float32))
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
        rng = saved['rng']
        if (sync is None) != isinstance(rng, dict) or (sync is not None and len(rng) != sync.world):
            raise ValueError('Checkpoint RNG layout differs from the process layout; choose a new OUTPUT')
        store.restore_rng(rng if sync is None else rng[rank])
        del saved
    else:
        seed_everything(recipe['seed'])
        if sync is not None:
            torch.manual_seed(recipe['seed'] + 1000 * rank)      # own dropout stream per rank (rank 0: the plain seed)
    log = folder / 'training.jsonl'
    batch = recipe['batch_size']
    micro = batch if micro_batch is None else int(micro_batch)
    if not 0 < micro <= batch:
        raise ValueError('micro_batch must be in 1..batch_size')
    alpha = float(alpha)
    plain = alpha == 0.0 and micro == batch and sync is None
    steps = math.ceil(len(train_rows) / batch)
    feed = batch_stream or (lambda chunks: (batch_fn(rows) for rows in chunks))
    for epoch in range(epochs_done, recipe['epochs']):
        check()
        generator = torch.Generator().manual_seed(recipe['seed'] + epoch)
        order = torch.randperm(len(train_rows), generator=generator).numpy()
        model.train()
        started, total, seen = time.monotonic(), 0.0, 0
        batches = [order[step * batch:(step + 1) * batch] for step in range(steps)]
        local = batches if sync is None else [index[owns[index]] for index in batches]
        parts = [[index[start:start + micro] for start in range(0, len(index), micro)] for index in local]
        inputs = iter(feed([train_rows[part] for split in parts for part in split]))
        for step, index in enumerate(batches):
            check()
            optimizer.zero_grad(set_to_none=True)
            value, finite = 0.0, True
            for part in parts[step]:
                visual, question, mask = next(inputs)
                logits = model(visual, question, mask)
                target = train_targets[part].to(logits.device)
                if plain:
                    loss = criterion(logits, target)
                else:
                    loss = criterion(logits, target, weight=weights(target, alpha) if alpha else None,
                                     normalizer=len(index) * OUTPUTS)
                if not torch.isfinite(loss):
                    if sync is None:
                        raise FloatingPointError('Non-finite training loss; no update was applied')
                    finite = False                  # tell the peer first, then both stop before any update
                    break
                loss.backward()
                value += float(loss.detach())
                del visual, question, mask, logits, loss
            if sync is not None:
                total_vector = sync.combine(torch.cat([gradient_vector(params), torch.tensor([value, 0.0 if finite else 1.0])]))
                if float(total_vector[-1]) > 0:
                    raise FloatingPointError('Non-finite training loss on a rank; no update was applied')
                assign_gradients(params, total_vector[:-2])
                value = float(total_vector[-2])
            norm = torch.nn.utils.clip_grad_norm_(params, recipe['clip'], error_if_nonfinite=True)
            optimizer.step()
            total, seen = total + value * len(index), seen + len(index)
            if step % 25 == 0 or step == steps - 1:
                progress(stage='train', epoch=epoch + 1, epochs=recipe['epochs'], step=step + 1, steps=steps,
                         loss=value, grad_norm=float(norm))
        scheduler.step()
        model.eval()
        if sync is None:
            metrics = evaluate(model)
        else:
            digests = sync.gather_object(parameter_digest(params))
            if len(set(digests)) != 1:
                raise RuntimeError('Parameters diverged between the GPUs')
            metrics = sync.from_rank0(evaluate(model) if rank == 0 else None)
        row = dict(epoch=epoch + 1, train_loss=total / max(seen, 1), val_loss=metrics['loss'], val_mse=metrics['mse'],
                   val_wloss=metrics['wloss'], val_wmse=metrics['wmse'], val_deg_pct=metrics['deg_pct'], val_gain_pct=metrics['gain_pct'], val_mean_k=metrics['mean_k'],
                   lr=optimizer.param_groups[0]['lr'], seconds=time.monotonic() - started)
        improved = best is None or (metrics['wmse'], metrics['wloss']) < (best['wmse'], best['wloss'])
        if improved:
            best = dict(epoch=epoch + 1, wmse=metrics['wmse'], wloss=metrics['wloss'], mse=metrics['mse'], loss=metrics['loss'])
        history.append(row)
        state = store.checkpoint_state(model, optimizer, scheduler, epochs_done=epoch + 1, best=best, history=history,
                                       fingerprint=fingerprint, loss=loss_name)
        if sync is not None:
            state['rng'] = sync.gather_object(state['rng'])          # one RNG state per rank, in rank order
        # Best first, latest last: a crash between the two leaves the previous latest resumable.
        if rank == 0:
            if improved:
                store.atomic_save(dict(model=model.state_dict(), epoch=epoch + 1, metrics={k: best[k] for k in ('wmse', 'wloss', 'mse', 'loss')},
                                       fingerprint=fingerprint, loss=loss_name), folder / 'checkpoints' / 'best.pt')
            store.atomic_save(state, latest)
            with log.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, sort_keys=True) + '\n')
        if sync is not None:
            sync.barrier()                                            # the checkpoint is durable before anyone goes on
        progress(stage='epoch', epoch=epoch + 1, epochs=recipe['epochs'], **{k: row[k] for k in ('val_loss', 'val_mse', 'val_wmse', 'val_deg_pct', 'val_gain_pct')})
        if stop_after is not None and epoch + 1 >= stop_after and epoch + 1 < recipe['epochs']:
            return dict(complete=False, epochs_done=epoch + 1)
    result = dict(complete=True, fingerprint=fingerprint, loss=loss_name, epochs=recipe['epochs'], best=best, history=history)
    if rank == 0:
        atomic_json(complete, result)
    if sync is not None:
        sync.barrier()
    return result
