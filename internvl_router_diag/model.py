"""Load a run2 checkpoint into the router and prove the recomputed logits equal the logits run2 saved."""
import numpy as np
from internvl_router import checkpoint as store
from internvl_router.model import parameter_count
from internvl_router_reg.losses import predict_numpy
from internvl_router_reg.model import CurveRouter
from .config import CHECKPOINT_EPOCH, EVAL_BATCH, GATE_ATOL, PARAMETERS


def load_router(path, loss, *, cells, max_question, device):
    """CurveRouter with the weights of `best.pt`, eval mode. The run2 fingerprint is not checked (it names the whole run code); the
    loss name, the epoch, the parameter count and a strict state-dict load are, and `logits_gate` then checks the behaviour."""
    saved = store.load(path)
    if not {'epoch', 'loss', 'model', 'metrics'} <= set(saved):
        raise ValueError(f'{path} is not a router checkpoint (keys {sorted(saved)})')
    if saved['loss'] != loss:
        raise ValueError(f'{path} was trained with loss {saved["loss"]!r}, not {loss!r}')
    if saved['epoch'] != CHECKPOINT_EPOCH:
        raise ValueError(f'{path} is epoch {saved["epoch"]}, run2 selected epoch {CHECKPOINT_EPOCH}')
    model = CurveRouter(cells=cells, max_question=max_question)
    if parameter_count(model) != PARAMETERS:
        raise ValueError(f'Router has {parameter_count(model)} parameters, run2 had {PARAMETERS}')
    model.load_state_dict(saved['model'], strict=True)
    return model.to(device).eval(), dict(epoch=saved['epoch'], metrics=saved['metrics'], fingerprint=saved.get('fingerprint'))


def predict_logits(model, data, rows, *, which='router', batch_size=EVAL_BATCH):
    """Eval-mode logits [len(rows),7] float32 in the order of `rows` (the batching of run2's offline evaluation)."""
    import torch
    rows = np.asarray(rows)
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            visual, question, mask = data.batch(rows[start:start + batch_size], which)
            out.append(model(visual, question, mask).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 7), np.float32)


def logits_gate(model, data, arrays, reference, *, atol=GATE_ATOL):
    """The run2 `offline_test.npz` (rows, logits) against logits recomputed from this data and this checkpoint. Raises when they
    differ by more than `atol`; nothing is measured on a model that does not reproduce run2."""
    with np.load(reference, allow_pickle=False) as stored:
        rows, expected = stored['rows'], stored['logits']
    test_rows = np.flatnonzero(arrays['split'] == 2)
    if rows.shape != test_rows.shape or (rows != test_rows).any():
        raise ValueError('offline_test.npz rows differ from the test rows of the prepared data')
    got = predict_logits(model, data, rows)
    worst = float(np.abs(got - expected).max())
    receipt = dict(reference=str(reference), rows=int(len(rows)), max_abs_logit_difference=worst,
                   max_abs_d_hat_difference=float(np.abs(predict_numpy(got) - predict_numpy(expected)).max()), atol=atol)
    if not np.isfinite(worst) or worst > atol:
        raise ValueError(f'Recomputed logits differ from run2 by {worst:.3g} (> {atol}); the data or the weights are not the run2 ones. {receipt}')
    return receipt
