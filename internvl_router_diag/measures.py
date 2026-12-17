"""The measurements: how much does a trained router use the image, the question and their interaction.

Every function takes the router (eval mode) and a `DeviceData`-like source (`.batch(rows, which)` -> visual, question, mask;
`.pooled`, `.embedding`, `.arrays`) and returns plain numbers/arrays. Nothing here trains or changes the router."""
import math
import numpy as np
from internvl_router.labels import degradation
from internvl_router_reg.losses import predict_numpy
from internvl_router_reg.metrics import curve_metrics
from .config import (ATTENTION_BATCH, EMAP_FRAME_CHUNK, EVAL_BATCH, IG_ROW_BATCH, IG_STEPS, PAIR_MIN_GROUP, TARGET_MEAN_K)
from .data import question_keys


# ---- shared helpers -------------------------------------------------------------------------------------------------------------

def evaluate(d_hat, arrays, rows, cells, *, target=TARGET_MEAN_K):
    """`curve_metrics` of predicted degradation curves on `rows` (lambda calibrated on these predictions to the target mean K)."""
    rows = np.asarray(rows)
    qlen = arrays['q_offsets'][rows + 1] - arrays['q_offsets'][rows]
    return curve_metrics(np.asarray(d_hat, dtype=np.float64), arrays['delta'][rows], arrays['prompt_length'][rows], qlen, cells=cells,
                         target_mean_k=target)


def brief(metrics):
    """The numbers every table needs from a `curve_metrics` result."""
    return dict(mse=metrics['mse'], deg_pct=metrics['router']['deg_pct'], cvar95_pct=metrics['router']['cvar95_pct'],
                mean_k=metrics['router']['mean_k'], reached=metrics['reached'], gain_vs_fixed_pct=metrics['gain_vs_fixed_pct'],
                r2_per_k=metrics['r2_per_k'], fixed_k64_deg_pct=metrics['fixed_k']['64']['deg_pct'],
                oracle_deg_pct=metrics['oracle']['deg_pct'])


def predict_mixed(model, data, question_rows, frame_rows, *, batch_size=EVAL_BATCH, visual=None):
    """Logits [N,7] of (question of `question_rows[i]`, image of the frame of `frame_rows[i]`). `visual` ([6,cells,2048]) replaces the
    image of every row (the image-mean control)."""
    import torch
    question_rows, frame_rows = np.asarray(question_rows), np.asarray(frame_rows)
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(question_rows), batch_size):
            q_rows, f_rows = question_rows[start:start + batch_size], frame_rows[start:start + batch_size]
            image, question, mask = data.batch(q_rows)
            if visual is not None:
                image = visual[None].expand(len(q_rows), -1, -1, -1)
            elif (f_rows != q_rows).any():
                image = data.batch(f_rows)[0]
            out.append(model(image, question, mask).float().cpu())
    return torch.cat(out).numpy()


def train_mean(arrays):
    """Mean train degradation per K, [7]."""
    d = degradation(arrays['delta'])
    return d[arrays['split'] == 0].mean(0)


def train_mean_visual(data, arrays, *, chunk=64):
    """Per (camera, cell) mean pooled feature over the train frames, float32 on the data's device."""
    import torch
    frames = np.unique(arrays['frame_row'][arrays['split'] == 0])
    total = torch.zeros(data.pooled.shape[1:], dtype=torch.float32, device=data.pooled.device)
    for start in range(0, len(frames), chunk):
        index = torch.from_numpy(frames[start:start + chunk].astype(np.int64)).to(data.pooled.device)
        total += data.pooled[index].float().sum(0)
    return total / len(frames)


def train_mean_question(data, arrays):
    """Mean embedding vector over every train question token, float32 [2048]."""
    import torch
    train = np.flatnonzero(arrays['split'] == 0)
    offsets, tokens = arrays['q_offsets'], arrays['q_tokens']
    ids = np.concatenate([tokens[offsets[r]:offsets[r + 1]] for r in train]).astype(np.int64)
    total = torch.zeros(data.embedding.shape[1], dtype=torch.float64, device=data.embedding.device)
    for start in range(0, len(ids), 65536):
        total += data.embedding[torch.from_numpy(ids[start:start + 65536]).to(data.embedding.device)].double().sum(0)
    return (total / len(ids)).float()


# ---- references ---------------------------------------------------------------------------------------------------------------

def question_lookup(arrays, rows, *, train_rows=None):
    """Mean train degradation of the exact same question (token sequence); the train mean where the question never occurs in train.
    Returns ([len(rows),7] predictions, coverage = share of rows whose question has train rows). No dataset-specific parsing."""
    train_rows = np.flatnonzero(arrays['split'] == 0) if train_rows is None else np.asarray(train_rows)
    d = degradation(arrays['delta'])
    sums, counts = {}, {}
    for key, row in zip(question_keys(arrays, train_rows), train_rows):
        sums[key] = sums.get(key, 0.0) + d[row]
        counts[key] = counts.get(key, 0) + 1
    fallback = d[train_rows].mean(0)
    keys = question_keys(arrays, rows)
    found = np.array([k in counts for k in keys])
    pred = np.stack([sums[k] / counts[k] if k in counts else fallback for k in keys])
    return pred, float(found.mean())


# ---- (b) perceptual score ---------------------------------------------------------------------------------------------------

def perceptual(model, data, arrays, rows, cells, *, seeds, target=TARGET_MEAN_K):
    """Replace one modality of every row by another row's (a seeded permutation) or by the train-mean image and see how much the
    prediction loses. `score` = (mse_variant - mse_base) / (mse_constant - mse_base): 0 = the model does not use the modality,
    1 = removing it leaves a router no better than predicting the train-mean curve (a normalisation chosen here)."""
    rows = np.asarray(rows)
    base_logits = predict_mixed(model, data, rows, rows)
    base = evaluate(predict_numpy(base_logits), arrays, rows, cells, target=target)
    constant = evaluate(np.broadcast_to(train_mean(arrays), (len(rows), 7)), arrays, rows, cells, target=target)
    gap = constant['mse'] - base['mse']
    result = dict(rows=int(len(rows)), base=brief(base), constant=brief(constant))

    def summarize(runs, extra=None):
        mses = np.array([r['mse'] for r in runs])
        degs = np.array([r['deg_pct'] for r in runs])
        out = dict(mse_mean=float(mses.mean()), mse_std=float(mses.std()), deg_pct_mean=float(degs.mean()), deg_pct_std=float(degs.std()),
                   score_mean=float((mses.mean() - base['mse']) / gap) if gap > 0 else float('nan'),
                   score_per_seed=[float((m - base['mse']) / gap) if gap > 0 else float('nan') for m in mses], runs=runs)
        out.update(extra or {})
        return out

    image_runs, question_runs, same = [], [], []
    for seed in seeds:
        order = np.random.Generator(np.random.PCG64(seed)).permutation(len(rows))
        other = rows[order]
        same.append(float((arrays['frame_row'][other] == arrays['frame_row'][rows]).mean()))
        image_runs.append(brief(evaluate(predict_numpy(predict_mixed(model, data, rows, other)), arrays, rows, cells, target=target)))
        question_runs.append(brief(evaluate(predict_numpy(predict_mixed(model, data, other, rows)), arrays, rows, cells, target=target)))
        # question_runs: the question of another row with this row's image; targets stay this row's own.
    mean_image = predict_mixed(model, data, rows, rows, visual=train_mean_visual(data, arrays))
    result['image_permuted'] = summarize(image_runs, dict(same_frame_fraction=float(np.mean(same))))
    result['question_permuted'] = summarize(question_runs)
    result['image_mean'] = summarize([brief(evaluate(predict_numpy(mean_image), arrays, rows, cells, target=target))])
    return result


# ---- (c) EMAP ---------------------------------------------------------------------------------------------------------------

def grid_logits(model, data, question_rows, frames, *, chunk=EMAP_FRAME_CHUNK, progress=lambda done, total: None):
    """Logits [Q,F,7] of every question of `question_rows` paired with every frame of `frames` (frame ids = rows of `data.pooled`)."""
    import torch
    question_rows = np.asarray(question_rows)
    frame_index = torch.from_numpy(np.asarray(frames).astype(np.int64)).to(data.pooled.device)
    out = np.empty((len(question_rows), len(frame_index), 7), np.float32)
    model.eval()
    with torch.no_grad():
        for i, row in enumerate(question_rows):
            _, question, mask = data.batch([row])
            for start in range(0, len(frame_index), chunk):
                visual = data.pooled[frame_index[start:start + chunk]]
                n = len(visual)
                out[i, start:start + n] = model(visual, question.expand(n, -1, -1), mask.expand(n, -1)).float().cpu().numpy()
            progress(i + 1, len(question_rows))
    return out


def emap_report(grid, own, arrays, rows, cells, *, target=TARGET_MEAN_K):
    """Marginal-plus-average (EMAP, Hessel & Lee 2020) on a question x frame grid of logits.

    grid [Q,F,7] logits; own[i] = column of the frame of question i's own row; rows = the Q row ids. For a prediction function f the
    additive model is f~(t,v) = E_v f(t,.) + E_t f(.,v) - E f, computed on the logits and on d_hat = sigmoid(logit). The original,
    the additive, the question-only (E_v), the image-only (E_t) and the constant predictor are scored on the Q rows; the variance of
    the whole grid is split into a question main effect, an image main effect and the interaction (two-way ANOVA, no replication)."""
    grid = np.asarray(grid, dtype=np.float64)
    q, f, _ = grid.shape
    own = np.asarray(own)
    report = dict(questions=int(q), frames=int(f), pairs=int(q * f))
    for scale, values in (('logit', grid), ('d_hat', predict_numpy(grid))):
        question_mean, image_mean, grand = values.mean(1), values.mean(0), values.mean((0, 1))
        index = np.arange(q)
        predictors = dict(original=values[index, own], additive=question_mean + image_mean[own] - grand, question_only=question_mean,
                          image_only=image_mean[own], constant=np.broadcast_to(grand, (q, 7)))
        total = ((values - grand) ** 2).sum((0, 1))
        by_question = f * ((question_mean - grand) ** 2).sum(0)
        by_image = q * ((image_mean - grand) ** 2).sum(0)
        interaction = total - by_question - by_image
        scored = {}
        for name, pred in predictors.items():
            d_hat = pred if scale == 'd_hat' else predict_numpy(pred)
            scored[name] = brief(evaluate(d_hat, arrays, rows, cells, target=target))
        report[scale] = dict(scored=scored, variance_share=dict(question=(by_question / total).tolist(), image=(by_image / total).tolist(),
                                                              interaction=(interaction / total).tolist()),
                             variance_total=total.tolist())
    return report


# ---- (d) Integrated Gradients ----------------------------------------------------------------------------------------------

def integrated_gradients(model, data, rows, baseline_visual, baseline_question, *, steps=IG_STEPS, row_batch=IG_ROW_BATCH, which='router',
                         progress=lambda done, total: None):
    """Integrated Gradients (Sundararajan et al. 2017) of every output d_hat_k = sigmoid(logit_k) for the pooled image features and
    the question embeddings, on the straight path from a baseline (every image/question token = `baseline_*`) to the input, midpoint
    Riemann sum of `steps` points. The two modalities move together along the path. Positional/camera/cell embeddings are part of the
    router and stay. Returns per row and output: sum of |attribution| and signed sum for each modality, F(x), F(baseline) and the
    number of question tokens; the signed sums add up to F(x) - F(baseline) (completeness)."""
    import torch
    rows = np.asarray(rows)
    n = len(rows)
    out = {name: np.zeros((n, 7)) for name in ('visual_abs', 'question_abs', 'visual_sum', 'question_sum', 'f_x', 'f_base')}
    out['question_tokens'] = np.zeros(n, dtype=np.int64)
    alphas = (torch.arange(steps, dtype=torch.float32, device=data.pooled.device) + 0.5) / steps
    model.eval()
    for start in range(0, n, row_batch):
        chunk = rows[start:start + row_batch]
        visual, question, mask = data.batch(chunk, which)
        visual, question = visual.float(), question.float()
        b, length = question.shape[:2]
        base_v = baseline_visual.float()[None].expand_as(visual)
        base_q = baseline_question.float()[None, None].expand_as(question)
        with torch.no_grad():
            f_x = torch.sigmoid(model(visual, question, mask)).double().cpu().numpy()
            f_b = torch.sigmoid(model(base_v.contiguous(), base_q.contiguous(), mask)).double().cpu().numpy()
        a_v, a_q = alphas.view(1, steps, 1, 1, 1), alphas.view(1, steps, 1, 1)
        path_v = (base_v[:, None] + a_v * (visual - base_v)[:, None]).reshape(b * steps, *visual.shape[1:]).requires_grad_(True)
        path_q = (base_q[:, None] + a_q * (question - base_q)[:, None]).reshape(b * steps, length, -1).requires_grad_(True)
        path_m = mask[:, None].expand(b, steps, length).reshape(b * steps, length)
        with torch.enable_grad():
            y = torch.sigmoid(model(path_v, path_q, path_m))
            for k in range(7):
                grad_v, grad_q = torch.autograd.grad(y[:, k].sum(), (path_v, path_q), retain_graph=k < 6)
                att_v = grad_v.view(b, steps, *visual.shape[1:]).mean(1) * (visual - base_v)
                att_q = grad_q.view(b, steps, length, -1).mean(1) * (question - base_q) * mask[..., None]
                sl = slice(start, start + b)
                out['visual_abs'][sl, k] = att_v.abs().sum((1, 2, 3)).double().cpu().numpy()
                out['question_abs'][sl, k] = att_q.abs().sum((1, 2)).double().cpu().numpy()
                out['visual_sum'][sl, k] = att_v.sum((1, 2, 3)).double().cpu().numpy()
                out['question_sum'][sl, k] = att_q.sum((1, 2)).double().cpu().numpy()
        out['f_x'][start:start + b], out['f_base'][start:start + b] = f_x, f_b
        out['question_tokens'][start:start + b] = mask.sum(1).cpu().numpy()
        progress(min(start + b, n), n)
    return out


def ig_report(ig, visual_tokens):
    """Summaries of `integrated_gradients`: modality shares of the total |attribution|, per-token values and the completeness error."""
    visual, question = ig['visual_abs'], ig['question_abs']
    share = visual / (visual + question)
    delta = ig['f_x'] - ig['f_base']
    error = np.abs(ig['visual_sum'] + ig['question_sum'] - delta)
    return dict(rows=int(len(visual)),
                image_share_of_abs_mean=share.mean(0).tolist(), image_share_of_abs_p10=np.percentile(share, 10, axis=0).tolist(),
                image_share_of_abs_p90=np.percentile(share, 90, axis=0).tolist(),
                share_of_mean_abs=(visual.mean(0) / (visual.mean(0) + question.mean(0))).tolist(),
                image_abs_per_token_mean=(visual / visual_tokens).mean(0).tolist(),
                question_abs_per_token_mean=(question / ig['question_tokens'][:, None]).mean(0).tolist(),
                question_tokens_mean=float(ig['question_tokens'].mean()), visual_tokens=int(visual_tokens),
                baseline_output_mean=ig['f_base'].mean(0).tolist(), input_output_mean=ig['f_x'].mean(0).tolist(),
                completeness_abs_error_mean=error.mean(0).tolist(), completeness_relative_error=(error.sum(0) / np.abs(delta).sum(0)).tolist(),
                delta_abs_mean=np.abs(delta).mean(0).tolist())


# ---- (e) attention of [CLS] ------------------------------------------------------------------------------------------------

def block_attention(model, visual, question, mask):
    """Attention probabilities [batch, heads, N, N] of every router block, recomputed from the block's own input.

    The router's blocks use torch SDPA, which returns no weights, so a forward pre-hook records each block's input and key mask and the
    weights are rebuilt from the block's own norm1/qkv (the same projection, softmax over unmasked keys). The router's forward is
    unchanged; it must be in eval mode so that nothing depends on dropout."""
    import torch
    if model.training:
        raise ValueError('block_attention needs the router in eval mode')
    seen = []
    handles = [block.register_forward_pre_hook(lambda module, args: seen.append((module, args[0].detach(), args[1].detach())))
               for block in model.blocks]
    try:
        with torch.no_grad():
            model(visual, question, mask)
    finally:
        for handle in handles:
            handle.remove()
    result = []
    with torch.no_grad():
        for block, x, attend in seen:
            b, n, d = x.shape
            q, k, _ = block.qkv(block.norm1(x)).view(b, n, 3, block.heads, d // block.heads).permute(2, 0, 3, 1, 4)
            scores = (q @ k.transpose(-2, -1)) * (d // block.heads) ** -0.5
            result.append(scores.masked_fill(~attend[:, None, None, :], float('-inf')).softmax(-1))
    return result


def _cls_masses(row, visual_tokens):
    """[..., N] attention of the [CLS] query -> [..., 3] mass on (CLS itself, image tokens, question tokens)."""
    import torch
    return torch.stack((row[..., 0], row[..., 1:1 + visual_tokens].sum(-1), row[..., 1 + visual_tokens:].sum(-1)), dim=-1)


def attention_report(model, data, rows, *, batch_size=ATTENTION_BATCH, which='router', progress=lambda done, total: None):
    """Where the [CLS] query looks. Per layer and head the attention mass on (CLS, image tokens, question tokens), plus the same for
    the head-mean attention rolled out through the layers (Abnar & Zuidema 2020: A = 0.5 A_l + 0.5 I, multiplied from the first layer).
    Per-token values divide the mass by the number of tokens of the group, so a group is not favoured for being large. Descriptive:
    where attention goes is not a measure of what the prediction depends on."""
    import torch
    rows = np.asarray(rows)
    visual_tokens = 6 * data.cells
    layers = len(model.blocks)
    heads = model.blocks[0].heads
    mass = np.zeros((layers, heads, 3))
    per_token = np.zeros((layers, heads, 3))
    rollout_mass, rollout_per_token = np.zeros(3), np.zeros(3)
    lengths_total = 0
    for start in range(0, len(rows), batch_size):
        visual, question, mask = data.batch(rows[start:start + batch_size], which)
        b = len(visual)
        matrices = block_attention(model, visual, question, mask)
        lengths = mask.sum(1).double()
        counts = torch.stack((torch.ones(b, dtype=torch.float64, device=lengths.device),
                              torch.full((b,), float(visual_tokens), dtype=torch.float64, device=lengths.device), lengths), dim=-1)
        for layer, matrix in enumerate(matrices):
            masses = _cls_masses(matrix[:, :, 0, :], visual_tokens).double()          # [b,heads,3]
            mass[layer] += masses.sum(0).cpu().numpy()
            per_token[layer] += (masses / counts[:, None, :]).sum(0).cpu().numpy()
        n = matrices[0].shape[-1]
        eye = torch.eye(n, dtype=matrices[0].dtype, device=matrices[0].device)[None]
        rolled = None
        for matrix in matrices:
            step = 0.5 * matrix.mean(1) + 0.5 * eye
            rolled = step if rolled is None else step @ rolled
        masses = _cls_masses(rolled[:, 0, :], visual_tokens).double()
        rollout_mass += masses.sum(0).cpu().numpy()
        rollout_per_token += (masses / counts).sum(0).cpu().numpy()
        lengths_total += b
        progress(min(start + batch_size, len(rows)), len(rows))
    names = ('cls', 'image', 'question')
    return dict(rows=int(lengths_total), layers=layers, heads=heads, groups=list(names), visual_tokens=visual_tokens,
                mass=(mass / lengths_total).tolist(), mass_per_token=(per_token / lengths_total).tolist(),
                mass_head_mean=(mass.mean(1) / lengths_total).tolist(),
                rollout_mass=(rollout_mass / lengths_total).tolist(), rollout_mass_per_token=(rollout_per_token / lengths_total).tolist())


# ---- (f) same question, different image (analysis only) ------------------------------------------------------------------------

def pair_analysis(d_hat, d, keys, *, minimum=PAIR_MIN_GROUP):
    """Rows that share the exact question: how much of the true degradation varies across their images and how much of that the
    router reproduces. Values are centred inside each question group. This is a diagnostic; it is not used as a training signal."""
    groups = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)
    members = [idx for idx in groups.values() if len(idx) >= minimum]
    if not members:
        raise ValueError('No question occurs twice')
    index = np.concatenate(members)
    true_c = np.concatenate([d[idx] - d[idx].mean(0) for idx in members])
    pred_c = np.concatenate([d_hat[idx] - d_hat[idx].mean(0) for idx in members])
    total = ((d[index] - d[index].mean(0)) ** 2).sum(0)
    within_true, within_pred = (true_c ** 2).sum(0), (pred_c ** 2).sum(0)
    corr = [float(np.corrcoef(pred_c[:, k], true_c[:, k])[0, 1]) if within_pred[k] > 0 and within_true[k] > 0 else float('nan') for k in range(7)]
    return dict(groups=len(members), rows=int(len(index)), true_within_share=(within_true / total).tolist(),
                pred_to_true_within_ratio=(within_pred / within_true).tolist(), correlation_within=corr,
                r2_within=(1.0 - ((true_c - pred_c) ** 2).sum(0) / within_true).tolist())
