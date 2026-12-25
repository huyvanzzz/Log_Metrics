"""MAP offline stages: reference attention, QCTS teachers and predictor training.

Phases (each resumable, chunks written atomically):
  teacher_ref : per frame, p^l_ref for all 24 layers with "What is shown in this image?"
  teacher     : per question row, p^l for all layers -> l* = argmax JS(p^l, p^l_ref), teacher p^{l*}
                (train/val rows of a MAP run, or the test rows of a direct-pruning benchmark run)
  train       : AttentionPredictor trained with KL(teacher || p_hat); best epoch by val KL
"""
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from internvl_benchmark.store import atomic_json, read_json, read_jsonl

CHUNK = 64


def _parts(root, phase):
    if phase == 'teacher_ref':
        return [('ref', read_jsonl(Path(root) / 'ref.jsonl'))]
    if phase == 'teacher':
        if read_json(Path(root) / 'run.json')['experiment']['stage'] == 'benchmark':  # direct pruning on test
            return [('test', read_jsonl(Path(root) / 'inputs.jsonl'))]
        return [('train', read_jsonl(Path(root) / 'train.jsonl')), ('val', read_jsonl(Path(root) / 'val.jsonl'))]
    raise ValueError(phase)


def _chunk_path(root, part, index):
    return Path(root) / 'teacher' / part / f'{index:06d}.npz'


def _chunks(rows):
    return [(i, i * CHUNK, min(len(rows), (i + 1) * CHUNK)) for i in range((len(rows) + CHUNK - 1) // CHUNK)]


def work_for(root, phase):
    if phase == 'train':
        return [['train']]
    items = [[part, i] for part, rows in _parts(root, phase) for i, _, _ in _chunks(rows)
             if not _chunk_path(root, part, i).exists()]
    return [items[r::2] for r in range(2) if items[r::2]] or [[]]


def phase_complete(root, phase):
    root = Path(root)
    if phase == 'train':
        return (root / 'predictor' / 'best.pt').exists() and (root / 'predictor' / 'done.json').exists()
    return all(_chunk_path(root, part, i).exists() for part, rows in _parts(root, phase) for i, _, _ in _chunks(rows))


def _save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix='.npz')
    os.close(fd)
    try:
        np.savez(name, **arrays)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def layer_distributions(model, rows, features, *, with_raw=False):
    """[B, L, N] p^l for every layer (head- and question-averaged attention to visual tokens, Eq. 1).
    with_raw: also return the same attention before the per-layer renormalisation ([B, L, N])."""
    import torch
    from internvl_benchmark.adapter import fuse_and_compact
    from .engine import prefill
    from .map_method import make_observer
    store, raw = {}, ({} if with_raw else None)
    observer = make_observer(store, raw)
    fused = fuse_and_compact(model, rows, features, topk=False)
    prefill(model, fused, rows, {layer: observer for layer in range(len(model.model.layers))})
    dist = torch.stack([torch.stack(store[i]) for i in range(len(rows))]).float()
    if not with_raw:
        return dist
    return dist, torch.stack([torch.stack(raw[i]) for i in range(len(rows))]).float()


def last_query_distributions(model, rows, features):
    """[B, L, N] raw attention of the last prompt token to the visual tokens at every layer, with the same
    collector (and definition) as the prompt-attention export that Sum24 uses."""
    from internvl_analysis.collector import collect_prompt_attention
    from internvl_benchmark.adapter import fuse_and_compact
    fused = fuse_and_compact(model, rows, features, topk=False)
    if 'image_positions' not in fused:
        width = fused['input_ids'].shape[1]
        fused['image_positions'] = [[width - len(r['input_ids']) + p for p in r['image_positions']] for r in rows]
    return collect_prompt_attention(model, fused, layer_ids=list(range(len(model.model.layers)))).float()


def run_teacher(root, phase, items, model, cache, *, update, check):
    import torch
    from .map_method import qcts
    root = Path(root)
    exp = read_json(root / 'run.json')['experiment']
    parts = dict(_parts(root, phase))
    refs = None
    if phase == 'teacher':
        refs = {}
        for _, rows in _parts(root, 'teacher_ref'):
            for i, start, end in _chunks(rows):
                data = np.load(_chunk_path(root, 'ref', i))
                for key, dist in zip(data['feature_keys'], data['layers']):
                    refs[str(key)] = dist
    for done, (part, index) in enumerate(items):
        check()
        path = _chunk_path(root, part, index)
        if path.exists():
            continue
        rows = parts[part]
        _, start, end = _chunks(rows)[index]
        chunk = rows[start:end]
        direct = exp['stage'] == 'benchmark'
        layers, last, raws = [], [], []
        want_raw = direct and phase == 'teacher'
        for b in range(0, len(chunk), exp['batch_size']):
            batch = chunk[b:b + exp['batch_size']]
            features = [cache[r['feature_index']] for r in batch]
            if want_raw:
                dist, raw = layer_distributions(model, batch, features, with_raw=True)
                layers.append(dist.cpu())
                raws.append(raw.cpu())
            else:
                layers.append(layer_distributions(model, batch, features).cpu())
            if phase == 'teacher_ref' and direct:
                last.append(last_query_distributions(model, batch, features).cpu())
            update(stage=phase, processed=done, total=len(items), detail=f'{part} chunk {index} {b + len(batch)}/{len(chunk)}')
        layers = torch.cat(layers)
        if phase == 'teacher_ref':
            extra = dict(layers_last=torch.cat(last).numpy().astype(np.float32)) if direct else {}
            _save_npz(path, feature_keys=np.array([r['feature_key'] for r in chunk]),
                      layers=layers.numpy().astype(np.float32 if direct else np.float16), **extra)
        else:
            teachers, best, js = [], [], []
            for row, dist in zip(chunk, layers):
                t, l, j = qcts(dist, torch.from_numpy(refs[row['feature_key']].astype(np.float32)))
                teachers.append(t.numpy())
                best.append(l)
                js.append(j.numpy())
            _save_npz(path, sample_ids=np.array([r['sample_id'] for r in chunk]),
                      eval_ids=np.array([r['eval_id'] for r in chunk], dtype=np.int64),
                      teacher=np.stack(teachers).astype(np.float32), layer=np.array(best, dtype=np.int16),
                      js=np.stack(js).astype(np.float32),
                      layer_sum=layers.double().sum(1).float().numpy(),  # sum over layers (Sum24 with Eq. 1 query)
                      # direct runs: sum over layers of the question-averaged attention, not renormalised per layer
                      **(dict(layer_sum_raw=torch.cat(raws).double().sum(1).float().numpy()) if want_raw else {}))
        update(stage=phase, processed=done + 1, total=len(items))


def load_teachers(root, part):
    root = Path(root)
    rows = read_jsonl(root / f'{part}.jsonl')
    teacher, layer = [], []
    for i, start, end in _chunks(rows):
        data = np.load(_chunk_path(root, part, i))
        if list(data['sample_ids']) != [r['sample_id'] for r in rows[start:end]]:
            raise ValueError('Teacher chunk does not match rows')
        teacher.append(data['teacher'])
        layer.append(data['layer'])
    return rows, np.concatenate(teacher), np.concatenate(layer)


def _batch_inputs(model, rows, cache):
    from internvl_benchmark.adapter import fuse_and_compact
    from .engine import initial_state
    from .map_method import predictor_inputs
    fused = fuse_and_compact(model, rows, [cache[r['feature_index']] for r in rows], topk=False)
    return predictor_inputs(fused['inputs_embeds'], initial_state(fused, rows))


def evaluate(model, predictor, rows, teachers, cache, batch_size):
    import torch
    from .map_method import kl_loss
    total, count = 0.0, 0
    predictor.eval()
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            target = torch.from_numpy(teachers[start:start + batch_size]).to(next(predictor.parameters()).device)
            loss = kl_loss(target, predictor(*_batch_inputs(model, batch, cache)))
            total += float(loss) * len(batch)
            count += len(batch)
    return total / count


def run_train(root, model, cache, *, update, check):
    import torch
    from .map_method import AttentionPredictor, kl_loss, save_predictor
    root = Path(root)
    exp = read_json(root / 'run.json')['experiment']
    out = root / 'predictor'
    out.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    train_rows, train_t, train_layers = load_teachers(root, 'train')
    val_rows, val_t, _ = load_teachers(root, 'val')
    torch.manual_seed(exp['seed'])
    predictor = AttentionPredictor(**exp['predictor']).to(device)
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=exp['learning_rate'], weight_decay=exp['weight_decay'])
    first_epoch, history = 0, []
    resume = out / 'last.pt'
    if resume.exists():
        blob = torch.load(resume, map_location='cpu', weights_only=False)
        predictor.load_state_dict(blob['state_dict'])
        optimizer.load_state_dict(blob['optimizer'])
        first_epoch, history = blob['epoch'] + 1, blob['history']
    bs = exp['train_batch_size']
    steps = (len(train_rows) + bs - 1) // bs
    for epoch in range(first_epoch, exp['epochs']):
        order = torch.randperm(len(train_rows), generator=torch.Generator().manual_seed(exp['seed'] + epoch)).tolist()
        predictor.train()
        running, started = 0.0, time.time()
        for step in range(steps):
            check()
            idx = order[step * bs:(step + 1) * bs]
            batch = [train_rows[i] for i in idx]
            with torch.no_grad():
                inputs = _batch_inputs(model, batch, cache)
            target = torch.from_numpy(train_t[idx]).to(device)
            loss = kl_loss(target, predictor(*inputs))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += float(loss)
            update(stage=f'train epoch {epoch + 1}/{exp["epochs"]}', processed=step + 1, total=steps,
                   detail=f'kl={running / (step + 1):.4f}')
        val = evaluate(model, predictor, val_rows, val_t, cache, bs)
        history.append(dict(epoch=epoch, train_kl=running / steps, val_kl=val, seconds=time.time() - started))
        meta = dict(history=history, teacher_layer_histogram=np.bincount(train_layers, minlength=24).tolist(),
                    run_fingerprint=read_json(root / 'run.json')['fingerprint'])
        if val <= min(h['val_kl'] for h in history):
            save_predictor(out / 'best.pt', predictor, dict(meta, epoch=epoch, val_kl=val))
        torch.save(dict(state_dict=predictor.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                        history=history), out / 'last.pt.tmp')
        os.replace(out / 'last.pt.tmp', resume)
        atomic_json(out / 'history.json', meta)
    atomic_json(out / 'done.json', dict(history=history))
