"""2-GPU workers for Stage 1 (per-head P_last score extraction) and Stage 2 (before-block-0 Top-K generation)."""
from __future__ import annotations

import argparse
import contextlib
import importlib
import inspect
import os
from pathlib import Path
import threading
import time

from filelock import FileLock
import numpy as np

from internvl_benchmark.store import atomic_json, read_json, read_jsonl
from .config import shard_indices
from .storage import (
    BatchStore,
    ScoreShard,
    compute_head_subset_scores,
    read_config_selection,
    read_run,
)


def _numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)


def collect_last_prompt_per_head(model, batch: dict, image_positions, last_positions, *, layer_ids):
    """Extract exact FP32 post-RoPE per-head visual attention [B, L, 16, 1536] at P_last only."""
    import torch

    llm = model.language_model.model if hasattr(model, 'language_model') else model.model
    mask = batch['attention_mask'].bool()
    bsz, seq_len = mask.shape
    layers = [int(i) for i in layer_ids]
    first_attn = llm.layers[layers[0]].attention
    num_heads = int(first_attn.num_key_value_heads * first_attn.num_key_value_groups)
    num_visual = len(image_positions[0])

    img_tensors = [torch.as_tensor(list(p), dtype=torch.long, device=mask.device) for p in image_positions]
    last_tensors = [torch.as_tensor([int(p)], dtype=torch.long, device=mask.device) for p in last_positions]
    out = torch.zeros((bsz, len(layers), num_heads, num_visual), dtype=torch.float32)

    handles = []
    state = {}
    seen = set()

    def _decoder_args():
        vals = {k: batch[k] for k in ('attention_mask', 'inputs_embeds') if k in batch}
        if 'inputs_embeds' not in vals:
            vals['input_ids'] = batch['input_ids']
        pos = batch.get('position_ids', batch.get('prompt_positions'))
        if pos is not None:
            vals['position_ids'] = pos
        return dict(**vals, use_cache=False, output_attentions=False, return_dict=True)

    with torch.inference_mode():
        try:
            for axis, index in enumerate(layers):
                attn = llm.layers[index].attention

                def pre(module, args, kwargs, idx=index):
                    bound = inspect.signature(module.forward).bind_partial(*args, **kwargs).arguments
                    state[idx] = {k: bound.get(k) for k in ('position_ids', 'past_key_value')}

                def proj(module, args, packed, attn_mod=attn, idx=index, ax=axis):
                    st = state.pop(idx)
                    if st.get('past_key_value') is not None:
                        raise ValueError('collect_last_prompt_per_head requires no KV cache')
                    b, t, _ = packed.shape
                    g = int(attn_mod.num_key_value_groups)
                    d = int(attn_mod.head_dim)
                    h_kv = int(attn_mod.num_key_value_heads)
                    h_q = h_kv * g
                    p = packed.view(b, t, h_kv, g + 2, d)
                    q = p[..., :g, :].reshape(b, t, h_q, d).transpose(1, 2)
                    k = p[..., -2, :].transpose(1, 2)

                    mod = importlib.import_module(type(attn_mod).__module__)
                    pos_ids = st.get('position_ids')
                    if pos_ids is None:
                        pos_ids = torch.arange(t, device=q.device)[None]
                    rope_len = max(t, getattr(attn_mod, '_rope_seq_len', attn_mod.max_position_embeddings)) if hasattr(attn_mod, '_native_forward') else t
                    cos, sin = attn_mod.rotary_emb(k, seq_len=rope_len)
                    q, k = mod.apply_rotary_pos_emb(q, k, cos, sin, pos_ids)
                    k_full = mod.repeat_kv(k, g).float()
                    key_idx = torch.arange(t, device=q.device)
                    scale = d ** -0.5

                    layer_val = torch.zeros((b, h_q, num_visual), dtype=torch.float32, device=q.device)
                    for r_i in range(b):
                        qp = last_tensors[r_i]
                        scores = (q[r_i, :, qp].float() @ k_full[r_i].transpose(-2, -1)) * scale  # [H, 1, T]
                        allowed = mask[r_i][None, :] & (key_idx[None, :] <= qp[:, None])
                        probs = scores.masked_fill(~allowed[None], float('-inf')).softmax(dim=-1)
                        layer_val[r_i] = probs[:, 0, img_tensors[r_i]]
                    out[:, ax] = layer_val.cpu()
                    seen.add(idx)

                handles.append(attn.register_forward_pre_hook(pre, with_kwargs=True))
                handles.append(attn.wqkv.register_forward_hook(proj))

            llm(**_decoder_args())
        finally:
            for handle in handles:
                handle.remove()

    if seen != set(layers):
        raise RuntimeError('Not all requested layers executed')
    if not torch.isfinite(out).all() or (out < 0).any() or (out.sum(-1) > 1.0001).any():
        raise ValueError('Invalid reconstructed per-head attention')
    return out


def execute_score_batches(root, run: dict, rank: int, rows: list, model, reader, progress=lambda **k: None, *, operations=None):
    """Extract per-head P_last attention on unique_layers and commit mean-over-selected-heads scores."""
    ops = dict(operations or {})
    if 'fuse' not in ops:
        from internvl_benchmark.adapter import fuse_and_compact
        ops['fuse'] = fuse_and_compact
    if 'collect' not in ops:
        ops['collect'] = collect_last_prompt_per_head

    exp = run['experiment']
    indices = shard_indices(int(exp['count']), int(rank), 2)
    batch_size = int(exp['batch_size'])
    unique_layers = list(exp['unique_layers'])
    head_configs = list(exp['head_configs'])
    shard = ScoreShard(root, run, rank)

    for local in range(0, len(indices), batch_size):
        ids = indices[local:local + batch_size]
        if all(i in shard.done for i in range(local, local + len(ids))):
            progress(stage='scores', processed=local + len(ids))
            continue
        if any(i in shard.done for i in range(local, local + len(ids))):
            raise ValueError('Partial score batch commit detected')

        batch_rows = [rows[i] for i in ids]
        projected = [reader[r['feature_index']] for r in batch_rows]
        if operations is None and any(
            np.asarray(a).shape != (6, 256, 2048) or np.asarray(a).dtype != np.float16 or not np.isfinite(a).all()
            for a in projected
        ):
            raise ValueError('Invalid projected cache batch')

        fused = ops['fuse'](model, batch_rows, projected)
        width = int(fused['attention_mask'].shape[1])

        image_positions = []
        last_positions = []
        for row in batch_rows:
            length = len(row['input_ids'])
            offset = width - length
            image_positions.append([offset + int(p) for p in row['image_positions']])
            last_positions.append(offset + length - 1)

        progress(stage='scores_batch', processed=local)
        raw_per_head = _numpy(ops['collect'](model, fused, image_positions, last_positions, layer_ids=unique_layers))
        batch_scores = compute_head_subset_scores(raw_per_head, unique_layers, head_configs)
        shard.commit(local, batch_scores)
        progress(stage='scores', processed=local + len(ids))

    progress(stage='done', processed=len(indices))


def execute_bench_task(
    root,
    run: dict,
    task: dict,
    rows: list,
    model,
    tokenizer,
    cache,
    attempt: str,
    *,
    rank: int = 0,
    generate_fn=None,
    progress=lambda **k: None,
    check=lambda: None,
):
    """Offline before-block-0 Top-K generation using precomputed head-subset selections."""
    if generate_fn is None:
        from internvl_topk_benchmark.generation import generate_batch as generate_fn

    root = Path(root)
    cfg_name = str(task['name'])
    starts = list(task['batch_starts'])
    finalize = bool(task.get('finalize_in_worker', True))
    store = BatchStore(root, run, cfg_name)
    exp = run['experiment']
    selection = read_config_selection(store.folder, len(rows), int(exp['k']))

    torch = None
    device = None
    if model is not None:
        import torch
        device = next(model.parameters()).device
    on_cuda = device is not None and device.type == 'cuda'

    def sync():
        if on_cuda:
            torch.cuda.synchronize(device)

    guard = FileLock(str(store.folder / 'config.lock'), timeout=0) if finalize else contextlib.nullcontext()
    processed = 0
    with guard:
        sync()
        if on_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        for start in starts:
            check()
            old = store.load(start)
            if old is not None:
                processed += len(old)
                progress(stage='bench', config=cfg_name, processed=processed)
                continue

            batch_rows = rows[start:start + int(exp['batch_size'])]
            batch = [dict(r, selection=selection[start + i].tolist()) for i, r in enumerate(batch_rows)]
            projected = [cache[r['feature_index']] for r in batch]

            sync()
            t0 = time.monotonic()
            generated = generate_fn(model, tokenizer, batch, projected)
            sync()
            elapsed = time.monotonic() - t0

            if len(generated) != len(batch):
                raise ValueError('generate_fn returned unexpected batch length')
            gen_rows = [
                dict(
                    value,
                    sample_id=r.get('sample_id', f"eval-{r['eval_id']}"),
                    eval_id=r['eval_id'],
                    question=r.get('question', ''),
                    reference=r.get('answer', r.get('reference', '')),
                )
                for r, value in zip(batch, generated)
            ]
            timing = dict(
                start=int(start),
                count=len(gen_rows),
                elapsed_s=float(elapsed),
                rank=int(rank),
                attempt=str(attempt),
            )
            store.commit(start, gen_rows, timing)
            processed += len(gen_rows)
            progress(stage='bench', config=cfg_name, processed=processed)

        if finalize:
            store.complete_rows()


def run_worker(root_dir: str, stage: str, rank: int, attempt: str):
    root = Path(root_dir).resolve()
    run = read_run(root)
    status_path = root / f'status_{stage}_rank{rank}.json'
    state_lock = threading.Lock()
    current = dict(
        state='starting',
        stage=stage,
        rank=int(rank),
        attempt=str(attempt),
        pid=os.getpid(),
        processed=0,
        heartbeat=time.time(),
    )

    def write_status(**updates):
        with state_lock:
            current.update(updates)
            current['heartbeat'] = time.time()
            atomic_json(status_path, dict(current))

    stop_event = threading.Event()

    def hb():
        while not stop_event.wait(15):
            write_status()

    hb_thread = threading.Thread(target=hb, daemon=True)
    hb_thread.start()

    try:
        import torch
        from transformers import AutoTokenizer
        from internvl_analysis.checkpoint import load_merged
        from internvl_benchmark.adapter import build_adapter, load_llm
        from internvl_benchmark.cache import open_cache

        write_status(stage='loading_model')
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        if run.get('merged_dir'):
            model = load_merged(run['merged_dir'], device)
        else:
            model = build_adapter(load_llm(run['base_dir'], device)).requires_grad_(False)

        reader = open_cache(run['cache_receipt'])
        rows = read_jsonl(run['inputs_file'])

        write_status(state='ready', stage=f'waiting_go_{stage}')
        go_file = root / f'go_{stage}.json'
        while not go_file.exists():
            time.sleep(0.5)

        write_status(state='running', stage=stage)
        if stage == 'scores':
            execute_score_batches(
                root, run, rank, rows, model, reader,
                progress=lambda **kw: write_status(
                    state='running',
                    rank_processed=int(kw.get('processed', 0)),
                    **kw,
                ),
            )
        elif stage == 'bench':
            tokenizer = AutoTokenizer.from_pretrained(
                run['base_dir'], trust_remote_code=True, use_fast=False, local_files_only=True
            )
            schedule = read_json(root / 'bench_schedule.json')
            my_tasks = schedule['tasks'][rank] if rank < len(schedule['tasks']) else []
            completed_before = 0
            batch_size = int(run['experiment']['batch_size'])
            total_rows = len(rows)
            for task in my_tasks:
                task_total = sum(min(batch_size, total_rows - int(s)) for s in task['batch_starts'])
                execute_bench_task(
                    root, run, task, rows, model, tokenizer, reader, attempt,
                    rank=rank,
                    progress=lambda _off=completed_before, **kw: write_status(
                        state='running',
                        rank_processed=_off + int(kw.get('processed', 0)),
                        **kw,
                    ),
                )
                completed_before += task_total
        else:
            raise ValueError(f'Unknown stage: {stage}')
        write_status(state='done', stage='done')
    except BaseException as exc:
        write_status(state='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        stop_event.set()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--stage', required=True, choices=('scores', 'bench'))
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    run_worker(args.root, args.stage, args.rank, args.attempt)


if __name__ == '__main__':
    main()
