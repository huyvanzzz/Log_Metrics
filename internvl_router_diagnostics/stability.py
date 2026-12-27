"""Experiment 4: NLL Target Stability under 5%, 10%, and 20% token selection perturbations (R=1)."""
import gc
from pathlib import Path
import numpy as np
from . import K_VALUES, PERTURBATIONS
from .analysis import degradation_np, variance_decomposition

TOKENS = 1536
TARGET_LAYER = 17
DEFAULT_BATCH_SIZES = {
    'ref': 4, 8: 16, 16: 16, 32: 16, 64: 12, 128: 8, 256: 8, 512: 6,
}


def topk_sorted(scores_row, k):
    """Exact top-K token indices sorted in ascending RoPE order (mergesort tie-breaking)."""
    row = np.asarray(scores_row, dtype=np.float32)
    if row.shape != (TOKENS,):
        raise ValueError(f'Expected 1D attention row of length {TOKENS}, got {row.shape}')
    top = np.argsort(-row, kind='mergesort')[:int(k)]
    return np.sort(top).astype(np.int64)


def perturb_topk(scores_row, k, frac, rng):
    """Replace max(1, round(frac * k)) tokens of Top-K with random non-Top-K tokens, keeping RoPE order."""
    v0 = topk_sorted(scores_row, k)
    if frac <= 0.0:
        return v0
    m = max(1, int(round(frac * int(k))))
    m = min(m, int(k), TOKENS - int(k))
    mask = np.ones(TOKENS, dtype=bool)
    mask[v0] = False
    outside = np.flatnonzero(mask)
    drop_pos = rng.choice(int(k), size=m, replace=False)
    keep_mask = np.ones(int(k), dtype=bool)
    keep_mask[drop_pos] = False
    add_tokens = rng.choice(outside, size=m, replace=False)
    perturbed = np.concatenate([v0[keep_mask], add_tokens])
    return np.sort(perturbed).astype(np.int64)


def select_stability_subset(templates, *, n=1000, seed=42):
    """Deterministically sample up to n QAs from templates having >= 2 QAs for within-template comparison."""
    tpls = np.asarray(list(templates))
    _, inv, counts = np.unique(tpls, return_inverse=True, return_counts=True)
    eligible = np.flatnonzero(counts[inv] >= 2)
    if len(eligible) == 0:
        eligible = np.arange(len(tpls))
    rng = np.random.default_rng(seed)
    take = min(int(n), len(eligible))
    chosen = np.sort(rng.choice(eligible, size=take, replace=False)).astype(np.int64)
    return chosen


def summarize_stability(nll_ref, nll_variants, subset_indices, full_delta, full_templates):
    """Compute selection variance sigma^2_{i,k} across V0..V3 (R=1) and compare to within-template variance.

    nll_ref: [N_sub]
    nll_variants: [N_sub, len(PERTURBATIONS), len(K_VALUES)]
    """
    ref = np.asarray(nll_ref, dtype=np.float64)
    vals = np.asarray(nll_variants, dtype=np.float64)
    if ref.ndim != 1 or vals.shape != (len(ref), len(PERTURBATIONS), len(K_VALUES)):
        raise ValueError(f'Unexpected stability array shapes: ref={ref.shape}, vals={vals.shape}')

    delta_v = vals - ref[:, None, None]  # [N_sub, 4, 7]
    deg_v = degradation_np(delta_v)      # [N_sub, 4, 7]

    # Across-variant variance per (QA, K) with ddof=1 over {V0, V1, V2, V3}
    var_dnll_all = np.var(delta_v, axis=1, ddof=1)  # [N_sub, 7]
    var_deg_all = np.var(deg_v, axis=1, ddof=1)     # [N_sub, 7]

    # Within-template variance on full dataset (both delta-NLL and degradation)
    full_delta = np.asarray(full_delta, dtype=np.float64)
    full_deg = degradation_np(full_delta)
    full_tpls = np.asarray(list(full_templates))
    wt_dnll_full = variance_decomposition(full_delta, full_tpls)['per_k']
    wt_deg_full = variance_decomposition(full_deg, full_tpls)['per_k']

    # Also compute within-template variance restricted to templates present in the subset
    sub_tpl_set = set(full_tpls[np.asarray(subset_indices, dtype=np.int64)].tolist())
    in_sub_tpl = np.array([t in sub_tpl_set for t in full_tpls], dtype=bool)
    wt_dnll_sub = variance_decomposition(full_delta[in_sub_tpl], full_tpls[in_sub_tpl])['per_k']
    wt_deg_sub = variance_decomposition(full_deg[in_sub_tpl], full_tpls[in_sub_tpl])['per_k']

    per_k = []
    per_variant = []
    for j, k in enumerate(K_VALUES):
        sel_var_dnll = float(var_dnll_all[:, j].mean())
        sel_var_deg = float(var_deg_all[:, j].mean())
        w_dnll = float(wt_dnll_full[j]['within_var'])
        w_deg = float(wt_deg_full[j]['within_var'])
        w_dnll_s = float(wt_dnll_sub[j]['within_var'])
        w_deg_s = float(wt_deg_sub[j]['within_var'])
        row = dict(
            k=int(k),
            sel_var_dnll=sel_var_dnll,
            sel_std_dnll=float(np.sqrt(sel_var_dnll)),
            within_tpl_var_dnll_full=w_dnll,
            within_tpl_var_dnll_matched=w_dnll_s,
            ratio_dnll_vs_full=float(sel_var_dnll / w_dnll) if w_dnll > 0 else float('nan'),
            ratio_dnll_vs_matched=float(sel_var_dnll / w_dnll_s) if w_dnll_s > 0 else float('nan'),
            sel_var_deg=sel_var_deg,
            sel_std_deg=float(np.sqrt(sel_var_deg)),
            within_tpl_var_deg_full=w_deg,
            within_tpl_var_deg_matched=w_deg_s,
            ratio_deg_vs_full=float(sel_var_deg / w_deg) if w_deg > 0 else float('nan'),
            ratio_deg_vs_matched=float(sel_var_deg / w_deg_s) if w_deg_s > 0 else float('nan'),
        )
        for vi, (vname, frac) in enumerate(PERTURBATIONS):
            if vi == 0:
                continue
            diff_dnll = delta_v[:, vi, j] - delta_v[:, 0, j]
            diff_deg = deg_v[:, vi, j] - deg_v[:, 0, j]
            pair_var_dnll = float(0.5 * np.mean(diff_dnll ** 2))
            pair_var_deg = float(0.5 * np.mean(diff_deg ** 2))
            row[f'{vname}_mae_dnll'] = float(np.mean(np.abs(diff_dnll)))
            row[f'{vname}_pair_var_dnll'] = pair_var_dnll
            row[f'{vname}_mae_deg'] = float(np.mean(np.abs(diff_deg)))
            row[f'{vname}_pair_var_deg'] = pair_var_deg
            per_variant.append(dict(
                k=int(k),
                variant=vname,
                perturb_frac=float(frac),
                tokens_replaced=max(1, int(round(frac * int(k)))),
                mae_dnll=float(np.mean(np.abs(diff_dnll))),
                rmse_dnll=float(np.sqrt(np.mean(diff_dnll ** 2))),
                pair_var_dnll=pair_var_dnll,
                ratio_dnll_vs_within=float(pair_var_dnll / w_dnll) if w_dnll > 0 else float('nan'),
                mae_deg=float(np.mean(np.abs(diff_deg))),
                rmse_deg=float(np.sqrt(np.mean(diff_deg ** 2))),
                pair_var_deg=pair_var_deg,
                ratio_deg_vs_within=float(pair_var_deg / w_deg) if w_deg > 0 else float('nan'),
            ))
        per_k.append(row)

    summary = dict(
        count=int(len(ref)),
        variants=[v[0] for v in PERTURBATIONS],
        repeats_per_variant=1,
        mean_sel_var_dnll=float(np.mean([r['sel_var_dnll'] for r in per_k])),
        mean_ratio_dnll_vs_full=float(np.nanmean([r['ratio_dnll_vs_full'] for r in per_k])),
        mean_sel_var_deg=float(np.mean([r['sel_var_deg'] for r in per_k])),
        mean_ratio_deg_vs_full=float(np.nanmean([r['ratio_deg_vs_full'] for r in per_k])),
    )
    return dict(summary=summary, per_k=per_k, per_variant=per_variant)


def _encode_prompts(records, model_dir):
    from transformers import AutoTokenizer
    from internvl_benchmark.config import IMAGE_TOKEN_ID
    from internvl_benchmark.inputs import conversation_factory, render_prompt

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True,
                                              use_fast=False, local_files_only=True)
    factory = conversation_factory(model_dir)
    prepared = []
    for rec in records:
        prompt = render_prompt(rec['question'], factory)
        ids = tokenizer(prompt, add_special_tokens=True, truncation=False)['input_ids']
        positions = np.flatnonzero(np.asarray(ids) == IMAGE_TOKEN_ID).astype(np.int32)
        if len(positions) != TOKENS or positions[-1] == len(ids) - 1:
            raise ValueError(f'Invalid visual token layout for QA index {rec["index"]}')
        prepared.append(dict(input_ids=np.asarray(ids, dtype=np.int32), image_positions=positions, answer_len=0))
    return prepared, tokenizer


def _load_features(records, reader):
    by_key, features = {}, []
    for rec in records:
        key = rec['frame_key']
        if key not in by_key:
            by_key[key] = np.array(reader[reader.index[key]], copy=True)
        features.append(by_key[key])
    return features


ALPHA07_DATASET = 'alpha07-router-cache-layer17'


def find_target_npy(explicit='', policy=None, root=Path('/kaggle/input')):
    """Locate merged Layer-17 targets.npy (auto-discovers alpha07-router-cache-layer17/target_last_layer17)."""
    import json

    if explicit:
        loc = Path(explicit)
        if loc.is_file() and loc.name == 'targets.npy':
            return loc
        if (loc / 'targets.npy').is_file():
            return loc / 'targets.npy'
        search = loc
    else:
        search = Path(root)
    if not search.exists():
        return None
    candidates = []
    for f in search.rglob('targets.npy'):
        manifest = f.with_name('manifest.json')
        if manifest.exists():
            meta = json.loads(manifest.read_text(encoding='utf-8'))
            spec = meta.get('policy', {})
            if 'shard_id' in spec or spec.get('layers') != [TARGET_LAYER]:
                continue
            if policy is not None:
                if policy.get('subset_id') and spec.get('subset_id') != policy['subset_id']:
                    continue
                if policy.get('target_schema') and spec.get('schema') != policy['target_schema']:
                    continue
            sha_mismatch = bool(policy and policy.get('targets_sha256')
                                and meta.get('targets_sha256') != policy['targets_sha256'])
            priority = (ALPHA07_DATASET not in f.parts, sha_mismatch)
            candidates.append((priority, f))
        elif explicit:
            candidates.append(((True, True), f))
    if not candidates:
        return None
    best = min(priority for priority, _ in candidates)
    matches = [f for priority, f in candidates if priority == best]
    return sorted(matches)[0]


def _compute_or_load_attention(model, sub_records, prepared, reader, subset_indices, root, *,
                               target_input='', policy=None, batch_size=8):
    import torch
    from internvl_benchmark.adapter import fuse_and_compact
    from internvl_analysis.collector import collect_prompt_attention

    cached_path = root / 'subset_attention.npy'
    if cached_path.exists():
        arr = np.load(cached_path, allow_pickle=False)
        if arr.shape == (len(sub_records), TOKENS):
            return arr

    tfile = find_target_npy(target_input, policy=policy)
    if tfile is not None and tfile.is_file():
        full_arr = np.load(tfile, mmap_mode='r', allow_pickle=False)
        if full_arr.shape[1] == TOKENS and int(np.max(subset_indices)) < full_arr.shape[0]:
            arr = np.array(full_arr[subset_indices], dtype=np.float32, copy=True)
            np.save(cached_path, arr)
            print(f'Loaded Layer-17 attention for {len(arr)} QAs from {tfile}', flush=True)
            return arr

    print(f'Computing Layer-17 attention on-the-fly for {len(sub_records)} QAs...', flush=True)
    arr = np.empty((len(sub_records), TOKENS), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(sub_records), batch_size):
            end = min(start + batch_size, len(sub_records))
            batch = prepared[start:end]
            feats = _load_features(sub_records[start:end], reader)
            inputs = fuse_and_compact(model, batch, feats, topk=False)
            width = inputs['input_ids'].shape[1]
            inputs['image_positions'] = [(r['image_positions'] + width - len(r['input_ids'])).tolist() for r in batch]
            values = collect_prompt_attention(model, inputs, layer_ids=[TARGET_LAYER])
            arr[start:end] = values[:, 0].numpy()
            if (end % 128 == 0) or end == len(sub_records):
                print(f'  attention {end}/{len(sub_records)}', flush=True)
    np.save(cached_path, arr)
    return arr


def _compute_or_load_answers(model, tokenizer, sub_records, prepared, reader, subset_indices, root, *,
                             predictions_input='', batch_size=4):
    import torch
    from internvl_benchmark.store import atomic_json, atomic_jsonl, identity, read_json, read_jsonl
    from internvl_sum24.benchmark import generate_batch

    out_path = root / 'subset_answers.jsonl'
    if out_path.exists():
        rows = read_jsonl(out_path)
        if len(rows) == len(sub_records):
            return rows

    if predictions_input:
        pfile = Path(predictions_input)
        if pfile.is_dir():
            pfile = pfile / 'predictions.jsonl'
        if pfile.is_file():
            all_preds = read_jsonl(pfile)
            if int(np.max(subset_indices)) < len(all_preds):
                rows = [all_preds[int(i)] for i in subset_indices]
                atomic_jsonl(out_path, rows)
                print(f'Loaded fixed generated answers for {len(rows)} QAs from {pfile}', flush=True)
                return rows

    print(f'Generating full-token answers for {len(sub_records)} QAs...', flush=True)
    chunks_dir = root / 'gen_chunks'
    chunks_dir.mkdir(exist_ok=True)
    rows = []
    with torch.inference_mode():
        for start in range(0, len(sub_records), batch_size):
            end = min(start + batch_size, len(sub_records))
            cpath = chunks_dir / f'{start:06d}.json'
            if cpath.exists():
                vals = read_json(cpath)['rows']
            else:
                batch = prepared[start:end]
                feats = _load_features(sub_records[start:end], reader)
                generated = generate_batch(model, tokenizer, batch, feats, name='base')
                vals = [dict(g, orig_index=int(sub_records[start + j]['index']))
                        for j, g in enumerate(generated)]
                atomic_json(cpath, dict(rows=vals, sha256=identity(vals)))
            rows.extend(vals)
            if (end % 100 == 0) or end == len(sub_records):
                print(f'  generated {end}/{len(sub_records)}', flush=True)
    atomic_jsonl(out_path, rows)
    return rows


def _attach_answers(prepared, answers, eos_id):
    out = []
    for row, ans in zip(prepared, answers, strict=True):
        tokens = list(ans['generated_ids'])
        if tokens and tokens[-1] == eos_id:
            tokens = tokens[:-1]
        tokens = tokens or [eos_id]
        ids = np.concatenate((row['input_ids'], np.asarray(tokens, dtype=np.int32)))
        if len(ids) > 4096:
            raise ValueError('Generated answer exceeds 4096 context limit')
        out.append(dict(row, input_ids=ids, answer_len=len(tokens)))
    return out


def _nll_batch(model, inputs, batch):
    import torch
    from internvl_analysis.collector import score_fixed_answer
    ids = inputs['input_ids']
    labels = torch.full_like(ids, -100)
    for i, row in enumerate(batch):
        n = row['answer_len']
        labels[i, -n:] = ids[i, -n:]
    return -score_fixed_answer(model, inputs, labels, chunk_size=64).numpy()


def run_stability_experiment(records, templates, cache_receipt, merged_model_dir, output_dir, *,
                             n=1000, seed=42, chunk_rows=64, target_input='', predictions_input='',
                             policy=None, batch_sizes=None, device='cuda:0'):
    """Run Experiment 4 end-to-end on GPU with chunk-level resumability."""
    import torch
    from internvl_analysis.checkpoint import load_merged
    from internvl_benchmark.adapter import fuse_and_compact
    from internvl_benchmark.cache import CacheReader
    from internvl_benchmark.store import atomic_json, identity, read_json
    from internvl_topk_benchmark.config import GENERATION

    root = Path(output_dir) / 'exp4_stability'
    root.mkdir(parents=True, exist_ok=True)
    batch_sizes = dict(DEFAULT_BATCH_SIZES if batch_sizes is None else batch_sizes)
    subset_indices = select_stability_subset(templates, n=n, seed=seed)
    sub_records = [records[int(i)] for i in subset_indices]
    full_delta = np.stack([r['nll'] - r['ref'] for r in records])

    spec = dict(n=int(len(subset_indices)), seed=int(seed),
                subset_sha=identity(subset_indices.tolist()),
                perturbations=[list(p) for p in PERTURBATIONS],
                k_values=list(K_VALUES))
    result_path = root / 'stability_arrays.npz'
    summary_path = root / 'stability_summary.json'
    if result_path.exists() and summary_path.exists():
        saved_meta = read_json(root / 'spec.json')
        if saved_meta == spec:
            print('Reusing completed Experiment 4 stability results.', flush=True)
            return read_json(summary_path)

    atomic_json(root / 'spec.json', spec)
    np.save(root / 'subset_indices.npy', subset_indices)

    reader = CacheReader(cache_receipt)
    prepared, tokenizer = _encode_prompts(sub_records, merged_model_dir)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_merged(str(merged_model_dir), device).eval()
    model.model.config.output_hidden_states = False

    attn = _compute_or_load_attention(
        model, sub_records, prepared, reader, subset_indices, root, target_input=target_input, policy=policy
    )
    answers = _compute_or_load_answers(
        model, tokenizer, sub_records, prepared, reader, subset_indices, root, predictions_input=predictions_input
    )
    scored_prepared = _attach_answers(prepared, answers, GENERATION['eos_token_id'])

    chunks_dir = root / 'nll_chunks'
    chunks_dir.mkdir(exist_ok=True)
    nll_ref = np.empty(len(sub_records), dtype=np.float32)
    nll_variants = np.empty((len(sub_records), len(PERTURBATIONS), len(K_VALUES)), dtype=np.float32)

    with torch.inference_mode():
        for start in range(0, len(sub_records), chunk_rows):
            end = min(start + chunk_rows, len(sub_records))
            cpath = chunks_dir / f'{start:06d}.json'
            if cpath.exists():
                saved = read_json(cpath)
                nll_ref[start:end] = np.asarray(saved['ref'], dtype=np.float32)
                nll_variants[start:end] = np.asarray(saved['variants'], dtype=np.float32)
                continue

            chunk_recs = sub_records[start:end]
            chunk_prep = scored_prepared[start:end]
            chunk_feats = _load_features(chunk_recs, reader)
            m = end - start
            c_ref = np.empty(m, dtype=np.float32)
            c_var = np.empty((m, len(PERTURBATIONS), len(K_VALUES)), dtype=np.float32)

            # Score full reference (1536 tokens)
            bs_ref = batch_sizes['ref']
            for b0 in range(0, m, bs_ref):
                b1 = min(b0 + bs_ref, m)
                fused = fuse_and_compact(model, chunk_prep[b0:b1], chunk_feats[b0:b1], topk=False)
                c_ref[b0:b1] = _nll_batch(model, fused, chunk_prep[b0:b1])

            # Score each (variant, K) with deterministic per-(qa, variant, K) RNG
            for vi, (_, frac) in enumerate(PERTURBATIONS):
                for ki, k in enumerate(K_VALUES):
                    bs = batch_sizes[int(k)]
                    selections = []
                    for local_i in range(m):
                        global_i = int(subset_indices[start + local_i])
                        rng = np.random.default_rng(seed * 1_000_003 + global_i * 101 + vi * 17 + ki)
                        selections.append(perturb_topk(attn[start + local_i], k, frac, rng))
                    for b0 in range(0, m, bs):
                        b1 = min(b0 + bs, m)
                        batch = [dict(chunk_prep[j], selection=selections[j]) for j in range(b0, b1)]
                        fused = fuse_and_compact(model, batch, chunk_feats[b0:b1], topk=True)
                        c_var[b0:b1, vi, ki] = _nll_batch(model, fused, batch)

            if not np.isfinite(c_ref).all() or not np.isfinite(c_var).all():
                raise ValueError('Non-finite NLL encountered in Experiment 4')
            nll_ref[start:end] = c_ref
            nll_variants[start:end] = c_var
            atomic_json(cpath, dict(ref=c_ref.tolist(), variants=c_var.tolist()))
            print(f'  stability NLL chunk {end}/{len(sub_records)}', flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    np.savez(result_path, subset_indices=subset_indices, nll_ref=nll_ref, nll_variants=nll_variants)
    report = summarize_stability(nll_ref, nll_variants, subset_indices, full_delta, templates)
    atomic_json(summary_path, report)
    return report
