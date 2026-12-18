"""CPU-only runner: 24-layer Local x Global teacher-layer probe on cached attention / prior / projected features.

No LLM, no torch, no GPU. Reads three existing read-only artifacts:
  * `attention.npy`  (N, 24, 1536)  last-query P per layer (prompt export, found with `find_export`/`open_export`)
  * `prior_q.npy`    (N, 24, 1536)  PriorTR prior Q per layer (`find_priortr_prior_q`)
  * `projected.npy`  (F, 6, 256, 2048) frozen projector features (`find_cache` + `validate_analysis_cache`)
and optionally a reference-question attention `ref_attention.npy` (F, 24, 1536) for `JS(P || P_ref)`.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
import tempfile

import numpy as np

from .metrics import (
    COORD_RE,
    GLOBAL_NAMES,
    compute_frame_global_scores,
    compute_local_divergences,
    fuse_scores,
    global_curve,
    histogram_24_layers,
)

SCHEMA = 'internvl-lg-probe-v1'
LAYERS = 24
VISUAL = 1536
GLOBAL_LABELS = {'g1_norm': 'G1a', 'g1_outlier': 'G1b', 'g2_pca': 'G2'}
LOCAL_LABELS = {
    'kl_pq': 'KL(P||Q)',
    'js_pq': 'JS(P||Q)',
    'js_pref': 'JS(P||P_ref)',
}


def variant_names(has_ref: bool) -> list[str]:
    """Pure-local variants first, then Dual `local_x_global` variants."""
    locals_ = ['kl_pq', 'js_pq'] + (['js_pref'] if has_ref else [])
    return [f'local_{lc}' for lc in locals_] + [f'{lc}_x_{g}' for lc in locals_ for g in GLOBAL_NAMES]


def variant_title(name: str) -> str:
    if name.startswith('local_'):
        return f'Pure Local {LOCAL_LABELS[name[len("local_"):]]}'
    lc, g = name.split('_x_')
    return f'Dual {LOCAL_LABELS[lc]} x {GLOBAL_LABELS[g]} ({g})'


def new_frame_global_table(max_frame_id: int, visual: int = VISUAL) -> dict[str, np.ndarray]:
    """Zero table `{name: (max_frame_id + 1, V)}`; row = frame id (feature_index)."""
    return {n: np.zeros((int(max_frame_id) + 1, int(visual)), dtype=np.float32) for n in GLOBAL_NAMES}


def compute_lg_probe(
    attention,
    prior_q,
    frame_indices: np.ndarray,
    frame_globals: dict[str, np.ndarray],
    is_coord: np.ndarray,
    *,
    ref_attention: np.ndarray | None = None,
    ref_slots: np.ndarray | None = None,
    chunk_size: int = 1024,
    progress: bool = False,
) -> dict:
    """Stream (N, L, V) `attention`/`prior_q` in `chunk_size` rows; return curves, l* per variant, histograms.

    `frame_globals[name]` is indexed by frame id (row = feature_index). `ref_attention` is (F_ref, L, V)
    indexed by `ref_slots[i]` (sample -> reference slot).
    """
    if int(chunk_size) < 1:
        raise ValueError(f'chunk_size must be >= 1, got {chunk_size}')
    n, layers, visual = attention.shape
    if tuple(prior_q.shape) != (n, layers, visual):
        raise ValueError(f'prior_q shape {tuple(prior_q.shape)} != attention shape {(n, layers, visual)}')
    fidx = np.asarray(frame_indices, dtype=np.int64)
    ic = np.asarray(is_coord, dtype=bool)
    if fidx.shape != (n,) or ic.shape != (n,):
        raise ValueError(f'frame_indices/is_coord must have shape ({n},), got {fidx.shape} and {ic.shape}')
    if set(frame_globals) != set(GLOBAL_NAMES):
        raise ValueError(f'frame_globals must have keys {GLOBAL_NAMES}, got {sorted(frame_globals)}')
    num_ids = frame_globals[GLOBAL_NAMES[0]].shape[0]
    if n and (fidx.min() < 0 or fidx.max() >= num_ids):
        raise ValueError(f'frame index outside [0, {num_ids - 1}]')
    has_ref = ref_attention is not None
    if has_ref:
        if ref_slots is None:
            raise ValueError('ref_slots is required with ref_attention')
        ref_slots = np.asarray(ref_slots, dtype=np.int64)
        if ref_slots.shape != (n,) or ref_attention.shape[1:] != (layers, visual):
            raise ValueError('ref_attention/ref_slots geometry mismatch')
        if n and (ref_slots.min() < 0 or ref_slots.max() >= ref_attention.shape[0]):
            raise ValueError('ref_slots outside reference frames')

    curve_names = ['kl_pq', 'js_pq'] + (['js_pref'] if has_ref else []) + list(GLOBAL_NAMES)
    curves = {c: np.empty((n, layers), dtype=np.float32) for c in curve_names}

    starts = range(0, n, int(chunk_size))
    if progress:
        from tqdm.auto import tqdm

        starts = tqdm(starts, desc='LG probe', unit='chunk', total=(n + int(chunk_size) - 1) // int(chunk_size))
    for s in starts:
        e = min(s + int(chunk_size), n)
        p = np.asarray(attention[s:e], dtype=np.float32)
        q = np.asarray(prior_q[s:e], dtype=np.float32)
        if not (np.isfinite(p).all() and np.isfinite(q).all()):
            raise ValueError(f'Non-finite attention/prior values in rows [{s}, {e})')
        if (p < 0).any() or (q < 0).any():
            raise ValueError(f'Negative attention/prior values in rows [{s}, {e})')
        kl, js = compute_local_divergences(p, q)
        curves['kl_pq'][s:e] = kl
        curves['js_pq'][s:e] = js
        if has_ref:
            ref = np.asarray(ref_attention[ref_slots[s:e]], dtype=np.float32)
            curves['js_pref'][s:e] = compute_local_divergences(p, ref)[1]
        for g in GLOBAL_NAMES:
            curves[g][s:e] = global_curve(p, frame_globals[g][fidx[s:e]])
        del p, q

    l_star: dict[str, np.ndarray] = {}
    fused_mean: dict[str, np.ndarray] = {}
    for name in variant_names(has_ref):
        if name.startswith('local_'):
            l_star[name] = np.argmax(curves[name[len('local_'):]], axis=1).astype(np.int64)
        else:
            lc, g = name.split('_x_')
            fused = fuse_scores(curves[lc], curves[g])
            l_star[name] = np.argmax(fused, axis=1).astype(np.int64)
            fused_mean[name] = fused.mean(axis=0)
    histograms = {name: histogram_24_layers(ls, ic, num_layers=layers) for name, ls in l_star.items()}
    flat_global = {
        g: int((curves[g].max(axis=1) - curves[g].min(axis=1) <= 1e-10).sum()) for g in GLOBAL_NAMES
    }
    return dict(
        curves=curves,
        l_star=l_star,
        histograms=histograms,
        fused_mean=fused_mean,
        mean_curves={c: arr.mean(axis=0, dtype=np.float64) for c, arr in curves.items()},
        flat_global_samples=flat_global,
        has_ref=has_ref,
    )


def format_mean_curves_table(mean_curves: dict[str, np.ndarray], fused_mean: dict[str, np.ndarray]) -> str:
    names = list(mean_curves) + [f'fused:{k}' for k in fused_mean]
    cols = {**mean_curves, **{f'fused:{k}': v for k, v in fused_mean.items()}}
    width = max(12, *(len(n) + 1 for n in names))
    lines = ['layer ' + ''.join(f'{n:>{width}}' for n in names)]
    for l in range(len(next(iter(cols.values())))):
        lines.append(f'{l:>5} ' + ''.join(f'{float(cols[n][l]):>{width}.5g}' for n in names))
    return '\n'.join(lines)


def format_histogram_table(name: str, hist: dict) -> str:
    layers = hist['layers']
    top = max(layers, key=lambda l: layers[l]['all'])
    head = (
        f'=== {variant_title(name)} [{name}] | N={hist["count"]} '
        f'(WITH_COORDS={hist["count_with_coords"]}, NO_CAM_TAG={hist["count_no_cam_tag"]}) | '
        f'mean l*={hist["mean_l_star"]} median={hist["median_l_star"]} | '
        f'WITH_COORDS mean={hist["with_coords_mean_l_star"]} median={hist["with_coords_median_l_star"]} | '
        f'NO_CAM_TAG mean={hist["no_cam_tag_mean_l_star"]} median={hist["no_cam_tag_median_l_star"]} ==='
    )
    lines = [head, f'{"layer":>5} {"ALL":>7} {"ALL%":>7} {"WITH_COORDS":>12} {"WC%":>7} {"NO_CAM_TAG":>11} {"NC%":>7}']
    for l, r in layers.items():
        mark = '  <-- mode' if l == top else ''
        lines.append(
            f'{l:>5} {r["all"]:>7} {r["pct"]:>7.2f} {r["with_coords"]:>12} {r["with_coords_pct"]:>7.2f} '
            f'{r["no_cam_tag"]:>11} {r["no_cam_tag_pct"]:>7.2f}{mark}'
        )
    return '\n'.join(lines)


def format_overview_table(histograms: dict[str, dict]) -> str:
    """One row per variant: mean/median l*, modal layer, and share at layers 16 / 17 (reporting columns only)."""
    lines = [f'{"variant":<34}{"mean":>8}{"median":>8}{"mode":>6}{"mode%":>8}{"L16%":>8}{"L17%":>8}']
    for name, h in histograms.items():
        layers = h['layers']
        top = max(layers, key=lambda l: layers[l]['all'])
        lines.append(
            f'{name:<34}{h["mean_l_star"]:>8.2f}{h["median_l_star"]:>8.1f}{top:>6}{layers[top]["pct"]:>8.2f}'
            f'{layers[16]["pct"]:>8.2f}{layers[17]["pct"]:>8.2f}'
        )
    return '\n'.join(lines)


def _atomic_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _find_ref_attention(path: str) -> Path:
    p = Path(path)
    if p.is_file():
        return p.resolve()
    direct = p / 'ref_attention.npy'
    if direct.is_file():
        return direct.resolve()
    matches = sorted(p.rglob('ref_attention.npy')) if p.exists() else []
    if len(matches) != 1:
        raise FileNotFoundError(f'Expected exactly 1 ref_attention.npy under {p}, found {len(matches)}')
    return matches[0].resolve()


def _load_prior_q(prior_q_path: Path, manifest: dict, n: int) -> np.ndarray:
    arr = np.load(prior_q_path, mmap_mode='r', allow_pickle=False)
    if arr.shape != (n, LAYERS, VISUAL):
        layers = manifest.get('metadata', {}).get('measurement', {}).get('layers', [])
        raise ValueError(
            f'prior_q.npy shape {arr.shape} != {(n, LAYERS, VISUAL)} (manifest layers={layers}); '
            'the probe needs all 24 layers'
        )
    return arr


def write_outputs(root: Path, result: dict, meta: dict) -> tuple[Path, Path]:
    from internvl_benchmark.store import atomic_json

    root = Path(root)
    mean_curves = result['mean_curves']
    summary = dict(
        schema=SCHEMA,
        **meta,
        flat_global_samples=result['flat_global_samples'],
        mean_curves={c: [float(x) for x in v] for c, v in mean_curves.items()},
        fused_mean_curves={k: [float(x) for x in v] for k, v in result['fused_mean'].items()},
        histograms={k: {**h, 'layers': {str(l): r for l, r in h['layers'].items()}} for k, h in result['histograms'].items()},
    )
    summary_path = root / 'lg_probe_summary.json'
    atomic_json(summary_path, summary)

    names = list(mean_curves) + [f'fused:{k}' for k in result['fused_mean']]
    cols = {**mean_curves, **{f'fused:{k}': v for k, v in result['fused_mean'].items()}}
    hist_names = list(result['histograms'])
    header = ['layer'] + [f'mean_{n}' for n in names] + [f'hist_all_{h}' for h in hist_names]
    rows = []
    for l in range(LAYERS):
        rows.append(
            [l]
            + [repr(float(cols[n][l])) for n in names]
            + [result['histograms'][h]['layers'][l]['all'] for h in hist_names]
        )
    csv_path = root / 'lg_probe_curves.csv'
    _atomic_csv(csv_path, header, rows)
    return summary_path, csv_path


def run_lg_probe(
    output,
    *,
    priortr_export_input: str = '',
    attention_input: str = '',
    projected_cache_input: str = '',
    ref_attention_input: str = '',
    outlier_z: float = 2.0,
    pca_iters: int = 10,
    chunk_size: int = 1024,
    verbose: bool = True,
) -> dict:
    """Run the CPU-only Local x Global layer probe and write `lg_probe_summary.json` + `lg_probe_curves.csv`."""
    from internvl_analysis.cache import cache_identity, validate_analysis_cache
    from internvl_analysis.runtime import find_cache
    from internvl_benchmark.cache import CacheReader
    from internvl_bias_swap.runtime import find_priortr_prior_q
    from internvl_topk_benchmark.data import find_export, open_export

    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    log = print if verbose else (lambda *a, **k: None)

    reader = open_export(find_export(attention_input))
    measurement = reader.metadata['measurement']
    n = int(reader.array.shape[0])
    if tuple(reader.array.shape) != (n, LAYERS, VISUAL):
        raise ValueError(f'Unexpected attention.npy shape {reader.array.shape}')
    cache = validate_analysis_cache(find_cache(projected_cache_input), model_identity=measurement['model']['base'])
    if cache_identity(cache) != measurement['cache']:
        raise ValueError('Cache identity differs from prompt attention export')

    prior_q_path, manifest = find_priortr_prior_q(priortr_export_input)
    if manifest:
        pm = manifest.get('metadata', {}).get('measurement', {})
        if pm.get('prior_anchor') not in (None, 'img_end+1_newline'):
            raise ValueError(f"Unexpected prior_anchor in PriorTR export: {pm.get('prior_anchor')}")
        if pm.get('prepared') and pm['prepared'] != measurement['prepared']:
            raise ValueError('PriorTR export prepared test_sha256 differs from attention export')
        if pm.get('cache') and pm['cache'] != measurement['cache']:
            raise ValueError('PriorTR export cache identity differs from attention export')
    prior_q = _load_prior_q(prior_q_path, manifest, n)

    # frame ids + questions come straight from the export's own rows: no LLM / tokenizer needed.
    samples = reader.samples
    if len(samples) != n:
        raise ValueError(f'samples={len(samples)} != attention rows={n}')
    frame_indices = np.array([int(r['feature_index']) for r in samples], dtype=np.int64)
    is_coord = np.array([bool(COORD_RE.search(r.get('question') or '')) for r in samples], dtype=bool)
    unique_frames = sorted({int(f) for f in frame_indices.tolist()})
    if unique_frames[0] < 0 or unique_frames[-1] >= int(cache['manifest']['shape'][0]):
        raise ValueError('Sample feature_index outside projected cache frames')

    # Pre-LLM Global scores: exactly once per unique frame.
    from tqdm.auto import tqdm

    cache_reader = CacheReader(cache)
    frame_globals = new_frame_global_table(unique_frames[-1])
    for fid in tqdm(unique_frames, desc='Global scores / frame', unit='frame', disable=not verbose):
        raw = np.asarray(cache_reader[fid], dtype=np.float32)
        embeds = raw.reshape(-1, raw.shape[-1])
        if embeds.shape[0] != VISUAL:
            raise ValueError(f'Frame {fid} visual token count {embeds.shape[0]} != {VISUAL}')
        scores = compute_frame_global_scores(embeds, outlier_z=outlier_z, pca_iters=pca_iters)
        for k in GLOBAL_NAMES:
            frame_globals[k][fid] = scores[k]

    ref_attention = ref_slots = None
    if ref_attention_input and str(ref_attention_input).strip():
        ref_path = _find_ref_attention(ref_attention_input)
        ref_attention = np.load(ref_path, mmap_mode='r', allow_pickle=False)
        if ref_attention.shape != (len(unique_frames), LAYERS, VISUAL):
            raise ValueError(f'ref_attention shape {ref_attention.shape} != {(len(unique_frames), LAYERS, VISUAL)}')
        slot_of = {f: i for i, f in enumerate(unique_frames)}
        ref_slots = np.array([slot_of[int(f)] for f in frame_indices.tolist()], dtype=np.int64)

    result = compute_lg_probe(
        reader.array,
        prior_q,
        frame_indices,
        frame_globals,
        is_coord,
        ref_attention=ref_attention,
        ref_slots=ref_slots,
        chunk_size=chunk_size,
        progress=verbose,
    )

    norm_mean = {g: round(float(frame_globals[g][unique_frames].mean()), 6) for g in GLOBAL_NAMES}
    meta = dict(
        count=n,
        count_with_coords=int(is_coord.sum()),
        count_no_cam_tag=int((~is_coord).sum()),
        unique_frames=len(unique_frames),
        chunk_size=int(chunk_size),
        outlier_z=float(outlier_z),
        pca_iters=int(pca_iters),
        has_ref=bool(result['has_ref']),
        prior_q_path=str(prior_q_path),
        frame_global_means=norm_mean,
        formulas=dict(
            local='kl_pq=KL(P_hat||Q_hat), js_pq=JS(P_hat||Q_hat), js_pref=JS(P_hat||P_ref_hat)',
            global_='sum_i P_hat_i^(l) * g_i with g1_norm=||v_i||, g1_outlier=1[||v_i||>mean+z*std], g2_pca=|(v_i-mean).u1|',
            fusion='l* = argmax_l minmax_l(local) * minmax_l(global), per sample, parameter free',
        ),
    )
    summary_path, csv_path = write_outputs(root, result, meta)

    if verbose:
        print(f'[lg_probe] N={n} frames={len(unique_frames)} WITH_COORDS={meta["count_with_coords"]} NO_CAM_TAG={meta["count_no_cam_tag"]}')
        print('\n=== 24-LAYER MEAN CURVES (per-layer mean over samples) ===')
        print(format_mean_curves_table(result['mean_curves'], result['fused_mean']))
        print('\n=== l* OVERVIEW ===')
        print(format_overview_table(result['histograms']))
        for name, hist in result['histograms'].items():
            print('\n' + format_histogram_table(name, hist))
        print(f'\n[lg_probe] saved {summary_path} and {csv_path}')
    return dict(summary_path=str(summary_path), csv_path=str(csv_path), result=result, meta=meta)
