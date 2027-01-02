"""Measurements on the saved data before running the AgilePruner rule (agile.py) with the LLM. CPU, numpy + torch + matplotlib.

  python -m drivelmm_o1_select.agile_report --attn DIR --cache DIR [--out results/agile]

--attn: attn_mean_q.npy, ref_attention_mean.npy, ref_meta_mean.json, run.json (scores: QCTS on the question mean).
--cache: folder with the Part A feature cache (manifest.json, features.f16) in it or below it.
Writes <out>/agile_report/{summary.json, per_frame.npz, per_question.npz, figures/*.png} and <out>/agile_report.zip.
Nothing here loads a model, and nothing picks a method: the numbers are for reading.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from drivelmm_o1.data import CAMERAS, load_samples
from drivelmm_o1.sources import locate_cache
from drivelmm_o1.vision_cache.cache import FeatureStore

from . import agile, scores

KEEP = 76
PER_CAMERA, GRID = 256, 16
LONG = 3.0                      # a token is "long" when its norm is above LONG x the median norm of its frame
ENOUGH = 0.95                   # T: largest cap at which this share of the questions gets KEEP tokens without the fill
CAP_GRID = tuple(round(0.05 * i, 2) for i in range(1, 21))
PAPER_SLOPE, PAPER_CAP = 0.01, 0.25
SLOPES = ('paper', 'spread')    # paper: 0.01 per rank; spread: cap / KEEP per rank (the cap is reached at rank KEEP)
ERANK_EVERY = 5                 # erank of the kept set: every 5th question (one eigendecomposition per question and setting)
BOOTSTRAP = 2000
QUANTILES = (0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1)
HITS = Path(__file__).resolve().parent / 'data' / 'mcq_hits_76.npz'
HIT_RUNS = ('div_76', 'qcts_mean_q_76')
FINISHED_LAYERS = {11: 1527, 12: 2530}      # qcts_mean_q_76 run on the full split: questions per chosen layer


def slope_of(name, cap):
    return PAPER_SLOPE if name == 'paper' else cap / KEEP


def describe(values):
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    return dict(n=len(v), mean=float(v.mean()), std=float(v.std()), std_over_mean=float(v.std() / v.mean()) if v.mean() else None,
                quantiles={str(q): float(x) for q, x in zip(QUANTILES, np.quantile(v, QUANTILES))})


def _correlation(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and a.std() and b.std() else None


# ---------------------------------------------------------------------------------------------------------------- inputs

def load_scores(attn_dir, samples, layers, visual):
    """(layer, scores [questions, visual]) of QCTS on the question mean, for all samples."""
    attn_dir = Path(attn_dir)
    digest = hashlib.sha256('\n'.join(s['id'] for s in samples).encode('utf-8')).hexdigest()
    if json.loads((attn_dir / 'run.json').read_text(encoding='utf-8')).get('ids_sha256') != digest:
        raise ValueError(f'{attn_dir}: run.json belongs to another question set or order')
    meta = json.loads((attn_dir / 'ref_meta_mean.json').read_text(encoding='utf-8'))
    slot = {frame: i for i, frame in enumerate(meta['frames'])}
    attention = scores.load_attention(attn_dir / 'attn_mean_q.npy', layers=layers, visual=visual)
    if len(attention) != len(samples):
        raise ValueError(f'the export has {len(attention)} rows for {len(samples)} questions')
    reference = scores.load_attention(attn_dir / 'ref_attention_mean.npy', layers=layers, visual=visual)
    layer, values, _ = scores.qcts(attention, reference, [slot[s['frame']] for s in samples])
    return layer, values


# ---------------------------------------------------------------------------------------------------------------- pass 1: frames

def frame_pass(store, frames, by_frame, order, log):
    """Per frame: token norms, erank (three ways, and per-question numbers about redundancy) and how many tokens every cap keeps."""
    tokens = order.shape[1]
    rows = len(order)
    per = {k: np.full(len(frames), np.nan) for k in ('norm_median', 'norm_p99', 'norm_max', 'long_tokens', 'erank', 'erank_raw',
                                                     'erank_no_long')}
    found = {s: np.zeros((len(CAP_GRID), rows), dtype=np.int16) for s in SLOPES}
    question = dict(long_in_top=np.zeros(rows), nn_same=np.full(rows, np.nan), nn_other=np.full(rows, np.nan), nn_any=np.zeros(rows),
                    nn_random=np.zeros(rows))
    rng = np.random.default_rng(0)
    for f, frame in enumerate(frames):
        x = torch.from_numpy(np.array(store.get(frame))).float()
        if len(x) != tokens:
            raise ValueError(f'the feature cache has {len(x)} visual tokens per frame, expected {tokens}')
        norm = x.norm(dim=-1).numpy()
        long = norm > LONG * np.median(norm)
        per['norm_median'][f], per['norm_p99'][f], per['norm_max'][f] = np.median(norm), np.quantile(norm, 0.99), norm.max()
        per['long_tokens'][f] = long.sum()
        per['erank'][f] = agile.effective_rank(x)
        per['erank_raw'][f] = agile.effective_rank(x, centre=False)
        per['erank_no_long'][f] = agile.effective_rank(x[torch.from_numpy(~long)]) if long.any() else per['erank'][f]
        dist = agile.distances(x)
        camera = np.arange(tokens) // (tokens // len(CAMERAS))
        for n in by_frame[frame]:
            top = order[n, :KEEP]
            question['long_in_top'][n] = long[top].sum()
            for name, ids in (('nn_any', top), ('nn_random', rng.choice(tokens, KEEP, replace=False))):
                d = dist[np.ix_(ids, ids)] + np.where(np.eye(KEEP, dtype=bool), np.inf, 0)
                question[name][n] = np.median(d.min(1))
                if name == 'nn_any':
                    same = camera[ids][:, None] == camera[ids][None]
                    for key, mask in (('nn_same', same), ('nn_other', ~same)):
                        nearest = np.where(mask, d, np.inf).min(1)
                        nearest = nearest[np.isfinite(nearest)]
                        if len(nearest):
                            question[key][n] = np.median(nearest)
            for s in SLOPES:
                for c, cap in enumerate(CAP_GRID):
                    found[s][c, n] = agile.select(order[n], dist, KEEP, slope_of(s, cap), cap)[1]
        if (f + 1) % 50 == 0 or f + 1 == len(frames):
            log(f'  pass 1: {f + 1}/{len(frames)} frames')
    return per, found, question


def choose_levels(found):
    """T per slope rule (version 'same') and the caps measured in pass 2: T/4, T/2, 3T/4, T and the paper's cap."""
    out = {}
    for s in SLOPES:
        share = (found[s] >= KEEP).mean(1)
        top = 0.0
        for cap, value in zip(CAP_GRID, share):
            if value < ENOUGH:
                break
            top = cap
        levels = sorted({round(top * q / 4, 4) for q in (1, 2, 3, 4)} | {PAPER_CAP}) if top else [PAPER_CAP]
        out[s] = dict(T=top, caps=levels, share_complete={str(c): float(v) for c, v in zip(CAP_GRID, share)},
                      at_grid_edge=bool(top == CAP_GRID[-1]))
    return out


# ---------------------------------------------------------------------------------------------------------------- pass 2: choices

def choice_pass(store, frames, by_frame, order, factor, levels, log):
    """{(slope rule, cap, variant): dict(ids [questions, KEEP], found [questions], erank_kept [questions])} + erank of the top tokens."""
    rows = len(order)
    keys = [(s, cap, v) for s in SLOPES for cap in levels[s]['caps'] for v in agile.VARIANTS]
    out = {k: dict(ids=np.zeros((rows, KEEP), dtype=np.uint16), found=np.zeros(rows, dtype=np.int16), erank_kept=np.full(rows, np.nan))
           for k in keys}
    erank_top = np.full(rows, np.nan)
    for f, frame in enumerate(frames):
        x = torch.from_numpy(np.array(store.get(frame))).float()
        dist = agile.distances(x)
        for n in by_frame[frame]:
            measure = n % ERANK_EVERY == 0
            if measure:
                erank_top[n] = agile.effective_rank(x[torch.from_numpy(order[n, :KEEP].copy())])
            seen = {}
            for key in keys:
                s, cap, variant = key
                ids, found = agile.select(order[n], dist, KEEP, slope_of(s, cap), cap, factor[variant][n])
                out[key]['ids'][n], out[key]['found'][n] = ids, found
                if measure:
                    signature = ids.tobytes()
                    if signature not in seen:
                        seen[signature] = agile.effective_rank(x[torch.from_numpy(ids.copy())])
                    out[key]['erank_kept'][n] = seen[signature]
        if (f + 1) % 50 == 0 or f + 1 == len(frames):
            log(f'  pass 2: {f + 1}/{len(frames)} frames')
    return out, erank_top


def choice_table(choices, order):
    """One row per (slope rule, cap, variant)."""
    rows, tokens = order.shape
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(1, tokens + 1), order.shape), 1)
    top = np.zeros((rows, tokens), dtype=bool)
    np.put_along_axis(top, order[:, :KEEP], True, 1)
    kept = {}
    for key, value in choices.items():
        mask = np.zeros((rows, tokens), dtype=bool)
        np.put_along_axis(mask, value['ids'].astype(np.int64), True, 1)
        kept[key] = mask
    table, per_question = [], {}
    for (s, cap, variant), value in choices.items():
        mask, same = kept[s, cap, variant], kept[s, cap, 'same']
        replaced = (mask & ~top).sum(1)
        differ = (mask & ~same).sum(1)
        incoming = np.where(mask & ~top, rank, 0).sum(1) / np.maximum(replaced, 1)
        cameras = mask.reshape(rows, len(CAMERAS), -1).sum(-1).mean(0)
        table.append(dict(slope=s, cap=cap, variant=variant, filled_share=float((value['found'] < KEEP).mean()),
                          replaced=describe(replaced), differs_from_same=describe(differ), share_identical_to_same=float((differ == 0).mean()),
                          incoming_rank=describe(incoming[replaced > 0]) if (replaced > 0).any() else None,
                          tokens_per_camera=[float(c) for c in cameras],
                          erank_kept=float(np.nanmean(value['erank_kept'])) if np.isfinite(value['erank_kept']).any() else None))
        name = f'{s}_{cap}_{variant}'
        per_question[f'ids_{name}'] = value['ids']
        per_question[f'replaced_{name}'] = replaced.astype(np.int16)
        per_question[f'found_{name}'] = value['found']
    return table, per_question


# ---------------------------------------------------------------------------------------------------------------- old results

def _interval(diff, scenes, rng):
    names, which = np.unique(scenes, return_inverse=True)
    total, count = np.bincount(which, weights=diff), np.bincount(which)
    draw = rng.integers(0, len(names), (BOOTSTRAP, len(names)))
    means = total[draw].sum(1) / count[draw].sum(1)
    return [float(np.quantile(means, q)) for q in (0.025, 0.975)]


def old_results(hits_path, samples, rows, signals):
    """`div_76` minus `qcts_mean_q_76` (points of accuracy) on the MCQ questions, by thirds of each signal and by question type.
    Intervals: bootstrap over scenes (questions of one scene are not independent)."""
    with np.load(hits_path) as data:
        ids, first, second = data['ids'].tolist(), data[HIT_RUNS[0]], data[HIT_RUNS[1]]
    position = {sample_id: i for i, sample_id in enumerate(ids)}
    chosen = np.array([k for k, n in enumerate(rows) if samples[n]['is_mcq']], dtype=int)
    hit = [position[samples[rows[k]]['id']] for k in chosen]
    a, b = first[hit].astype(float), second[hit].astype(float)
    diff = 100 * (a - b)
    scenes = np.array([samples[rows[k]]['frame'].split('_')[0] for k in chosen])
    qtype = np.array([samples[rows[k]]['qtype'] for k in chosen])
    rng = np.random.default_rng(0)

    def row(mask):
        if not mask.any():
            return None
        return dict(n=int(mask.sum()), acc={HIT_RUNS[0]: float(100 * a[mask].mean()), HIT_RUNS[1]: float(100 * b[mask].mean())},
                    diff=float(diff[mask].mean()), ci95=_interval(diff[mask], scenes[mask], rng))

    out = dict(meaning=f'{HIT_RUNS[0]} minus {HIT_RUNS[1]}, accuracy points on MCQ questions', all=row(np.ones(len(diff), bool)))
    for name, values in signals.items():
        v = values[chosen]
        edges = np.quantile(v, [1 / 3, 2 / 3])
        group = np.searchsorted(edges, v, side='right')
        out[name] = dict(edges=edges.tolist(), thirds=[row(group == g) for g in range(3)],
                         by_qtype={str(t): [row((group == g) & (qtype == t)) for g in range(3)] for t in sorted(set(qtype.tolist()))})
    return out


# ---------------------------------------------------------------------------------------------------------------- figures

def _pyplot():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    return plt


def _grid(ax, ids, title):
    canvas = np.zeros((2 * GRID, 3 * GRID))
    for token in ids:
        camera, cell = divmod(int(token), PER_CAMERA)
        canvas[camera // 3 * GRID + cell // GRID, camera % 3 * GRID + cell % GRID] = 1
    ax.imshow(canvas, cmap='Greys', vmin=0, vmax=1, interpolation='nearest')
    for x in (GRID, 2 * GRID):
        ax.axvline(x - 0.5, color='tab:red', lw=0.8)
    ax.axhline(GRID - 0.5, color='tab:red', lw=0.8)
    for camera, name in enumerate(CAMERAS):
        ax.text(camera % 3 * GRID, camera // 3 * GRID + 1, name.replace('CAM_', ''), fontsize=6, color='tab:blue')
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def figures(folder, per_frame, signals, values, order, table, old, question, choices, levels, samples, rows):
    plt = _pyplot()
    folder.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(folder / f'{name}.png', dpi=140, facecolor='white')
        plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (name, v) in zip(axes.flat, (('erank per frame (centred)', per_frame['erank']), ('erank per frame (not centred)', per_frame['erank_raw']),
                                         ('largest token norm / median', per_frame['norm_max'] / per_frame['norm_median']),
                                         ('entropy H of the scores', signals['entropy']), ('exp(H)', signals['exp_entropy']),
                                         ('median distance to the nearest of the top tokens', question['nn_any']))):
        ax.hist(v, bins=40)
        ax.set_title(name, fontsize=9)
    save(fig, 'distributions')

    ordered = np.take_along_axis(values, order, 1)
    ordered = ordered / ordered.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(1, order.shape[1] + 1)
    for q, style in ((0.1, ':'), (0.5, '-'), (0.9, '--')):
        ax.loglog(x, np.quantile(ordered, q, axis=0), style, label=f'quantile {q} over questions')
    ax.axvline(KEEP, color='grey', lw=0.8)
    ax.set_xlabel('rank of the token')
    ax.set_ylabel('share of the score')
    ax.legend(fontsize=8)
    save(fig, 'score_by_rank')

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex='col')
    for col, s in enumerate(SLOPES):
        for row, (key, label) in enumerate((('replaced', f'tokens replaced vs top-{KEEP}'), ('differs_from_same', 'tokens different from "same"'))):
            for variant in agile.VARIANTS:
                points = [(t['cap'], t[key]['mean']) for t in table if t['slope'] == s and t['variant'] == variant]
                axes[row, col].plot(*zip(*points), marker='o', ms=3, label=variant)
            axes[row, col].set_title(f'slope "{s}": {label}', fontsize=9)
        axes[1, col].set_xlabel('cap (tau_max)')
    axes[0, 0].legend(fontsize=7)
    save(fig, 'replaced_by_cap')

    names = [k for k in old if k not in ('meaning', 'all')]
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 3.5), squeeze=False)
    for ax, name in zip(axes[0], names):
        thirds = [(g, t) for g, t in enumerate(old[name]['thirds']) if t]
        ax.errorbar([g for g, _ in thirds], [t['diff'] for _, t in thirds],
                    yerr=[[max(0.0, t['diff'] - t['ci95'][0]) for _, t in thirds], [max(0.0, t['ci95'][1] - t['diff']) for _, t in thirds]],
                    fmt='o', capsize=4)
        ax.axhline(0, color='grey', lw=0.8)
        ax.set_xticks(range(3), ['low', 'middle', 'high'])
        ax.set_title(f'{HIT_RUNS[0]} - {HIT_RUNS[1]} by thirds of {name}', fontsize=9)
    save(fig, 'old_results')

    spread = np.argsort(signals['exp_entropy'], kind='stable')
    for label, k in (('low', spread[0]), ('middle', spread[len(spread) // 2]), ('high', spread[-1])):
        panels = [(f'top-{KEEP}', order[k, :KEEP])]
        for s in SLOPES:
            cap = levels[s]['T'] or PAPER_CAP
            panels += [(f'{v}, slope {s}, cap {cap}', choices[s, cap, v]['ids'][k]) for v in ('same', 'exp_entropy')]
        fig, axes = plt.subplots(len(panels), 1, figsize=(6, 3.9 * len(panels)))
        panels[0] = (f'exp(H) {label}: {samples[rows[k]]["id"]}\n{panels[0][0]}', panels[0][1])
        for ax, (title, ids) in zip(axes, panels):
            _grid(ax, ids, title)
        save(fig, f'tokens_{label}_exp_entropy')


# ---------------------------------------------------------------------------------------------------------------- everything

def run(attn_dir, cache_dir, out_root, samples=None, layers=scores.LAYERS, visual=scores.VISUAL, hits_path=HITS, log=print):
    """Everything -> out_root/agile_report/ + out_root/agile_report.zip. Returns (folder, zip path, summary)."""
    full = samples is None
    samples = load_samples() if full else samples
    folder = Path(out_root) / 'agile_report'
    folder.mkdir(parents=True, exist_ok=True)
    store = FeatureStore.open(locate_cache(cache_dir))
    log('scores: QCTS on the question mean')
    layer, all_values = load_scores(attn_dir, samples, layers, visual)
    rows = [n for n, s in enumerate(samples) if s['frame'] in store.rows]
    if not rows:
        raise ValueError('the feature cache holds none of the frames of the split')
    frames = list(dict.fromkeys(samples[n]['frame'] for n in rows))
    slot = {frame: i for i, frame in enumerate(frames)}
    slots = np.array([slot[samples[n]['frame']] for n in rows])
    by_frame = {frame: np.flatnonzero(slots == i).tolist() for frame, i in slot.items()}
    values = all_values[rows]
    order = np.argsort(-values, axis=1, kind='stable')
    share = values.astype(np.float64) / values.sum(1, dtype=np.float64)[:, None]
    entropy_all = all_values.astype(np.float64) / all_values.sum(1, dtype=np.float64)[:, None]
    entropy_all = -(entropy_all * np.log(np.where(entropy_all > 0, entropy_all, 1))).sum(1)
    entropy = entropy_all[rows]
    log(f'{len(rows)} questions on {len(frames)} frames')

    log('pass 1: token norms, erank, redundancy, how many tokens every cap keeps')
    per_frame, found, question = frame_pass(store, frames, by_frame, order, log)
    levels = choose_levels(found)
    factor = agile.factors(per_frame['erank'], slots, entropy, entropy_all)
    log(f'T: ' + ', '.join(f'{s} {levels[s]["T"]}' for s in SLOPES))
    log('pass 2: the chosen tokens for every slope rule, cap and variant')
    choices, erank_top = choice_pass(store, frames, by_frame, order, factor, levels, log)
    table, per_question = choice_table(choices, order)

    signals = dict(erank=per_frame['erank'][slots], entropy=entropy, exp_entropy=np.exp(entropy))
    old = old_results(hits_path, samples, rows, signals)

    scene = np.array([frame.split('_')[0] for frame in frames])
    means = {name: per_frame['erank'][scene == name].mean() for name in np.unique(scene)}
    within = per_frame['erank'] - np.array([means[name] for name in scene])
    ratio = lambda a: a / a.mean()                                                                          # noqa: E731
    shared = []
    top = np.zeros((len(rows), visual), dtype=bool)
    np.put_along_axis(top, order[:, :KEEP], True, 1)
    for members in by_frame.values():
        if len(members) > 1:
            block = top[members].astype(np.int32)
            common = block @ block.T
            shared += common[np.triu_indices(len(members), 1)].tolist()
    ordered = np.take_along_axis(share, order, 1)
    histogram = np.bincount(layer, minlength=layers)
    full_split = full and len(rows) == len(samples)

    summary = dict(
        keep=KEEP, questions=len(rows), frames=len(frames), scenes=len(set(scene.tolist())), full_split=full_split,
        checks=dict(layer_histogram=histogram.tolist(),
                    matches_finished_run=bool(all(histogram[k] == v for k, v in FINISHED_LAYERS.items())) if full_split else None),
        tokens=dict(norm_median=describe(per_frame['norm_median']), norm_max_over_median=describe(per_frame['norm_max'] / per_frame['norm_median']),
                    long_per_frame=describe(per_frame['long_tokens']), long_in_top=describe(question['long_in_top']), long_means=f'norm > {LONG} x frame median'),
        erank=dict(centred=describe(per_frame['erank']), not_centred=describe(per_frame['erank_raw']), without_long=describe(per_frame['erank_no_long']),
                   largest_ratio_difference_centred_vs_not=float(np.abs(ratio(per_frame['erank']) - ratio(per_frame['erank_raw'])).max()),
                   largest_ratio_difference_with_vs_without_long=float(np.abs(ratio(per_frame['erank']) - ratio(per_frame['erank_no_long'])).max()),
                   correlation_centred_not_centred=_correlation(per_frame['erank'], per_frame['erank_raw']),
                   std_between_scenes=float(np.std(list(means.values()))), std_within_scene=float(within.std())),
        attention=dict(entropy=describe(entropy_all), exp_entropy=describe(np.exp(entropy_all)), top_share=describe(ordered[:, :KEEP].sum(1)),
                       score_rank30_over_rank100=describe(ordered[:, 29] / np.maximum(ordered[:, 99], 1e-30)),
                       top_shared_between_questions_of_a_frame=describe(shared),
                       correlation_erank_exp_entropy=_correlation(signals['erank'], signals['exp_entropy'])),
        redundancy=dict(meaning=f'per question, the median over {KEEP} tokens of the cosine distance to the nearest other one',
                        top=describe(question['nn_any']), top_same_camera=describe(question['nn_same']), top_other_camera=describe(question['nn_other']),
                        random_tokens=describe(question['nn_random'])),
        factors={name: describe(value) for name, value in factor.items()},
        levels=levels, choices=table, erank_of_top=float(np.nanmean(erank_top)) if np.isfinite(erank_top).any() else None,
        old_results=old)

    (folder / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    np.savez_compressed(folder / 'per_frame.npz', frames=np.array(frames), **per_frame)
    np.savez_compressed(folder / 'per_question.npz', ids=np.array([samples[n]['id'] for n in rows]), slot=slots, entropy=entropy,
                        top=order[:, :KEEP].astype(np.uint16), erank_top=erank_top, **{f'factor_{k}': v for k, v in factor.items()},
                        **{f'found_cap_{s}': found[s] for s in SLOPES}, cap_grid=np.array(CAP_GRID), **question, **per_question)
    figures(folder / 'figures', per_frame, signals, values, order, table, old, question, choices, levels, samples, rows)
    zip_path = folder.parent / f'{folder.name}.zip'
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_STORED) as archive:
        for path in sorted(p for p in folder.rglob('*') if p.is_file()):
            archive.write(path, path.relative_to(folder.parent))
    log(f'  files: {folder}\n  zip:   {zip_path}')
    return folder, zip_path, summary


def format_summary(summary):
    """The main numbers as text (everything is in summary.json)."""
    e, a, r = summary['erank'], summary['attention'], summary['redundancy']
    line = lambda name, d: f'{name:44s} mean {d["mean"]:10.3f}  std/mean {100 * (d["std_over_mean"] or 0):5.1f}%  ' \
                           f'min {d["quantiles"]["0"]:10.3f}  max {d["quantiles"]["1"]:10.3f}'              # noqa: E731
    out = [f'{summary["questions"]} questions, {summary["frames"]} frames; layer check: {summary["checks"]["matches_finished_run"]}',
           line('erank, centred', e['centred']), line('erank, not centred', e['not_centred']), line('entropy H', a['entropy']),
           line('exp(H)', a['exp_entropy']), line(f'nearest distance inside top-{summary["keep"]}', r['top']),
           line('nearest distance inside random tokens', r['random_tokens']), '',
           f'{"slope":7s} {"cap":>6s} {"variant":14s} {"filled":>7s} {"replaced":>9s} {"vs same":>8s} {"identical":>9s}']
    for t in summary['choices']:
        out.append(f'{t["slope"]:7s} {t["cap"]:6.3f} {t["variant"]:14s} {100 * t["filled_share"]:6.1f}% {t["replaced"]["mean"]:9.2f} '
                   f'{t["differs_from_same"]["mean"]:8.2f} {100 * t["share_identical_to_same"]:8.1f}%')
    old = summary['old_results']
    out += ['', old['meaning']]
    for name, value in old.items():
        if name in ('meaning', 'all'):
            continue
        cells = ['-' if t is None else f'{t["diff"]:+.2f} [{t["ci95"][0]:+.2f}, {t["ci95"][1]:+.2f}] n={t["n"]}' for t in value['thirds']]
        out.append(f'{name:12s} low: {cells[0]} | middle: {cells[1]} | high: {cells[2]}')
    return '\n'.join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--attn', required=True, help='folder with attn_mean_q.npy, ref_attention_mean.npy, ref_meta_mean.json, run.json')
    parser.add_argument('--cache', required=True, help='feature cache folder (or a folder above it)')
    parser.add_argument('--out', default=str(Path(__file__).resolve().parents[1] / 'results' / 'agile'))
    args = parser.parse_args(argv)
    print(format_summary(run(args.attn, args.cache, args.out)[2]))


if __name__ == '__main__':
    main()
