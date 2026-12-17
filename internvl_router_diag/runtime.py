"""Notebook-facing controller: prepare the run2 data, then run every measurement for every checkpoint (resumable, one JSON each)."""
import math
from pathlib import Path
import numpy as np
from internvl_benchmark.store import atomic_json, digest, read_json
from internvl_router.data import load_dataset
from internvl_router.labels import degradation
from internvl_router.pooled import verify_pooled_sample
from internvl_router.training import DeviceData
from . import measures
from .config import (ATTENTION_BATCH, ATTENTION_ROWS, EMAP_FRAME_CHUNK, EMAP_QUESTIONS, IG_ROW_BATCH, IG_ROWS, IG_STEPS, LOSSES,
                     PERCEPTUAL_SEEDS, SCHEMA, SEED, TARGET_MEAN_K, validate_counts)
from .data import check_arrays, check_prepared, diverse_rows, question_keys
from .model import load_router, logits_gate, predict_logits
from internvl_router_reg.losses import predict_numpy

STEPS = ('baselines', 'perceptual', 'emap', 'ig', 'attention', 'pairs')


def jsonable(value):
    """numpy -> plain Python; NaN/inf -> None (the JSON writer refuses them)."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def prepare(output, **options):
    """`internvl_router_reg.prepare.prepare` with the options of run2 (they pass through), then the identity check against run2.
    Returns the OUTPUT folder. Nothing is trained."""
    from internvl_router_reg.prepare import prepare as reg_prepare
    root = Path(reg_prepare(output, **options)).resolve().parent
    receipt = check_prepared(root / 'prepared')
    atomic_json(root / 'diag_prepared.json', jsonable(receipt))
    return root


PREPARED_FILES = ('manifest.json', 'dataset.npz', 'embedding.npy', 'vocab.npy', 'pooled.npy', 'pooled.json')


def find_prepared(path, *, required=True):
    """The folder with the prepared run2 data in a mounted dataset (it may be the mount itself or one folder below it), read only.
    Must contain exactly one folder with every file of `PREPARED_FILES`; the run2 identity is checked by `run_diagnostics`.
    With `required=False` a mount without such a folder gives None (several are still an error)."""
    path = Path(path)
    found = sorted({p.parent for p in [path / 'manifest.json'] + list(path.rglob('manifest.json'))
                    if p.is_file() and all((p.parent / n).is_file() for n in PREPARED_FILES)})
    if not found and not required:
        return None
    if len(found) != 1:
        raise ValueError(f'Expected one folder with {PREPARED_FILES} under {path}, found {len(found)}')
    return found[0]


def _paths(checkpoint_input, loss):
    folder = Path(checkpoint_input) / loss
    best, reference = folder / 'best.pt', folder / 'offline_test.npz'
    for path in (best, reference):
        if not path.is_file():
            raise FileNotFoundError(f'{path} is missing (CHECKPOINT_INPUT needs <loss>/best.pt and <loss>/offline_test.npz for every loss)')
    return best, reference


def _step(folder, name, provenance, compute, log):
    """Run `compute()` unless this step's JSON already exists for the same provenance."""
    path = folder / f'{name}.json'
    if path.exists():
        saved = read_json(path)
        if saved.get('provenance') == provenance:
            log(f'  {name}: done earlier, reused')
            return saved['result']
        raise ValueError(f'{path} belongs to another checkpoint/selection; choose a new OUTPUT')
    result = jsonable(compute())
    atomic_json(path, dict(schema=SCHEMA, provenance=provenance, result=result))
    return result


def run_diagnostics(output, checkpoint_input, *, prepared=None, device='cuda', losses=LOSSES, emap_questions=EMAP_QUESTIONS, ig_rows=IG_ROWS,
                    attention_rows=ATTENTION_ROWS, ig_steps=IG_STEPS, perceptual_seeds=PERCEPTUAL_SEEDS, log=print, progress=None):
    """Every measurement on every checkpoint. `checkpoint_input/<loss>/best.pt` and `.../offline_test.npz` (the run2 logits) are required.
    Results: OUTPUT/diag/<loss>/<step>.json, OUTPUT/diag/<loss>/emap_grid.npz, OUTPUT/diag/summary.json.
    `prepared`: the folder with the prepared run2 data (default OUTPUT/prepared, made by `prepare`); it is only read."""
    validate_counts(emap_questions=emap_questions, ig_rows=ig_rows, attention_rows=attention_rows, ig_steps=ig_steps,
                    perceptual_seeds=perceptual_seeds)
    progress = progress or (lambda *a: None)
    root = Path(output).resolve()
    prepared = Path(prepared).resolve() if prepared else root / 'prepared'
    receipt = check_prepared(prepared)
    dataset = load_dataset(prepared, verify=True)
    arrays, meta = dataset['arrays'], dataset['meta']
    receipt['arrays'] = check_arrays(arrays)
    verify_pooled_sample(prepared)
    cells = meta['cells']
    data = DeviceData(dataset, prepared / 'pooled.npy', device)

    test_rows = np.flatnonzero(arrays['split'] == 2)
    emap_rows = diverse_rows(arrays, test_rows, emap_questions, seed=SEED)
    ig_selected = diverse_rows(arrays, emap_rows, min(ig_rows, len(emap_rows)), seed=SEED)
    attention_selected = diverse_rows(arrays, emap_rows, min(attention_rows, len(emap_rows)), seed=SEED)
    frames = np.unique(arrays['frame_row'][test_rows])
    own = np.searchsorted(frames, arrays['frame_row'][emap_rows])
    d_all = degradation(arrays['delta'])
    selection = dict(emap_rows=len(emap_rows), ig_rows=len(ig_selected), attention_rows=len(attention_selected), frames=len(frames),
                     emap_distinct_questions=len(set(question_keys(arrays, emap_rows))),
                     emap_by_type={meta['qtypes'][t]: int((arrays['qtype'][emap_rows] == t).sum()) for t in np.unique(arrays['qtype'][emap_rows])},
                     test_by_type={meta['qtypes'][t]: int((arrays['qtype'][test_rows] == t).sum()) for t in np.unique(arrays['qtype'][test_rows])})
    out = root / 'diag'
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / 'selection.json', jsonable(dict(schema=SCHEMA, selection=selection, prepared=receipt, test_rows=test_rows,
                                                     emap_rows=emap_rows, ig_rows=ig_selected, attention_rows=attention_selected,
                                                     frames=frames)))
    log(f'selection: {selection}')
    base_visual, base_question = measures.train_mean_visual(data, arrays), measures.train_mean_question(data, arrays)
    summaries = {}
    for loss in losses:
        best, reference = _paths(checkpoint_input, loss)
        folder = out / loss
        folder.mkdir(exist_ok=True)
        provenance = dict(loss=loss, checkpoint_sha256=digest(best), reference_sha256=digest(reference), emap_rows=len(emap_rows),
                          ig_rows=len(ig_selected), ig_steps=ig_steps, attention_rows=len(attention_selected), seeds=perceptual_seeds,
                          target_mean_k=TARGET_MEAN_K)
        log(f'{loss}: loading {best}')
        model, info = load_router(best, loss, cells=cells, max_question=meta['max_question'], device=device)
        gate = logits_gate(model, data, arrays, reference)
        atomic_json(folder / 'gate.json', jsonable(dict(schema=SCHEMA, provenance=provenance, checkpoint=info, gate=gate)))
        log(f'  gate passed: max |logit difference| {gate["max_abs_logit_difference"]:.3g}')
        logits = predict_logits(model, data, test_rows)
        d_hat = predict_numpy(logits)
        d_test = d_all[test_rows]
        results = {}

        def baselines():
            lookup, coverage = measures.question_lookup(arrays, test_rows)
            return dict(rows=len(test_rows), router=measures.brief(measures.evaluate(d_hat, arrays, test_rows, cells)),
                        question_lookup=dict(coverage=coverage, **measures.brief(measures.evaluate(lookup, arrays, test_rows, cells))),
                        constant=measures.brief(measures.evaluate(np.broadcast_to(measures.train_mean(arrays), d_hat.shape), arrays,
                                                                   test_rows, cells)))

        def perceptual():
            return measures.perceptual(model, data, arrays, test_rows, cells, seeds=range(perceptual_seeds))

        def emap():
            grid = measures.grid_logits(model, data, emap_rows, frames, chunk=EMAP_FRAME_CHUNK, progress=lambda a, b: progress(loss, 'emap', a, b))
            np.savez_compressed(folder / 'emap_grid.npz', logits=grid, rows=emap_rows, frames=frames, own=own)
            report = measures.emap_report(grid, own, arrays, emap_rows, cells)
            lookup, coverage = measures.question_lookup(arrays, emap_rows)
            report['question_lookup'] = dict(coverage=coverage, **measures.brief(measures.evaluate(lookup, arrays, emap_rows, cells)))
            return report

        def ig():
            raw = measures.integrated_gradients(model, data, ig_selected, base_visual, base_question, steps=ig_steps, row_batch=IG_ROW_BATCH,
                                                progress=lambda a, b: progress(loss, 'ig', a, b))
            return measures.ig_report(raw, 6 * cells)

        def attention():
            return measures.attention_report(model, data, attention_selected, batch_size=ATTENTION_BATCH,
                                             progress=lambda a, b: progress(loss, 'attention', a, b))

        def pairs():
            return measures.pair_analysis(d_hat, d_test, question_keys(arrays, test_rows))

        for name, compute in zip(STEPS, (baselines, perceptual, emap, ig, attention, pairs)):
            log(f'  {name}')
            results[name] = _step(folder, name, provenance, compute, log)
        summaries[loss] = summarize(results)
        del model
        import torch
        if torch.device(device).type == 'cuda':
            torch.cuda.empty_cache()
    atomic_json(out / 'summary.json', jsonable(dict(schema=SCHEMA, summaries=summaries)))
    return out


def summarize(results):
    """One flat row of the headline numbers of a checkpoint."""
    base, perc, emap, ig, attention, pairs = (results[n] for n in STEPS)
    d_hat = emap['d_hat']['scored']
    visual_total = np.asarray(attention['rollout_mass'])[1]
    per_token = np.asarray(attention['rollout_mass_per_token'])
    return dict(
        deg_router_pct=base['router']['deg_pct'], deg_question_lookup_pct=base['question_lookup']['deg_pct'],
        lookup_coverage=base['question_lookup']['coverage'], deg_fixed_k64_pct=base['router']['fixed_k64_deg_pct'],
        deg_oracle_pct=base['router']['oracle_deg_pct'],
        perceptual_score_image_permuted=perc['image_permuted']['score_mean'], perceptual_score_question_permuted=perc['question_permuted']['score_mean'],
        perceptual_score_image_mean=perc['image_mean']['score_mean'],
        emap_deg_original_pct=d_hat['original']['deg_pct'], emap_deg_additive_pct=d_hat['additive']['deg_pct'],
        emap_deg_question_only_pct=d_hat['question_only']['deg_pct'], emap_deg_lookup_pct=emap['question_lookup']['deg_pct'],
        emap_variance_share_question=float(np.mean(emap['d_hat']['variance_share']['question'])),
        emap_variance_share_image=float(np.mean(emap['d_hat']['variance_share']['image'])),
        emap_variance_share_interaction=float(np.mean(emap['d_hat']['variance_share']['interaction'])),
        ig_image_share_of_abs=float(np.mean(ig['share_of_mean_abs'])), ig_completeness_relative_error=float(np.mean(ig['completeness_relative_error'])),
        attention_rollout_image_mass=float(visual_total), attention_rollout_image_over_question_per_token=float(per_token[1] / per_token[2]),
        pair_true_within_share=float(np.mean(pairs['true_within_share'])), pair_r2_within=float(np.mean(pairs['r2_within'])),
        pair_pred_to_true_within_ratio=float(np.mean(pairs['pred_to_true_within_ratio'])))


def summary_table(output):
    """Rows (one per checkpoint) of `summarize`, for display."""
    summary = read_json(Path(output) / 'diag' / 'summary.json')['summaries']
    return [dict(loss=loss, **summary[loss]) for loss in LOSSES if loss in summary]


def detail_tables(output):
    """Every result as flat rows (one list per table) for display: baselines, perceptual, EMAP, IG, attention, pairs."""
    from internvl_router.config import K_VALUES
    out = Path(output) / 'diag'
    tables = {name: [] for name in ('baselines', 'perceptual', 'emap', 'emap_variance', 'ig', 'attention', 'pairs')}
    for loss in LOSSES:
        if not (out / loss).is_dir():
            continue
        results = {name: read_json(out / loss / f'{name}.json')['result'] for name in STEPS}
        for name, row in results['baselines'].items():
            if isinstance(row, dict):
                tables['baselines'].append(dict(loss=loss, predictor=name, deg_pct=row['deg_pct'], cvar95_pct=row['cvar95_pct'], mse=row['mse'],
                                                gain_vs_fixed_pct=row['gain_vs_fixed_pct'], mean_k=row['mean_k']))
        perceptual = results['perceptual']
        tables['perceptual'].append(dict(loss=loss, variant='base', mse=perceptual['base']['mse'], deg_pct=perceptual['base']['deg_pct'], score=0.0))
        for name in ('image_permuted', 'question_permuted', 'image_mean'):
            tables['perceptual'].append(dict(loss=loss, variant=name, mse=perceptual[name]['mse_mean'], deg_pct=perceptual[name]['deg_pct_mean'],
                                             score=perceptual[name]['score_mean']))
        for scale in ('logit', 'd_hat'):
            for name, row in results['emap'][scale]['scored'].items():
                tables['emap'].append(dict(loss=loss, scale=scale, predictor=name, deg_pct=row['deg_pct'], cvar95_pct=row['cvar95_pct'], mse=row['mse']))
            share = results['emap'][scale]['variance_share']
            for j, k in enumerate(K_VALUES):
                tables['emap_variance'].append(dict(loss=loss, scale=scale, K=k, question=share['question'][j], image=share['image'][j],
                                                    interaction=share['interaction'][j]))
        ig = results['ig']
        for j, k in enumerate(K_VALUES):
            tables['ig'].append(dict(loss=loss, K=k, image_share_of_abs=ig['share_of_mean_abs'][j], image_share_row_mean=ig['image_share_of_abs_mean'][j],
                                     image_abs_per_token=ig['image_abs_per_token_mean'][j], question_abs_per_token=ig['question_abs_per_token_mean'][j],
                                     completeness_relative_error=ig['completeness_relative_error'][j]))
        attention = results['attention']
        for layer, (mass, per_token) in enumerate(zip(attention['mass_head_mean'], attention['mass_per_token'])):
            tables['attention'].append(dict(loss=loss, layer=layer, cls=mass[0], image=mass[1], question=mass[2],
                                            per_token_image=float(np.mean([h[1] for h in per_token])), per_token_question=float(np.mean([h[2] for h in per_token]))))
        tables['attention'].append(dict(loss=loss, layer='rollout', cls=attention['rollout_mass'][0], image=attention['rollout_mass'][1],
                                        question=attention['rollout_mass'][2], per_token_image=attention['rollout_mass_per_token'][1],
                                        per_token_question=attention['rollout_mass_per_token'][2]))
        pairs = results['pairs']
        for j, k in enumerate(K_VALUES):
            tables['pairs'].append(dict(loss=loss, K=k, true_within_share=pairs['true_within_share'][j], pred_to_true_within_ratio=pairs['pred_to_true_within_ratio'][j],
                                        correlation_within=pairs['correlation_within'][j], r2_within=pairs['r2_within'][j]))
    return tables


def make_bundle(output):
    """OUTPUT/internvl_router_diag.zip: the diagnostics and their receipts (not the prepared features, caches or models)."""
    import os
    import zipfile
    root = Path(output).resolve()
    target = root / 'internvl_router_diag.zip'
    temporary = target.with_name(target.name + '.tmp')
    files = sorted((root / 'diag').rglob('*')) + [root / n for n in ('diag_prepared.json', 'prepare_report.json', 'run.json') if (root / n).exists()]
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for file in files:
            if file.is_file():
                archive.write(file, file.relative_to(root).as_posix())
    os.replace(temporary, target)
    return target
