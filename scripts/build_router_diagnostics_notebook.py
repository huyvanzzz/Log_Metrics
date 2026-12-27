"""Build the self-contained Kaggle notebook for Router Diagnostic Experiments 1-5."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRB_DIR = ROOT / 'internvl_router_crb'
DIAG_DIR = ROOT / 'internvl_router_diagnostics'
NB_DIR = ROOT / 'notebooks'
TARGET = NB_DIR / 'kaggle_router_layer17_diagnostics.ipynb'

INTRO = """# DriveLM Layer-17 Router · Diagnostic Experiments 1–5

Bật **Internet** và **GPU** (ưu tiên **T4 ×2**). Gắn hai dataset bắt buộc đã giải nén:

1. **Generation NLL (34.138 QA)** gồm `router_nll.json`, `manifest.json`, `export.json`.
2. **[Projected cache all-splits](https://www.kaggle.com/datasets/huynguyn12123/internvl-cache-connector)** gồm `projected.npy`, `index.json`, `manifest.json`.
3. *(Tùy chọn, giúp Exp 4 chạy nhanh hơn)*: **[alpha07-router-cache-layer17](https://www.kaggle.com/datasets/cunmincut/alpha07-router-cache-layer17)** (`target_last_layer17/targets.npy`, notebook tự tìm khi để trống `TARGET_INPUT`) và **`full_answers/predictions.jsonl`**. Nếu bỏ trống, Exp 4 tự tính attention và sinh câu trả lời chỉ riêng cho 1.000 QA được lấy mẫu.

Thiết lập Kaggle Secret `HF_TOKEN` nếu cần tải base model / LoRA adapter. Chọn **Run All** để chạy toàn bộ 5 thực nghiệm:

| Exp | Nội dung | Ghi chú |
|---|---|---|
| **Exp 1** | Monotonicity Analysis | MVR, Non-monotonic sample rate, Violation magnitude, Spearman, Negative ΔNLL rate |
| **Exp 2** | Within-template vs. Between-template Variance | Phân rã tổng phương sai $d_k$ và $\\Delta\\mathrm{NLL}_k$ theo template tại từng $K$ |
| **Exp 3** | Template Mean Baseline vs E0 & E1 | Train lại `E0`, `E1` (Soft-BCE, 10 epochs) + `Global / Task / Template Mean` + Pareto curve |
| **Exp 4** | NLL Target Stability (`V0–V3`, `R=1`, bỏ `V4`) | 1.000 QA, thay ngẫu nhiên 5% / 10% / 20% token, so sánh $\\sigma^2_{i,k}$ với within-template variance |
| **Exp 5** | Within-template Residual Prediction (`R0, R1, R2`, bỏ `R3`) | Target $r_{i,k} = d_{i,k} - \\bar{d}_{t(i),k}$, **MSE loss** (linear head), đánh giá $R^2$ & Pareto |
"""

CONFIG = """import gc
import json
import os
import shutil
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from IPython.display import display, FileLink, Image
from internvl_benchmark.store import atomic_json, digest, read_json

GENERATION_NLL = ''          # router_nll.json (auto-discover when blank)
PROJECTED_CACHE_INPUT = ''   # directory with projected.npy (auto-discover when blank)
TARGET_INPUT = ''            # optional: auto-finds alpha07-router-cache-layer17 / target_last_layer17
PREDICTIONS_INPUT = ''       # optional: full_answers/predictions.jsonl for faster Exp 4
BASE_INPUT = ''              # optional: local InternVL2_5-2B base model directory
RESUME_ROOT = ''             # optional: previous unpacked router_diagnostics_layer17 directory

STABILITY_N = 1000           # number of QAs for Experiment 4 (500-1000)
STABILITY_SEED = 42
STABILITY_CHUNK = 64

RUN_EXP1_2 = True
RUN_EXP3 = True
RUN_EXP4 = True
RUN_EXP5 = True

if not os.environ.get('HF_TOKEN'):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        pass
if not torch.cuda.is_available():
    raise RuntimeError('Enable GPU in Kaggle settings.')

TRAIN = WORK / 'train'
TRAIN.mkdir(parents=True, exist_ok=True)
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
if RESUME_ROOT:
    prev = Path(RESUME_ROOT)
    if prev.resolve() != OUTPUT_ROOT.resolve():
        shutil.copytree(prev, OUTPUT_ROOT, dirs_exist_ok=True)
atomic_json(TRAIN / 'version.json', dict(notebook='router_diagnostics_1_5', build=BUILD_ID))
print('GPUs:', torch.cuda.device_count(), '| Output:', OUTPUT_ROOT)
"""

PREP = """from internvl_router_crb.data import prepare_train, train_inputs, check_cache
from internvl_router_crb.reference import SPLIT
from internvl_analysis.cache import validate_analysis_cache
from internvl_analysis.runtime import find_cache
from internvl_router_diagnostics.analysis import normalize_template, degradation_np

prepare_train(TRAIN, OUTPUT_ROOT, SPLIT, GENERATION_NLL, PROJECTED_CACHE_INPUT, BASE_INPUT)
records, policy = train_inputs(GENERATION_NLL, SPLIT)
cache_receipt = validate_analysis_cache(find_cache(PROJECTED_CACHE_INPUT), model_identity=policy['model']['base'])
check_cache(cache_receipt)

tasks = [r['qtype'] for r in records]
templates = [normalize_template(r['question']) for r in records]
delta_all = np.stack([r['nll'] - r['ref'] for r in records])
deg_all = degradation_np(delta_all)
tr_idx, val_idx, test_idx = [np.flatnonzero(SPLIT == i) for i in range(3)]
print(f'Loaded {len(records):,} QAs | unique tasks={len(set(tasks))} | unique templates={len(set(templates)):,}')
print(f'Split counts (train/val/test): {len(tr_idx):,} / {len(val_idx):,} / {len(test_idx):,}')
"""

EXP1 = """from internvl_router_diagnostics.analysis import monotonicity_analysis
from internvl_router_diagnostics.plots import plot_exp1_monotonicity

if RUN_EXP1_2:
    exp1_dir = OUTPUT_ROOT / 'exp1_monotonicity'
    exp1_dir.mkdir(exist_ok=True)
    exp1_splits = {}
    for sname, idxs in (('full', np.arange(len(delta_all))), ('train', tr_idx), ('val', val_idx), ('test', test_idx)):
        res = monotonicity_analysis(delta_all[idxs])
        exp1_splits[sname] = {k: v for k, v in res.items() if k != 'spearman'}
        if sname == 'full':
            exp1_full = res
    atomic_json(exp1_dir / 'summary.json', exp1_splits)
    df_sum = pd.DataFrame([dict(split=k, **v['summary']) for k, v in exp1_splits.items()])
    df_trans = pd.DataFrame(exp1_full['transitions'])
    df_perk = pd.DataFrame(exp1_full['per_k'])
    df_sum.to_csv(exp1_dir / 'summary_by_split.csv', index=False)
    df_trans.to_csv(exp1_dir / 'transitions_full.csv', index=False)
    df_perk.to_csv(exp1_dir / 'per_k_full.csv', index=False)
    plot_exp1_monotonicity(exp1_full, exp1_dir / 'exp1_monotonicity.png')
    print('=== Experiment 1: Summary ===')
    display(df_sum)
    print('=== Experiment 1: Adjacent Transitions (Full) ===')
    display(df_trans)
    print('=== Experiment 1: Per-K Negative ΔNLL & Mean Degradation (Full) ===')
    display(df_perk)
    display(Image(filename=str(exp1_dir / 'exp1_monotonicity.png')))
"""

EXP2 = """from internvl_router_diagnostics.analysis import variance_decomposition
from internvl_router_diagnostics.plots import plot_exp2_variance

if RUN_EXP1_2:
    exp2_dir = OUTPUT_ROOT / 'exp2_variance'
    exp2_dir.mkdir(exist_ok=True)
    tpl_arr = np.asarray(templates)
    exp2_out = {}
    for target_name, mat in (('degradation', deg_all), ('delta_nll', delta_all)):
        exp2_out[target_name] = {}
        for sname, idxs in (('full', np.arange(len(mat))), ('train', tr_idx), ('val', val_idx), ('test', test_idx)):
            res = variance_decomposition(mat[idxs], tpl_arr[idxs])
            exp2_out[target_name][sname] = dict(summary=res['summary'], per_k=res['per_k'])
    atomic_json(exp2_dir / 'variance_decomposition.json', exp2_out)
    df_deg = pd.DataFrame(exp2_out['degradation']['full']['per_k'])
    df_dnll = pd.DataFrame(exp2_out['delta_nll']['full']['per_k'])
    df_deg.to_csv(exp2_dir / 'degradation_full_per_k.csv', index=False)
    df_dnll.to_csv(exp2_dir / 'delta_nll_full_per_k.csv', index=False)
    plot_exp2_variance(exp2_out['degradation']['full'], exp2_dir / 'exp2_variance.png')
    print('=== Experiment 2: Degradation d_k Variance Decomposition (Full) ===')
    print(exp2_out['degradation']['full']['summary'])
    display(df_deg)
    print('=== Experiment 2: ΔNLL Variance Decomposition (Full) ===')
    display(df_dnll)
    display(Image(filename=str(exp2_dir / 'exp2_variance.png')))
"""

EXP3 = """from internvl_router.data import load_dataset
from internvl_router_crb.runner import waves
from internvl_router_diagnostics import BASELINE_ROUTERS
from internvl_router_diagnostics.analysis import (
    fit_mean_baselines, predict_mean_baselines, evaluate_curve_predictions
)
from internvl_router_diagnostics.plots import plot_pareto_comparison

# Always fit train-only mean baselines (also used by Experiment 5)
baselines = fit_mean_baselines(deg_all[tr_idx], [tasks[i] for i in tr_idx], [templates[i] for i in tr_idx])
pred_all_baselines = predict_mean_baselines(baselines, tasks, templates)
template_pred_all = pred_all_baselines['template_mean']

if RUN_EXP3:
    exp3_dir = OUTPUT_ROOT / 'exp3_baselines'
    exp3_dir.mkdir(exist_ok=True)
    # Train E0 and E1 using the exact pinned CRB trainer (Soft BCE, 10 epochs, MP4, seed 42)
    for completed in waves('train', BASELINE_ROUTERS, TRAIN, OUTPUT_ROOT, SOURCE):
        print('Completed baseline routers:', completed)
    gc.collect()
    torch.cuda.empty_cache()

    arrays = load_dataset(TRAIN)['arrays']
    q_lengths = np.diff(arrays['q_offsets'])
    exp3_results = {'val': {}, 'test': {}}
    rows_table = []

    for split_name, idxs in (('val', val_idx), ('test', test_idx)):
        preds = predict_mean_baselines(baselines, [tasks[i] for i in idxs], [templates[i] for i in idxs])
        print(f'[{split_name}] unseen_templates={preds["unseen_templates"]}/{len(idxs)} '
              f'({100*preds["unseen_template_rate"]:.2f}%)')
        for label, key in (('Global Mean', 'global_mean'), ('Task Mean', 'task_mean'), ('Template Mean', 'template_mean')):
            res = evaluate_curve_predictions(
                label, preds[key], arrays['delta'][idxs], arrays['prompt_length'][idxs], q_lengths[idxs],
                router_flops_val=0.0, sweep=True,
            )
            exp3_results[split_name][label] = res
            rows_table.append(dict(
                split=split_name, method=label, mse=res['mse'], mae=res['mae'],
                r2=res['r2'], global_r2=res['global_r2'],
                mean_k=res['router']['mean_k'], deg_pct=res['router']['deg_pct'],
                cvar95_pct=res['router']['cvar95_pct'], gain_vs_fixed_pct=res['gain_vs_fixed_pct'],
            ))
        for rname in BASELINE_ROUTERS:
            rep = read_json(OUTPUT_ROOT / rname / 'offline.json')[split_name]
            exp3_results[split_name][rname] = rep
            rows_table.append(dict(
                split=split_name, method=rname, mse=rep['mse'], mae=rep['mae'],
                r2=rep['r2'], global_r2=rep['global_r2'],
                mean_k=rep['router']['mean_k'], deg_pct=rep['router']['deg_pct'],
                cvar95_pct=rep['router']['cvar95_pct'], gain_vs_fixed_pct=rep['gain_vs_fixed_pct'],
            ))
        # Record Oracle operating point near budget 64 from oracle_sweep
        oracle_pts = exp3_results[split_name]['Template Mean']['oracle_sweep']
        best_o = min(oracle_pts, key=lambda p: abs(p['mean_k'] - 64.0))
        rows_table.append(dict(
            split=split_name, method='Oracle', mse=0.0, mae=0.0, r2=1.0, global_r2=1.0,
            mean_k=best_o['mean_k'], deg_pct=best_o['deg_pct'],
            cvar95_pct=best_o['cvar95_pct'], gain_vs_fixed_pct=float('nan'),
        ))

    atomic_json(exp3_dir / 'exp3_results.json', exp3_results)
    df_exp3 = pd.DataFrame(rows_table)
    df_exp3.to_csv(exp3_dir / 'exp3_comparison.csv', index=False)
    plot_pareto_comparison(
        exp3_results,
        ('Global Mean', 'Task Mean', 'Template Mean', 'E0', 'E1', 'Oracle'),
        exp3_dir / 'exp3_pareto.png',
        title='Experiment 3 · Template Mean vs E0 / E1',
    )
    display(df_exp3)
    display(Image(filename=str(exp3_dir / 'exp3_pareto.png')))
"""

EXP4 = """from internvl_router_diagnostics.stability import run_stability_experiment
from internvl_router_diagnostics.plots import plot_exp4_stability

if RUN_EXP4:
    gc.collect()
    torch.cuda.empty_cache()
    exp4_report = run_stability_experiment(
        records, templates, cache_receipt, TRAIN / 'merged', OUTPUT_ROOT,
        n=STABILITY_N, seed=STABILITY_SEED, chunk_rows=STABILITY_CHUNK,
        target_input=TARGET_INPUT, predictions_input=PREDICTIONS_INPUT,
        policy=policy, device='cuda:0',
    )
    exp4_dir = OUTPUT_ROOT / 'exp4_stability'
    df_exp4_k = pd.DataFrame(exp4_report['per_k'])
    df_exp4_v = pd.DataFrame(exp4_report['per_variant'])
    df_exp4_k.to_csv(exp4_dir / 'stability_per_k.csv', index=False)
    df_exp4_v.to_csv(exp4_dir / 'stability_per_variant.csv', index=False)
    plot_exp4_stability(exp4_report, exp4_dir / 'exp4_stability.png')
    print('=== Experiment 4: Overall Summary ===')
    print(exp4_report['summary'])
    print('=== Experiment 4: Selection Variance vs Within-Template Variance (Per K) ===')
    display(df_exp4_k)
    print('=== Experiment 4: Per-Perturbation Breakdown (V1=5%, V2=10%, V3=20% vs V0) ===')
    display(df_exp4_v)
    display(Image(filename=str(exp4_dir / 'exp4_stability.png')))
"""

EXP5 = """from internvl_router_diagnostics import RESIDUAL_VARIANTS
from internvl_router_diagnostics.residual import fit_residual
from internvl_router_diagnostics.plots import plot_exp5_residual_r2, plot_pareto_comparison

if RUN_EXP5:
    gc.collect()
    torch.cuda.empty_cache()
    exp5_reports = {}
    for variant in RESIDUAL_VARIANTS:
        exp5_reports[variant] = fit_residual(TRAIN, OUTPUT_ROOT, variant, template_pred_all, device='cuda:0')
        gc.collect()
        torch.cuda.empty_cache()

    exp5_dir = OUTPUT_ROOT / 'exp5_residual'
    rows_exp5 = []
    pareto_bundle = {'val': {}, 'test': {}}
    if (OUTPUT_ROOT / 'exp3_baselines' / 'exp3_results.json').exists():
        exp3_saved = read_json(OUTPUT_ROOT / 'exp3_baselines' / 'exp3_results.json')
        for sp in ('val', 'test'):
            for key in ('Template Mean', 'E0', 'E1'):
                if key in exp3_saved[sp]:
                    pareto_bundle[sp][key] = exp3_saved[sp][key]

    for sp in ('val', 'test'):
        for variant in RESIDUAL_VARIANTS:
            rep = exp5_reports[variant][sp]
            pareto_bundle[sp][variant] = rep
            rows_exp5.append(dict(
                split=sp, variant=variant,
                res_mse=rep['res_mse'], res_mae=rep['res_mae'],
                res_r2_mean=rep['res_r2_mean'], res_r2_global=rep['res_r2_global'],
                recon_mse=rep['mse'], recon_r2=rep['r2'],
                mean_k=rep['router']['mean_k'], deg_pct=rep['router']['deg_pct'],
                cvar95_pct=rep['router']['cvar95_pct'], gain_vs_fixed_pct=rep['gain_vs_fixed_pct'],
            ))
    df_exp5 = pd.DataFrame(rows_exp5)
    df_exp5.to_csv(exp5_dir / 'exp5_summary.csv', index=False)
    plot_exp5_residual_r2(exp5_reports, exp5_dir / 'exp5_residual_r2.png')
    plot_pareto_comparison(
        pareto_bundle,
        ('Template Mean', 'E0', 'E1', 'R0', 'R1', 'R2', 'Oracle'),
        exp5_dir / 'exp5_pareto.png',
        title='Experiment 5 · Residual Prediction (R0–R2) vs Baselines',
    )
    print('=== Experiment 5: Within-Template Residual Prediction (MSE) ===')
    display(df_exp5)
    display(Image(filename=str(exp5_dir / 'exp5_residual_r2.png')))
    display(Image(filename=str(exp5_dir / 'exp5_pareto.png')))
"""

BUNDLE = """zip_path = OUTPUT_ROOT / 'router_diagnostics_results.zip'
with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(OUTPUT_ROOT.rglob('*')):
        if not p.is_file() or p == zip_path:
            continue
        rel = p.relative_to(OUTPUT_ROOT)
        if any(part in ('checkpoints', 'nll_chunks', 'gen_chunks') for part in rel.parts):
            continue
        if p.suffix in ('.csv', '.json', '.png', '.jsonl'):
            zf.write(p, arcname=str(rel))
print('Exported:', zip_path, f'({zip_path.stat().st_size / 1e6:.2f} MB)')
display(FileLink(str(zip_path)))
"""


def _collect_py(folder):
    files = {
        p.name: p.read_text(encoding='utf8')
        for p in sorted(folder.glob('*.py'))
        if p.name != 'build.py' and not p.name.startswith('test_')
    }
    for name, src in files.items():
        compile(src, f'{folder.name}/{name}', 'exec')
    return files


def build():
    crb_files = _collect_py(CRB_DIR)
    diag_files = _collect_py(DIAG_DIR)
    version = hashlib.sha256(
        json.dumps(dict(crb=crb_files, diag=diag_files), sort_keys=True).encode()
    ).hexdigest()[:12]

    nb = json.loads((NB_DIR / 'kaggle_router_layer17_train_four.ipynb').read_text(encoding='utf8'))
    setup = ''.join(nb['cells'][1]['source'])
    setup = setup.replace('/kaggle/working/routers_layer17', '/kaggle/working/router_diagnostics_layer17')
    setup = setup.replace('/kaggle/tmp/router-layer17-', f'/kaggle/tmp/diag-{version}-')
    setup += f"""
BUILD_ID = {version!r}
WORK = Path('/kaggle/tmp/diag_data_{version}')
for _pkg_name, _pkg_files in (('internvl_router_crb', {crb_files!r}), ('internvl_router_diagnostics', {diag_files!r})):
    _pkg = SOURCE / _pkg_name
    _pkg.mkdir(exist_ok=True)
    for _fname, _content in _pkg_files.items():
        (_pkg / _fname).write_text(_content, encoding='utf8')
activate_source(SOURCE, packages=('internvl_router_crb', 'internvl_router_diagnostics'))
print('Diagnostics setup complete:', BUILD_ID)
"""

    content = [
        INTRO,
        setup,
        CONFIG,
        '## 0 · Prepare Data, Pinned Frame Split, and MP4 Features',
        PREP,
        '## 1 · Experiment 1 — Monotonicity Analysis',
        EXP1,
        '## 2 · Experiment 2 — Within-template vs. Between-template Variance',
        EXP2,
        '## 3 · Experiment 3 — Template Mean Baseline vs E0 & E1',
        EXP3,
        '## 4 · Experiment 4 — NLL Target Stability (V0–V3, R=1)',
        EXP4,
        '## 5 · Experiment 5 — Within-template Residual Prediction (R0, R1, R2 · MSE)',
        EXP5,
        '## 6 · Download Compact Results ZIP',
        BUNDLE,
    ]

    nb['cells'] = []
    for i, source in enumerate(content):
        is_md = (source.startswith('# ') and i == 0) or source.startswith('## ')
        cell = dict(
            id=f'diag-{i}',
            metadata={},
            cell_type='markdown' if is_md else 'code',
            source=(source.strip() + '\n').splitlines(keepends=True),
        )
        if not is_md:
            compile(source, cell['id'], 'exec')
            cell.update(outputs=[], execution_count=None)
        nb['cells'].append(cell)

    TARGET.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf8')
    print(f'Built {TARGET} ({len(nb["cells"])} cells, build={version})')


if __name__ == '__main__':
    build()
