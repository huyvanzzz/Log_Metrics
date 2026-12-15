"""Offline router report, benchmark scoring/FLOPs report and figures."""
import csv
import io
from pathlib import Path
import time
import numpy as np
from internvl_benchmark.store import _atomic, atomic_json, digest, identity, read_json, read_jsonl
from .config import K_VALUES, LOSSES
from .flops import mean_flops
from .state import BenchmarkStore, read_run


def _dataset(root):
    from .data import load_dataset
    return load_dataset(Path(root) / 'prepared', verify=False)


def train_complete(root, run, loss):
    folder = Path(root) / 'train' / loss
    done = folder / 'training_complete.json'
    if not done.exists() or not (folder / 'offline.json').exists() or not (folder / 'official_classes.npy').exists():
        return False
    return read_json(done)['fingerprint'] == run['identities']['train'][loss]


def offline_summary(root):
    """One row per loss from the best checkpoint's internal val/test evaluation (+ fixed-K/oracle references)."""
    root = Path(root)
    run = read_run(root)
    rows, detail = [], {}
    for loss in LOSSES:
        if not train_complete(root, run, loss):
            raise ValueError(f'{loss} training is incomplete')
        offline = read_json(root / 'train' / loss / 'offline.json')
        detail[loss] = offline
        for split in ('val', 'test'):
            m = offline[split]
            rows.append(dict(loss=loss, split=split, best_epoch=offline['best']['epoch'], mae=m['mae'], accuracy=m['accuracy'],
                             under_budget=m['under_budget_rate'], mean_k=m['router']['mean_k'], deg_pct=m['router']['deg_pct'],
                             cvar95_pct=m['router']['cvar95_pct'], router_mflops=m['router']['flops']['router'] / 1e6,
                             llm_tflops=m['router']['flops']['llm'] / 1e12, total_tflops=m['router']['flops']['total'] / 1e12,
                             ratio_to_base=m['router']['flops']['ratio_to_base'], oracle_mean_k=m['oracle']['mean_k'],
                             oracle_deg_pct=m['oracle']['deg_pct']))
    return rows, detail


def _csv(path, rows):
    output = io.StringIO()
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    _atomic(path, lambda stream: stream.write(output.getvalue()))


def offline_report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path(root)
    rows, detail = offline_summary(root)
    folder = root / 'report'
    folder.mkdir(exist_ok=True)
    atomic_json(folder / 'offline_summary.json', dict(rows=rows, detail={l: {k: v for k, v in d.items() if k != 'history'} for l, d in detail.items()}))
    _csv(folder / 'offline_summary.csv', rows)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for loss, d in detail.items():
        h = d['history']
        epochs = [r['epoch'] for r in h]
        axes[0].plot(epochs, [r['val_mae'] for r in h], marker='o', label=loss)
        axes[1].plot(epochs, [r['val_mean_k'] for r in h], marker='o', label=loss)
        axes[2].plot(epochs, [r['val_deg_pct'] for r in h], marker='o', label=loss)
    for ax, title in zip(axes, ('val MAE (class steps)', 'val mean K', 'val deg %')):
        ax.set_title(title)
        ax.set_xlabel('epoch')
        ax.legend()
    fig.tight_layout()
    fig.savefig(folder / 'curves.png', dpi=130)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, split in zip(axes, ('val', 'test')):
        reference = next(iter(detail.values()))[split]
        ax.plot([reference['fixed_k'][str(k)]['flops']['total'] / 1e12 for k in K_VALUES],
                [reference['fixed_k'][str(k)]['deg_pct'] for k in K_VALUES], 'k--o', label='fixed K')
        ax.scatter([reference['oracle']['flops']['total'] / 1e12], [reference['oracle']['deg_pct']], marker='*', s=140, c='gold', edgecolors='k', label='oracle')
        for loss, d in detail.items():
            sweep = d['sweep'][split]
            ax.plot([s['flops']['total'] / 1e12 for s in sweep], [s['deg_pct'] for s in sweep], marker='s', label=f'{loss} (threshold sweep)')
            m = d[split]['router']
            ax.scatter([m['flops']['total'] / 1e12], [m['deg_pct']], s=90, edgecolors='k', zorder=5)
        ax.set_xlabel('mean TFLOPs (router + LLM prefill)')
        ax.set_ylabel('mean degradation %')
        ax.set_title(f'internal {split}: Pareto')
        ax.legend()
    fig.tight_layout()
    fig.savefig(folder / 'pareto.png', dpi=130)
    plt.close(fig)
    fig, axes = plt.subplots(1, len(detail), figsize=(5.5 * len(detail), 4.8))
    for ax, (loss, d) in zip(np.atleast_1d(axes), detail.items()):
        c = np.asarray(d['test']['confusion'], dtype=float)
        ax.imshow(c / np.maximum(c.sum(1, keepdims=True), 1), vmin=0, vmax=1, cmap='Blues')
        ax.set_xticks(range(7), K_VALUES)
        ax.set_yticks(range(7), K_VALUES)
        ax.set_xlabel('predicted K')
        ax.set_ylabel('target K')
        ax.set_title(f'{loss}: row-normalised, internal test')
    fig.tight_layout()
    fig.savefig(folder / 'confusion.png', dpi=130)
    plt.close(fig)
    return rows


def benchmark_complete(root, run, loss, plan):
    from .state import config_complete
    return config_complete(root, run, loss, plan)


def _scorer_identity():
    from internvl_benchmark.scoring import _identity
    return _identity()


def score_benchmark(root, *, scorer=None, per_k=True):
    """Metrics (overall and per K), mean prefill FLOPs from the router onwards, inference statistics."""
    from .bench_worker import configuration_plan
    from internvl_sum24.reporting import inference_statistics
    root = Path(root)
    run = read_run(root)
    dataset = _dataset(root)
    arrays, cells = dataset['arrays'], dataset['meta']['cells']
    if scorer is None:
        from internvl_benchmark.scoring import score_rows
        scorer, scorer_identity = score_rows, _scorer_identity()
    else:
        scorer_identity = dict(fixture_scorer=True)
    qtokens = np.diff(arrays['test_q_offsets'])
    results = []
    for loss in LOSSES:
        rows, order, ks, plan = configuration_plan(root, run, loss)
        store = BenchmarkStore(root, run, loss, plan)
        records = store.finalized_rows()
        folder = store.folder
        policy = dict(predictions_sha256=digest(folder / 'predictions.jsonl'), scorer=scorer_identity, per_k=per_k, report_code=digest(Path(__file__)))
        file = folder / 'metrics.json'
        if file.exists() and read_json(file).get('policy') == policy:
            value = read_json(file)
        else:
            started = time.monotonic()
            overall = scorer(records, expected_count=len(records))
            by_k = {}
            if per_k:
                for k in K_VALUES:
                    subset = [r for r in records if r['k'] == k]
                    if subset:
                        by_k[str(k)] = dict(count=len(subset), metrics=scorer(subset, expected_count=len(subset))['metrics'])
            value = dict(policy=policy, overall=overall, by_k=by_k, seconds=time.monotonic() - started)
            atomic_json(file, value)
        prompt = np.array([len(r['input_ids']) for r in rows])
        flops = mean_flops(prompt, np.asarray(ks), qtokens, cells=cells)
        batches = [store.load(b) for b in range(len(plan))]
        timing = read_json(folder / 'timing.json') if (folder / 'timing.json').exists() else None
        if timing and timing.get('fingerprint') != store.fingerprint:
            raise ValueError('Benchmark timing identity mismatch')
        stats = inference_statistics(records, batches, timing)
        detail = dict(configuration=loss, mean_k=float(np.mean(ks)), k_histogram={str(k): int((np.asarray(ks) == k).sum()) for k in K_VALUES},
                      flops=flops, flops_note='prefill only; router + pruned LLM; ViT/connector excluded; 2 FLOPs per multiply-add',
                      **stats, **value['overall']['metrics'])
        atomic_json(folder / 'inference.json', dict(fingerprint=store.fingerprint, detail=detail))
        results.append(detail)
        results[-1]['_by_k'] = value['by_k']
    report = root / 'report'
    report.mkdir(exist_ok=True)
    public = [{k: v for k, v in r.items() if not k.startswith('_')} for r in results]
    atomic_json(report / 'benchmark_scores.json', dict(identities=run['identities']['benchmark'], results=public,
                                                       by_k={r['configuration']: r['_by_k'] for r in results}))
    flat = [dict(configuration=r['configuration'], mean_k=r['mean_k'], total_tflops=r['flops']['total'] / 1e12,
                 ratio_to_base=r['flops']['ratio_to_base'], **{k: v for k, v in r.items() if k in (
                     'BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4', 'METEOR', 'ROUGE-L', 'CIDEr', 'questions_per_second', 'mean_generated_length')})
            for r in results]
    _csv(report / 'benchmark_summary.csv', flat)
    return public


def attach_baselines(root, baseline_input):
    """Optional: append previously measured base / fixed-K rows (a scores.json of an earlier benchmark) for comparison."""
    path = Path(baseline_input)
    path = path / 'scores.json' if path.is_dir() else path
    rows = read_json(path)['results']
    root = Path(root)
    current = read_json(root / 'report' / 'benchmark_scores.json')['results']
    keep = ('configuration', 'BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4', 'METEOR', 'ROUGE-L', 'CIDEr', 'questions_per_second', 'mean_generated_length')
    table = [{k: r.get(k) for k in keep} | dict(source='baseline') for r in rows] + [{k: r.get(k) for k in keep} | dict(source='router') for r in current]
    _csv(root / 'report' / 'comparison.csv', table)
    return table


def figures_benchmark(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path(root)
    scores = read_json(root / 'report' / 'benchmark_scores.json')
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.38
    for i, r in enumerate(scores['results']):
        counts = [r['k_histogram'][str(k)] for k in K_VALUES]
        ax.bar(np.arange(len(K_VALUES)) + (i - .5) * width, counts, width, label=f"{r['configuration']} (mean K {r['mean_k']:.1f})")
    ax.set_xticks(range(len(K_VALUES)), K_VALUES)
    ax.set_xlabel('K chosen by the router')
    ax.set_ylabel('official test questions')
    ax.legend()
    fig.tight_layout()
    fig.savefig(root / 'report' / 'k_histogram.png', dpi=130)
    plt.close(fig)
