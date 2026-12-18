"""Cross-score saved layer-17 predictions on both references without fitting another router."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'docs/router-result'
K = np.array([8, 16, 32, 64, 128, 256, 512])


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def token_policy(pred):
    """Common token cost for this diagnostic. Original reports use per-prompt TFLOPs."""
    low, high = 0., 1.
    best_error = np.inf
    for _ in range(60):
        price = (low + high) / 2
        choice = (pred + price * K).argmin(1)
        error = K[choice].mean() - 64
        if abs(error) < best_error:
            best_error, best = abs(error), choice
        if error > 0:
            low = price
        else:
            high = price
    return best


def main():
    predictions, targets, identifiers = {}, {}, {}
    rows = None
    for source in ('gt', 'generation'):
        for loss in ('soft_bce', 'mse'):
            folder = ROOT / source / 'train' / loss
            with np.load(folder / 'offline_test.npz') as data:
                if rows is None:
                    rows = data['rows']
                np.testing.assert_array_equal(data['rows'], rows)
                pred = data['d_hat']
            assert np.isfinite(pred).all() and pred.shape == (len(rows), 7)
            predictions[source + '_' + loss] = pred
            summary = read(folder / 'offline.json')
            selected = np.load(ROOT / source / f'k_{loss}.npy')
            np.testing.assert_array_equal(selected, K[np.load(folder / 'official_classes.npy')])
            assert selected.shape == (16817,)
            print(source, loss, 'official', selected.mean(), np.round([(selected == k).mean()*100 for k in K], 2))
        table = read(ROOT / f'data-router-{source}/router_nll.json')
        items = [table[i] for i in rows]
        identifiers[source] = [(cams, q['Q'], q['A']) for q, cams in items]
        delta = np.array([[q[f'nll_{k}'] - q['nll_ref'] for k in K] for q, _ in items])
        targets[source] = 1 - np.exp(-np.maximum(delta, 0))
        del table
    assert identifiers['gt'] == identifiers['generation']
    logs = [Path(cam['CAM_FRONT']).name.split('__')[0] for cam, _, _ in identifiers['gt']]
    names, groups = np.unique(logs, return_inverse=True)
    print(len(rows), 'questions, logs', len(names), 'frames',len({c['CAM_FRONT'] for c,_,_ in identifiers['gt']}))
    # Paired log bootstrap with the calibrated decisions held fixed.
    weights = np.random.default_rng(42).multinomial(len(names), np.full(len(names), 1/len(names)), size=5000)
    counts = weights @ np.bincount(groups)
    out = []
    for ref, truth in targets.items():
        errors = {}
        for name, pred in predictions.items():
            choice = token_policy(pred)
            d = truth[np.arange(len(rows)), choice]*100
            errors[name] = d
            mse = ((pred-truth)**2).mean()
            if name.startswith(ref+'_'):
                f = ROOT / ref / 'train' / name[len(ref)+1:] / 'offline.json'
                np.testing.assert_allclose(mse, read(f)['test']['mse'], rtol=1e-6)
            out.append(dict(reference=ref, model=name, mean_k=K[choice].mean(), mse=mse,
                            deg_pct=d.mean(), tail_pct=np.sort(d)[-int(len(d)*.05):].mean()))
            print(ref, name, np.round(list(out[-1].values())[2:], 7))
        errors['fixed64'] = truth[:,3]*100
        for first, second in [('gt_soft_bce','generation_soft_bce'),('gt_soft_bce','gt_mse'),
                              ('generation_soft_bce','generation_mse'),('generation_soft_bce','fixed64'),
                              ('gt_soft_bce','fixed64')]:
            diff = errors[first] - errors[second]
            boots = (weights @ np.bincount(groups, weights=diff)) / counts
            print(first, '-', second, round(diff.mean(),4), np.round(np.percentile(boots,[2.5,97.5]),4))
    with (ROOT / 'cross_reference_token64.csv').open('w', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=out[0].keys())
        writer.writeheader()
        writer.writerows(out)


if __name__ == '__main__':
    main()
