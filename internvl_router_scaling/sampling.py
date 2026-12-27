"""Nested QA cohorts. No attention, loss, question length, validation or test label enters the draw."""
import csv
from pathlib import Path
import re
import numpy as np

from internvl_benchmark.store import atomic_json, digest, read_json

RATES = (30,50,80,100)
MODELS = ('E0','E1')


def apportion(sizes, total, lower, rng):
    """Largest remainders, with previous counts as lower bounds; seed resolves ties."""
    ideal = sizes * total / sizes.sum()
    counts = np.maximum(np.floor(ideal).astype(int), lower)
    left = int(total - counts.sum())
    order = rng.permutation(len(sizes))
    available = order[counts[order] < sizes[order]]
    if not 0 <= left <= len(available):
        raise ValueError('Inconsistent nested quotas')
    priority = np.argsort(-(ideal - counts)[available], kind='stable')
    counts[available[priority[:left]]] += 1
    if counts.sum() != total or (counts > sizes).any() or (counts < lower).any():
        raise ValueError('Quota or nesting error')
    return counts


def nested(records, split, seed=42):
    if len(records) != len(split):
        raise ValueError('QA count differs from the split')
    train = np.flatnonzero(split == 0)
    tasks = np.array([records[i]['qtype'] for i in train])
    # Match the CRB template_id normalisation; question text only.
    terms = np.array([re.sub(r'<[^>]+>', '<object>', records[i]['question']).strip().lower() for i in train])
    rng = np.random.default_rng(seed)
    labels, groups, sizes = np.unique(tasks, return_inverse=True, return_counts=True)
    strata = []
    for task in range(len(labels)):
        ix = np.flatnonzero(groups == task)
        names, tids, freq = np.unique(terms[ix], return_inverse=True, return_counts=True)
        order = rng.permutation(len(ix))
        local = order[np.argsort(tids[order], kind='stable')]
        members = np.split(train[ix[local]], np.cumsum(freq)[:-1])
        strata.append((names, freq, members))
    previous = np.zeros_like(sizes)
    minimum = [np.zeros_like(freq) for _,freq,_ in strata]
    cohorts, task_table, templates, summary = {}, [], [], []
    for pct in RATES:
        total = (len(train)*pct + 50)//100
        allocated = apportion(sizes, total, previous, rng)
        chosen, errors, covered = [], [], 0
        for j,(names, freq, members) in enumerate(strata):
            quota = apportion(freq, allocated[j], minimum[j], rng)
            minimum[j] = quota
            covered += int((quota > 0).sum())
            task_table.append(dict(rate=pct, qtype=str(labels[j]), count=int(allocated[j]),
                                   full=int(sizes[j]), share=100*allocated[j]/total,
                                   full_share=100*sizes[j]/len(train),
                                   diff_pp=100*(allocated[j]/total - sizes[j]/len(train))))
            for name,n,ids,k in zip(names,freq,members,quota,strict=True):
                chosen.extend(ids[:k])
                err = k/total - n/len(train)
                errors.append(err)
                templates.append(dict(rate=pct, qtype=str(labels[j]), template=str(name),
                                      count=int(k), full=int(n), expected=float(allocated[j]*n/sizes[j]),
                                      diff_pp=100*err))
        rows = np.sort(np.asarray(chosen, np.int64))
        if (len(rows) != total or len(np.unique(rows)) != total or np.any(split[rows] != 0)
                or (cohorts and not np.isin(cohorts[max(cohorts)],rows).all())):
            raise ValueError('Subset size, nesting or train membership mismatch')
        cohorts[pct] = rows
        previous = allocated
        summary.append(dict(rate=pct, questions=total, templates=covered,
                            frames=len({records[i]['frame_key'] for i in rows}),
                            max_task_pp=float(100*max(abs(allocated/total-sizes/len(train)))),
                            joint_tv_pct=float(50*np.abs(errors).sum()), max_joint_pp=float(100*max(map(abs,errors)))))
    np.testing.assert_array_equal(cohorts[100], train)
    return cohorts, task_table, templates, summary


def csv_table(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(output, records, split, seed=42):
    from internvl_router_crb.data import NLL_SHA
    folder = Path(output)/'sampling'
    folder.mkdir(exist_ok=True, parents=True)
    cohorts, tasks, detail, summary = nested(records, split, seed)
    meta = dict(nll=NLL_SHA, sampling_seed=seed, train_size=len(cohorts[100]))
    files = {f'train_{p}': ids for p,ids in cohorts.items()}
    files.update(val=np.flatnonzero(split==1), test=np.flatnonzero(split==2))
    for name, ids in files.items():
        path = folder/f'{name}.npy'
        if path.exists() and not np.array_equal(np.load(path,allow_pickle=False),ids):
            raise ValueError('Saved QA IDs differ. Choose a fresh output folder.')
        if not path.exists():
            np.save(path,ids)
        meta[name] = digest(path)
    manifest = folder/'manifest.json'
    if manifest.exists() and read_json(manifest) != meta:
        raise ValueError('Sampling provenance mismatch')
    atomic_json(manifest, meta)
    csv_table(folder/'question_types.csv', tasks)
    csv_table(folder/'templates.csv', detail)
    csv_table(folder/'coverage.csv', summary)
    return summary


def materialize(work, output, rate):
    """Preserve dataset row numbers, mask unused QA with -1, share the pooled frame bank."""
    import os
    import shutil
    from internvl_router.data import load_dataset, save_dataset
    from internvl_router_crb.reference import SPLIT
    if rate not in RATES:
        raise ValueError('Unknown train percentage')
    folder, run = work/f'p{rate}', output/f'p{rate}'
    folder.mkdir(exist_ok=True, parents=True)
    run.mkdir(exist_ok=True, parents=True)
    dataset = load_dataset(work)
    a = dataset['arrays']
    np.testing.assert_array_equal(a['split'], SPLIT)
    path = output/'sampling'/f'train_{rate}.npy'
    ids = np.load(path, allow_pickle=False)
    meta = read_json(output/'sampling'/'manifest.json')
    if digest(path) != meta[f'train_{rate}'] or np.any(SPLIT[ids]!=0):
        raise ValueError('Invalid QA selection')
    actual = np.asarray(SPLIT, dtype=np.int16).copy()
    actual[actual==0] = -1
    actual[ids] = 0
    np.testing.assert_array_equal(np.flatnonzero(actual==0), ids)
    for value in (1,2):
        np.testing.assert_array_equal(np.flatnonzero(actual==value),np.flatnonzero(SPLIT==value))
    a['split'] = actual
    save_dataset(folder, a, dataset['embedding'], dataset['vocab'], dataset['meta'])
    pooled = folder/'pooled.npy'
    if not pooled.exists():
        try:
            os.link(work/'pooled.npy', pooled)
        except OSError:
            shutil.copyfile(work/'pooled.npy', pooled)
    if not pooled.samefile(work/'pooled.npy') and digest(pooled) != digest(work/'pooled.npy'):
        raise ValueError('Different pooled inputs')
    np.save(run/'split.npy', actual)
    atomic_json(run/'inputs_meta.json',dict(read_json(output/'inputs_meta.json'),split=digest(run/'split.npy'),
                                          qa_sha=meta[f'train_{rate}'], rate=rate))
    atomic_json(folder/'version.json',read_json(output/'version.json'))
    return folder, run
