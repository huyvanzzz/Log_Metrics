"""True-NLL validation, matched-policy allocation and pinned official scoring."""
import hashlib
import json
from pathlib import Path

import numpy as np

K = np.array([8,16,32,64,128,256,512])
DATASET_SLUG = 'nll-router-generation-16000'
KNOWN_OFFICIAL_SHA = 'c1175b7535dd1a04e24acb05a8ca308793255864562c0916286da3ae7ce51cb2'
KNOWN_LABELS_SHA = 'e65353c1f586bc9a5c9f51c2ec5e39a976179d23cb141878a02c3e2c8b5dbe04'
CAMERAS = ('Front','Front-Left','Front-Right','Back','Back-Left','Back-Right')


def find_nll(explicit='', root='/kaggle/input'):
    base = Path(explicit) if explicit else Path(root)
    if explicit and base.is_file():
        return base
    paths = sorted(base.rglob('router_nll.json'))
    if not explicit:
        preferred = [p for p in paths if DATASET_SLUG in str(p)]
        paths = preferred or paths
        # Distinguish the requested official set from training NLL attachments.
        paths = [p for p in paths if _table_count(p)==16817]
    if len(paths)!=1:
        raise ValueError(f'Attach cunmincut/{DATASET_SLUG} or set NLL_INPUT to its JSON; found {paths}')
    return paths[0]


def _table_count(path):
    try:
        data = json.loads(Path(path).read_text(encoding='utf8'))
        return len(data) if isinstance(data,list) else 0
    except (ValueError,OSError):
        return 0


def load_nll(path, official, *, expected_count=16817, model_identity=None, attention_sha=None):
    """Check every QA/camera in official order; never accept a subset as the full benchmark."""
    path = Path(path)
    raw = path.read_bytes()
    table = json.loads(raw)
    if not isinstance(table,list) or len(table)!=expected_count or len(official)!=expected_count:
        raise ValueError(f'Expected all {expected_count} official QA, not a training set or partial subset')
    nll = np.empty((expected_count,8),np.float64)
    columns = ['nll_ref',*[f'nll_{k}' for k in K]]
    for i,(item,row) in enumerate(zip(table,official,strict=True)):
        if not isinstance(item,list) or len(item)!=2:
            raise ValueError(f'Expected [QA, camera_paths] at row {i}')
        qa,cameras = item
        expected = {'CAM_'+name.upper().replace('-','_'):row['camera_paths'][name] for name in CAMERAS}
        if (row['sample_id']!=f'test-{i}' or row['eval_id']!=i or row['split']!='test'
                or qa.get('Q')!=row['question'] or qa.get('A')!=row['answer'] or cameras!=expected):
            raise ValueError(f'NLL/official question, answer, camera or order mismatch at row {i}')
        try:
            nll[i] = [qa[key] for key in columns]
        except (KeyError,TypeError,ValueError) as exc:
            raise ValueError(f'Missing or invalid NLL at row {i}') from exc
    if not np.isfinite(nll).all() or (nll<0).any():
        raise ValueError('NLL must be finite and nonnegative')
    sha = hashlib.sha256(raw).hexdigest()
    canonical = hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()
    label_sha = hashlib.sha256(nll.astype('<f8').tobytes()).hexdigest()
    export = path.with_name('export.json')
    if export.exists() and json.loads(export.read_text(encoding='utf8'))['sha256'] not in (sha,canonical):
        raise ValueError('NLL export checksum differs')
    manifest = path.with_name('manifest.json')
    policy = None
    if manifest.exists():
        receipt = json.loads(manifest.read_text(encoding='utf8'))
        policy = receipt.get('policy',{})
        if policy.get('reference_source')!='full_generation' or policy.get('target_layers')!=[17]:
            raise ValueError('Expected generation-reference NLL at Layer 17')
        if policy.get('model') is not None and model_identity is not None and policy['model']!=model_identity:
            raise ValueError('NLL model differs from generation model')
        if policy.get('targets_sha256') and attention_sha and policy['targets_sha256']!=attention_sha:
            raise ValueError('NLL attention differs from official Layer-17 token ranking')
    known = canonical==KNOWN_OFFICIAL_SHA or label_sha==KNOWN_LABELS_SHA
    verified = bool(policy) or known
    if not verified:
        raise ValueError('NLL is not the known official export and has no original generation manifest; attach manifest.json/export.json')
    audit = dict(count=expected_count,path=str(path),sha256=sha,canonical_sha256=canonical,
                 labels_sha256=label_sha,known_official_export=known,manifest_present=manifest.exists(),
                 provenance_verified=verified,source='measured full-generation NLL; hindsight oracle',
                 model=None if policy is None else policy.get('model'),
                 negative_delta_fraction=float((nll[:,1:]<nll[:,:1]).mean()))
    return nll,audit


def degradation(nll):
    values = np.asarray(nll,np.float64)
    if values.ndim!=2 or values.shape[1]!=8 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Expected finite nonempty [QA,8] NLL columns (full, K=8..512)')
    return -np.expm1(-np.maximum(values[:,1:]-values[:,:1],0))


def allocate(nll, prompt_lengths, budget):
    from internvl_router_reg.policy import cost_matrix,calibrate_lambda
    if not 8<=budget<=512:
        raise ValueError('Budget outside [8,512]')
    truth = degradation(nll)
    prompts = np.asarray(prompt_lengths)
    if prompts.shape!=(len(truth),) or not np.isfinite(prompts).all() or (prompts<1536).any():
        raise ValueError('Expected native full-prompt lengths for every QA')
    costs = cost_matrix(prompts)
    fit = calibrate_lambda(truth,costs,budget)
    classes = fit.pop('classes')
    if not fit['reached']:
        raise ValueError(f'Oracle mean K not reached: {fit}')
    measured = truth[np.arange(len(truth)),classes]
    fit.update(policy='true NLL degradation + lambda * LLM prefill TFLOPs',
               oracle_kind='label-aware lambda allocation; not certified MILP / answer-quality oracle',
               router_tflops=0.,total_tflops=float(costs[np.arange(len(truth)),classes].mean()),
               measured_deg_pct=float(measured.mean()*100),
               histogram={str(k):int((K[classes]==k).sum()) for k in K})
    return classes,fit


def score(work, output, name):
    from internvl_benchmark.store import atomic_json,digest,read_json
    from internvl_router.bench_worker import configuration_plan
    from internvl_router.state import BenchmarkStore
    from drivevqa_eval.score import score_rows
    root = Path(output)/name
    run = read_json(root/'config.json')
    _,_,ks,batches = configuration_plan(root,run,name)
    store = BenchmarkStore(root,run,name,batches)
    records = store.finalized_rows()
    if (len(records)!=16817 or [r['eval_id'] for r in records]!=list(range(16817))
            or not np.array_equal([r['k'] for r in records],ks)):
        raise ValueError('Official coverage, order or selected K differs')
    if any(r['stop_reason'] not in ('eos','length') or r['generated_length']!=len(r['generated_ids'])
           or r['generated_length']>512 for r in records):
        raise ValueError('Invalid natural generation')
    scored = score_rows(records)
    if scored['acc']['overall']['count']!=7525:
        raise ValueError('Official ACC coverage differs')
    allocation = read_json(root/'lambda.json')
    if run['policy']['checkpoint']!=allocation['nll_sha256']:
        raise ValueError('NLL identity differs from selection plan')
    scored.update(variant=name,mean_k=float(ks.mean()),total_tflops=allocation['total_tflops'],router_tflops=0.,
                  measured_nll_deg_pct=allocation['measured_deg_pct'],allocation=allocation,
                  predictions_sha256=digest(store.folder/'predictions.jsonl'))
    atomic_json(root/'scores.json',scored)
    return scored


def plot_pareto(nll, prompt_lengths, allocations, output):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from internvl_router_reg.policy import cost_matrix
    truth = degradation(nll)
    cost = cost_matrix(prompt_lengths)
    rows = np.arange(len(truth))
    records = []
    for lam in np.r_[0.,np.geomspace(1e-6,1e3,160)]:
        cls = (truth+lam*cost).argmin(1)
        records.append(dict(variant='True NLL oracle',mean_k=float(K[cls].mean()),
                            total_tflops=float(cost[rows,cls].mean()),deg_pct=float(truth[rows,cls].mean()*100)))
    fixed = [dict(variant='Hard top-K',mean_k=int(k),total_tflops=float(cost[:,j].mean()),
                  deg_pct=float(truth[:,j].mean()*100)) for j,k in enumerate(K)]
    fig,axes = plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
    for ax,xlabel,key in zip(axes,('Mean TFLOPs / QA (LLM prefill; no router)','Actual mean visual tokens K'),('total_tflops','mean_k')):
        seq = sorted(records,key=lambda r:r[key])
        ax.plot([r[key] for r in seq],[r['deg_pct'] for r in seq],color='#078b63',label='True NLL oracle (lambda sweep)')
        ax.plot([r[key] for r in fixed],[r['deg_pct'] for r in fixed],'^--',color='#475569',label='Hard top-K')
        for name,fit in allocations.items():
            ax.scatter(fit[key],fit['measured_deg_pct'],s=65,zorder=5,label=name)
        if key=='mean_k':
            ax.set_xscale('log',base=2)
            ax.set_xticks(K,labels=[str(k) for k in K])
        ax.set(xlabel=xlabel,ylabel='Measured NLL degradation (%)')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('Official-set measured-NLL Pareto (diagnostic, not generated-answer accuracy)')
    output = Path(output)
    fig.savefig(output/'nll_pareto.png',dpi=160)
    plt.close(fig)
    with (output/'nll_pareto.csv').open('w',encoding='utf8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records+fixed)
    return output/'nll_pareto.png'
