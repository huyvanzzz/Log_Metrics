# One Kaggle cell after Question-Guided Router training. Uses the original MP4 data.
def run_cost_sweep():
    import json, os, sys, subprocess, hashlib, threading
    from pathlib import Path
    from concurrent.futures import ThreadPoolExecutor
    import torch, numpy as np, pandas as pd
    import matplotlib.pyplot as plt
    from IPython.display import display, Image, FileLink
    from internvl_benchmark.store import atomic_json, read_json, digest
    from internvl_router.config import K_VALUES
    from internvl_router.data import load_dataset
    from internvl_router.labels import degradation
    from internvl_router_reg.losses import predict_numpy
    from internvl_router_reg.metrics import policy_summary, fixed_curve, gain_vs_fixed, oracle_sweep, r2_per_k
    from internvl_router_reg.policy import calibrate_lambda, cost_matrix, choose
    from internvl_router_reg.config import SWEEP_LAMBDAS

    from internvl_benchmark.store import identity
    alphas = [.1,.25,.5,1.0]
    targets = [16,32,64,128]
    prev = OUTPUT_ROOT/'loss_mp4_L0_L4'
    out = OUTPUT_ROOT/'cost_mp4_L0_L3_L5_L6'
    out.mkdir(exist_ok=True)
    count = min(2,torch.cuda.device_count())
    if not count:
        raise RuntimeError('Enable a Kaggle GPU')
    program = r"""
import numpy as np
import torch, types
import torch.nn.functional as F
from filelock import FileLock
from internvl_router import checkpoint
from internvl_router.training import precision, seed_everything, predict_logits
from internvl_router.labels import degradation
from internvl_router_reg.training import train
from internvl_router_reg.losses import predict_numpy
from internvl_router_reg.metrics import policy_summary, fixed_curve, gain_vs_fixed, r2_per_k
from internvl_router_reg.policy import cost_matrix, calibrate_lambda
from internvl_benchmark.store import read_json, atomic_json, digest, identity

def hybrid(z,packed,prices,T,alpha):
    y,c = packed.float().split(7,dim=1)
    reg = F.binary_cross_entropy_with_logits(z.float(),y)
    penalty = prices[None,:,None]*c[:,None,:]
    prob = torch.softmax(-(z.float().sigmoid()[:,None,:]+penalty)/T,dim=-1)
    alloc = (prob*(y.detach()[:,None,:]+penalty)).sum(-1).mean()
    return reg+alpha*alloc,dict(loss_reg=reg,loss_alloc=alloc)

def run():
    precision()
    recipe = study.training.RECIPE10
    seed_everything(recipe['seed'])
    folder = out/name
    folder.mkdir(exist_ok=True)
    spec = config['runs'][name]
    device = 'cuda:0'
    data = study.training.Inputs(work,'E1',device)
    a = data.a
    model = study.model.make_model('E1',study.data.MAX_Q).to(device)
    tr,val,test = [np.flatnonzero(a['split']==i) for i in range(3)]
    sig = identity(dict(config=config,name=name))
    def save_predictions(split,rows):
        logits = predict_logits(model,data.batch,rows)
        np.savez_compressed(folder/(split+'.npz'),rows=rows,logits=logits)
        return predict_numpy(logits)

    if mode=='test':
        lock = read_json(out/'locked.json')
        best = read_json(folder/'selected.json')
        if best!=lock['models'][name] or lock['config']!=config or best['sha']!=digest(folder/'selected.pt'):
            raise ValueError('Locked validation selection changed')
        model.load_state_dict(torch.load(folder/'selected.pt',map_location='cpu',weights_only=True))
        model.eval()
        save_predictions('test',test)
        return

    prompt = a['prompt_length'][val]
    lengths = np.diff(a['q_offsets'])[val]
    delta = a['delta'][val]
    fixed = fixed_curve(delta,prompt,lengths,cells=16)
    def assess(epoch,train_stats):
        z = predict_logits(model,data.batch,val)
        p = predict_numpy(z)
        fit = calibrate_lambda(p,cost_matrix(prompt),64)
        r = policy_summary(fit['classes'],delta,prompt,lengths,cells=16)
        study.metrics.update_cost(r['flops'],study.metrics.router_cost('E1',lengths).mean())
        y = degradation(delta)
        bce = float((np.logaddexp(0.,z.astype(float))-z.astype(float)*y).mean())
        mse = float(np.mean((p-y)**2))
        gain = gain_vs_fixed(r,fixed)
        denom = float(np.square(y-y.mean()).sum())
        valid_r2 = np.asarray(r2_per_k(p,y))
        valid_r2 = valid_r2[np.isfinite(valid_r2)]
        row = dict(epoch=epoch,lam=float(fit['lam']),mean_k=r['mean_k'],deg_pct=r['deg_pct'],
                   cvar95_pct=r['cvar95_pct'],gain_vs_fixed_pct=gain,tflops=r['flops']['total']/1e12,
                   reached=abs(r['mean_k']-64)<=1,soft_bce=bce,mse=mse,mae=float(np.abs(p-y).mean()),
                   global_r2=float(1-np.square(p-y).sum()/denom) if denom else None,
                   mean_r2=float(valid_r2.mean()) if len(valid_r2) else None,**train_stats)
        atomic_json(folder/f'val_{epoch:02}.json',row)
        print(name,epoch,'val Cost-aware K %.3f deg %.5f%% BCE %.6f'%(r['mean_k'],r['deg_pct'],bce),flush=True)
        return dict(loss=bce,mse=mse,deg_pct=r['deg_pct'],gain_pct=gain,mean_k=r['mean_k'])

    epochs = range(1,recipe['epochs']+1)
    if name in ('L0','L3'):
        src = out.parent/config['sources'][name]['dir']
        for epoch in epochs:
            path = src/'checkpoints'/f'epoch_{epoch:02}.pt'
            if digest(path)!=config['sources'][name]['hashes'][epoch-1]:
                raise ValueError(f'Changed snapshot {path}')
            state = torch.load(path,map_location='cpu',weights_only=True)
            if state['epoch']!=epoch or state['fingerprint']!=config['sources'][name]['fp']:
                raise ValueError(f'Incompatible snapshot {path}')
            model.load_state_dict(state['model'])
            model.eval()
            assess(epoch,{})
    else:
        # Prices fixed before training using only the reselected L0 validation predictions.
        prices = torch.tensor(config['prices'][spec['family']],dtype=torch.float32,device=device)
        src = folder
        sums = {}
        def criterion(z,y):
            loss,stats = hybrid(z,y,prices,config['temperature'],spec['alpha'])
            for key,value in dict(total_loss=loss,**stats).items():
                sums[key] = sums.get(key,0.)+value.detach().double()*len(y)
            return loss
        latest = folder/'checkpoints/latest.pt'
        epoch = checkpoint.load(latest)['epochs_done'] if latest.exists() else 0
        def validate(m):
            nonlocal epoch
            epoch += 1
            stats = {k:float(v/len(tr)) for k,v in sums.items()}
            sums.clear()
            result = assess(epoch,stats)
            checkpoint.atomic_save(dict(model=m.state_dict(),fingerprint=sig,epoch=epoch),
                                   folder/'checkpoints'/f'epoch_{epoch:02}.pt')
            return result
        # Same pinned optimizer, batching, RNG, scheduler and resume loop. Private loss factory.
        loop = types.FunctionType(train.__code__,dict(train.__globals__,loss_fn=lambda _:criterion))
        loop.__kwdefaults__ = train.__kwdefaults__
        loop(folder,loss_name=name,model=model,batch_fn=data.batch,train_rows=tr,
             train_targets=np.column_stack([degradation(a['delta'][tr]),cost_matrix(a['prompt_length'][tr])]),evaluate=validate,recipe=recipe,fingerprint=sig)

        # The pinned trainer also emits an auxiliary MSE file. Only selected.pt is deployed.
        aux = folder/'checkpoints/best.pt'
        if aux.exists():
            aux.replace(folder/'checkpoints/auxiliary_mse.pt')
    history = [read_json(folder/f'val_{e:02}.json') for e in epochs]
    eligible = [h for h in history if h['reached']]
    if not eligible:
        atomic_json(folder/'selected.json',dict(validation=None))
        if name in ('L0','L3'):
            raise ValueError(f'{name} did not reach K64 +/- 1 on validation')
        return
    best = min(eligible,key=lambda h:(h['deg_pct'],h['cvar95_pct'],-h['gain_vs_fixed_pct'],
                                       abs(h['mean_k']-64),h['tflops'],h['epoch']))
    state = torch.load(src/'checkpoints'/('epoch_%02d.pt'%best['epoch']),weights_only=True,map_location='cpu')
    model.load_state_dict(state['model'])
    model.eval()
    checkpoint.atomic_save(model.state_dict(),folder/'selected.pt')
    p = save_predictions('val',val)
    thresholds = {}
    for k in config['targets']:
        fit = calibrate_lambda(p,cost_matrix(prompt),k)
        thresholds[str(k)] = dict(lam=float(fit['lam']),mean_k=float(fit['mean_k']),reached=bool(fit['reached']))
    assert thresholds['64']['lam']==best['lam']
    atomic_json(folder/'selected.json',dict(epoch=best['epoch'],thresholds=thresholds,
                sha=digest(folder/'selected.pt'),validation=best))

with FileLock(str(out/(name+'.lock')),timeout=0):
    run()
"""
    worker = BOOT + """
mode,work,out,name = sys.argv[1:]
work,out = Path(work),Path(out)
modules,config,program = json.load(sys.stdin)
study = install_qg(modules)
exec(program)
"""
    compile(program,'loss-worker','exec')
    recipe = study.training.RECIPE10
    old = read_json(prev/'config.json')
    if (old['recipe']!=recipe or old['dataset']!=digest(TRAIN/'manifest.json')
        or old['inputs']!=digest(OUTPUT_ROOT/'inputs_meta.json') or old['temps']['L3']!=.005
        or old['alpha']!=.5 or old['tau']!=.95 or old['lambda_cost']!=.05):
        raise ValueError('Need the original L0/L3 run on this MP4 dataset and recipe.')
    sources = {}
    for n in ('L0','L3'):
        use_e1 = n=='L0' and bool(old['reuse'])
        src = OUTPUT_ROOT/'E1' if use_e1 else prev/n
        paths = [src/'checkpoints'/f'epoch_{e:02}.pt' for e in range(1,recipe['epochs']+1)]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError('Need all epoch snapshots to reselect. Missing '+missing[0])
        hashes = [digest(p) for p in paths]
        if use_e1:
            if old['reuse']!=hashes:
                raise ValueError('E1 snapshots differ from L0')
            fp = read_json(src/'offline.json')['meta']['fingerprint']
        else:
            fp = identity(dict(config=old,name=n))
        sources[n] = dict(dir=src.relative_to(OUTPUT_ROOT).as_posix(),hashes=hashes,fp=fp)
    runs = dict(L0=dict(family='L0',alpha=0.),L3=dict(family='L3',alpha=.5))
    for alpha in alphas:
        for family in ('L5','L6'):
            runs[f'{family}_a{alpha:g}'] = dict(family=family,alpha=alpha)
    config = dict(runs=runs,temperature=.005,targets=targets,recipe=recipe,sources=sources,
                  dataset=old['dataset'],inputs=old['inputs'],selection='Cost-aware val K64 +/- 1',
                  code=hashlib.sha256((worker+program+json.dumps(MODULES,sort_keys=True)).encode()).hexdigest())
    if (out/'setup.json').exists() and read_json(out/'setup.json')!=config:
        raise ValueError('Setup changed. Set a new output folder for this sweep.')
    atomic_json(out/'setup.json',config)
    def launch(mode,names):
        payload = json.dumps([MODULES,config,program]).encode()
        stop = threading.Event()
        def queue(slot,names):
            for name in names:
                if stop.is_set():
                    return
                print(mode,name,'GPU',slot,flush=True)
                env = dict(os.environ,PYTHONPATH=str(SOURCE),CUDA_VISIBLE_DEVICES=str(slot),PYTHONUNBUFFERED='1')
                path = out/f'{mode}_{name}.log'
                with path.open('w',encoding='utf8') as log:
                    proc = subprocess.Popen([sys.executable,'-c',worker,mode,str(TRAIN),str(out),name],
                        cwd=SOURCE,env=env,stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT)
                    try:
                        proc.stdin.write(payload)
                        proc.stdin.close()
                        last = ''
                        while proc.poll() is None:
                            if stop.wait(3):
                                return
                            lines = path.read_text(errors='replace').splitlines()
                            if lines and lines[-1]!=last:
                                last = lines[-1]
                                print(last,flush=True)
                        if proc.returncode:
                            raise RuntimeError(path.read_text(errors='replace')[-3500:])
                    except BaseException:
                        stop.set()
                        raise
                    finally:
                        if proc.poll() is None:
                            proc.terminate()
                            proc.wait()
        queues = [names[i::count] for i in range(count)]
        with ThreadPoolExecutor(count) as pool:
            jobs = [pool.submit(queue,i,names) for i,names in enumerate(queues)]
            try:
                for job in jobs:
                    job.result()
            finally:
                stop.set()

    launch('validation',['L0','L3'])
    l0 = read_json(out/'L0/selected.json')['thresholds']
    config['prices'] = dict(L5=[l0['64']['lam']],L6=[l0[str(k)]['lam'] for k in targets])
    print('Training prices in degradation per TFLOP:',config['prices'])
    for k in targets:
        if not l0[str(k)]['reached']:
            print('L0 nearest calibration for',k,l0[str(k)])
    atomic_json(out/'config.json',config)
    launch('validation',list(runs)[2:])
    def rank(h):
        return (h['deg_pct'],h['cvar95_pct'],-h['gain_vs_fixed_pct'],abs(h['mean_k']-64),h['tflops'],h['epoch'])
    results = {n:read_json(out/n/'selected.json') for n in runs}
    hist = pd.DataFrame([dict(run=n,**runs[n],**read_json(out/n/f'val_{e:02}.json'))
                         for n in runs for e in range(1,recipe['epochs']+1)])
    hist.to_csv(out/'epochs.csv',index=False)
    families = ['L0','L3','L5','L6']
    picks = {}
    for family in families:
        valid = [n for n in runs if runs[n]['family']==family and results[n].get('validation')]
        if not valid:
            raise ValueError(f'No {family} epoch matched validation K=64 +/- 1. See epochs.csv.')
        picks[family] = min(valid,key=lambda n:rank(results[n]['validation']))
    models = {n:results[n] for n in picks.values()}
    winner = min(models,key=lambda n:rank(models[n]['validation']))
    atomic_json(out/'locked.json',dict(config=config,models=models,validation_winner=winner,picks=picks))
    comparison = pd.DataFrame([dict(run=n,**runs[n],selected=n in models,**(r.get('validation') or {}))
                               for n,r in results.items()])
    comparison.to_csv(out/'alpha_validation.csv',index=False)
    display(comparison)
    print('Locked before test:',picks,'· validation winner:',winner)
    launch('test',list(models))
    a = load_dataset(TRAIN)['arrays']
    reg,alloc,points = [],[],[]
    def record(n,split,param,r):
        points.append(dict(variant=n,split=split,lam=param,mean_k=r['mean_k'],tflops=r['flops']['total']/1e12,
                           deg_pct=r['deg_pct'],cvar95_pct=r['cvar95_pct']))
    for split,sid in [('val',1),('test',2)]:
        rows = np.flatnonzero(a['split']==sid)
        delta = a['delta'][rows]
        y = degradation(delta).astype(float)
        prompt = a['prompt_length'][rows]
        lengths = np.diff(a['q_offsets'])[rows]
        cost = cost_matrix(prompt)
        overhead = study.metrics.router_cost('E1',lengths).mean()
        fixed = fixed_curve(delta,prompt,lengths,cells=16)
        oracle = oracle_sweep(delta,prompt,lengths,cells=16)
        def measure(ix):
            r = policy_summary(ix,delta,prompt,lengths,cells=16)
            study.metrics.update_cost(r['flops'],overhead)
            return r
        for r in fixed.values():
            record('Fixed K',split,None,r)
        for r in oracle:
            record('Oracle',split,r['lam'],r)
        for n,b in models.items():
            with np.load(out/n/(split+'.npz')) as pack:
                np.testing.assert_array_equal(rows,pack['rows'])
                z = pack['logits'].astype(float)
            p = predict_numpy(z)
            err = p-y
            denom = ((y-y.mean())**2).sum()
            r2 = r2_per_k(p,y)
            reg.append(dict(variant=runs[n]['family'],split=split,epoch=b['epoch'],alpha=runs[n]['alpha'],
                            soft_bce=np.mean(np.logaddexp(0,z)-z*y),mae=np.abs(err).mean(),mse=(err**2).mean(),
                            global_r2=1-(err**2).sum()/denom if denom else np.nan,mean_r2=np.nanmean(r2),
                            **{f'r2_{k}':r for k,r in zip(K_VALUES,r2)}))
            family = runs[n]['family']
            for lam in SWEEP_LAMBDAS:
                record(family,split,lam,measure(choose(p,cost,lam)))
            for k in targets:
                fit = b['thresholds'][str(k)]
                lam = fit['lam']
                r = measure(choose(p,cost,lam))
                if split=='val':
                    np.testing.assert_allclose(r['mean_k'],fit['mean_k'])
                record(family,split,lam,r)
                alloc.append(dict(variant=family,run=n,alpha=runs[n]['alpha'],split=split,epoch=b['epoch'],
                                  target_k=k,lam=lam,mean_k=r['mean_k'],gap=r['mean_k']-k,
                                  within_1=abs(r['mean_k']-k)<=1,deg_pct=r['deg_pct'],cvar95_pct=r['cvar95_pct'],
                                  gain_vs_fixed_pct=gain_vs_fixed(r,fixed),tflops=r['flops']['total']/1e12))
    g,d,curves = map(pd.DataFrame,(reg,alloc,points))
    curves = curves.drop_duplicates()
    for filename,df in [('regression',g),('allocation',d),('pareto',curves)]:
        df.to_csv(out/(filename+'.csv'),index=False)
    print('Cost-aware · target K = 64 · actual K reported on each split')
    display(d[d.target_k==64])
    display(g)
    display(d.pivot(index=['split','variant'],columns='target_k',values=['mean_k','deg_pct','cvar95_pct']))
    colors = dict(zip(families,['#233955','#a14ba5','#008683','#df521b']))
    def show(fig,label):
        fig.savefig(out/(label+'.png'),dpi=155,bbox_inches='tight')
        plt.close(fig)
        display(Image(filename=str(out/(label+'.png'))))
    fig,axes = plt.subplots(2,2,figsize=(15,10),layout='constrained')
    for j,split in enumerate(['val','test']):
        for i,ax in enumerate(axes[:,j]):
            for n,col in {'Fixed K':'#454952','Oracle':'#d79c00',**colors}.items():
                q = curves[(curves.split==split)&(curves.variant==n)].sort_values('tflops')
                label = n if n not in colors else f"{n}  α={runs[picks[n]]['alpha']:g}"
                ax.plot(q.tflops,q.deg_pct,'--o' if n=='Fixed K' else '.-',ms=3,color=col,label=label)
                t = d[(d.split==split)&(d.variant==n)&(d.target_k==64)]
                if len(t):
                    ax.scatter(t.tflops,t.deg_pct,s=85,color=col,edgecolors='white',zorder=6)
            if i:
                t = d[(d.split==split)&(d.target_k==64)]
                ax.set_xlim(t.tflops.min()-.075,t.tflops.max()+.075)
                ax.set_ylim(max(0,t.deg_pct.min()-.38),t.deg_pct.max()+.38)
            ax.set(title=('Validation' if j==0 else 'Internal test · frozen λ')+(' · detail' if i else ''),
                   xlabel='Mean TFLOPs (router + LLM prefill)',ylabel='Mean degradation (%)')
            ax.grid(alpha=.2)
            if not i:
                ax.legend(fontsize=9)
    fig.suptitle('Cost-aware allocation · large dots use validation target K = 64 · actual test K may differ')
    show(fig,'pareto')
    fig,axes = plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for ax,key in zip(axes.flat,['deg_pct','cvar95_pct','gain_vs_fixed_pct','mean_k','soft_bce','global_r2']):
        for family,col in colors.items():
            s = comparison[comparison.family==family].sort_values('alpha')
            if family in ('L0','L3'):
                ax.axhline(s[key].iloc[0],color=col,ls='--',label=family)
            else:
                ax.plot(s.alpha,s[key],'o-',color=col,label=family)
                pick = s[s.selected]
                ax.scatter(pick.alpha,pick[key],color=col,s=145,marker='*',edgecolors='white',zorder=5)
        ax.set(title=key,xlabel='α',xticks=alphas)
        ax.grid(alpha=.2)
    axes[0,0].legend()
    fig.suptitle('Validation · Cost-aware K ≈ 64 · stars mark α chosen by degradation')
    show(fig,'alpha_sweep')
    print('Saved',out)
    display(FileLink(str(bundle(out,'train'))))

run_cost_sweep()

