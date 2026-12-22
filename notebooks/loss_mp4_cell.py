# One Kaggle cell after Question-Guided Router training. Uses the original MP4 data.
def run_loss_ablation():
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

    temps = dict(L0=None,L1=.001,L2=.0025,L3=.005,L4=.01)
    targets = [16,32,64,128]
    out = OUTPUT_ROOT/'loss_mp4_L0_L4'
    out.mkdir(exist_ok=True)
    count = min(2,torch.cuda.device_count())
    if not count:
        raise RuntimeError('Enable a Kaggle GPU')
    shared = r"""
import numpy as np
from internvl_router.config import K_VALUES

def first(p,epsilon):
    # First feasible among the first six. Otherwise always fall back to K=512.
    hits = p[:,:-1] <= epsilon
    return np.where(hits.any(1),hits.argmax(1),6)

def calibrate(p,k):
    # Search the actual steps of the monotone mean-K function, including both sides of ties.
    cuts = np.unique(np.r_[0.,p[:,:-1].ravel(),1.])
    ks = np.asarray(K_VALUES)
    lo,hi = 0,len(cuts)-1
    def value(i):
        return float(ks[first(p,cuts[i])].mean())
    while lo<hi:
        mid = (lo+hi)//2
        if value(mid)>k:
            lo = mid+1
        else:
            hi = mid
    idx = min([lo,max(0,lo-1)],key=lambda i:abs(value(i)-k))
    return float(cuts[idx])
"""
    ns = {}
    exec(shared,ns)
    first,calibrate = ns['first'],ns['calibrate']
    program = shared + r"""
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

def hybrid(z,y,T):
    z,y = z.float(),y.float()
    reg = F.binary_cross_entropy_with_logits(z,y)
    if T is None:
        return reg,dict(loss_reg=reg)
    k = z.new_tensor(K_VALUES)
    s = torch.sigmoid(((1.-.95)-z.sigmoid())/T)
    prefix = torch.cat([torch.ones_like(s[:,:1]),(1-s[:,:-1]).cumprod(1)],1)
    prob = torch.cat([prefix[:,:-1]*s[:,:-1],prefix[:,-1:]],1)
    alloc = (prob*(y.detach()+.05*k/512.)).sum(1).mean()
    return reg+.5*alloc,dict(loss_reg=reg,loss_alloc=alloc,expected_k=(prob*k).sum(1).mean(),
                             expected_deg=(prob*y).sum(1).mean())

def run():
    precision()
    recipe = study.training.RECIPE10
    seed_everything(recipe['seed'])
    folder = out/name
    folder.mkdir(exist_ok=True)
    T = config['temps'][name]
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
        eps = calibrate(p,64)
        r = policy_summary(first(p,eps),delta,prompt,lengths,cells=16)
        study.metrics.update_cost(r['flops'],study.metrics.router_cost('E1',lengths).mean())
        y = degradation(delta)
        bce = float((np.logaddexp(0.,z.astype(float))-z.astype(float)*y).mean())
        mse = float(np.mean((p-y)**2))
        gain = gain_vs_fixed(r,fixed)
        denom = float(np.square(y-y.mean()).sum())
        valid_r2 = np.asarray(r2_per_k(p,y))
        valid_r2 = valid_r2[np.isfinite(valid_r2)]
        row = dict(epoch=epoch,epsilon=eps,mean_k=r['mean_k'],deg_pct=r['deg_pct'],
                   cvar95_pct=r['cvar95_pct'],gain_vs_fixed_pct=gain,tflops=r['flops']['total']/1e12,
                   reached=abs(r['mean_k']-64)<=1,soft_bce=bce,mse=mse,mae=float(np.abs(p-y).mean()),
                   global_r2=float(1-np.square(p-y).sum()/denom) if denom else None,
                   mean_r2=float(valid_r2.mean()) if len(valid_r2) else None,**train_stats)
        atomic_json(folder/f'val_{epoch:02}.json',row)
        print(name,epoch,'val hard K %.3f deg %.5f%% BCE %.6f'%(r['mean_k'],r['deg_pct'],bce),flush=True)
        return dict(loss=bce,mse=mse,deg_pct=r['deg_pct'],gain_pct=gain,mean_k=r['mean_k'])

    epochs = range(1,recipe['epochs']+1)
    if name=='L0' and config['reuse']:
        src = out.parent/'E1'
        base = read_json(src/'offline.json')
        for epoch,h in zip(epochs,base['history'],strict=True):
            path = src/'checkpoints'/f'epoch_{epoch:02}.pt'
            if digest(path)!=config['reuse'][epoch-1]:
                raise ValueError('E1 snapshot changed')
            state = torch.load(path,map_location='cpu',weights_only=True)
            if state['epoch']!=epoch or state['fingerprint']!=base['meta']['fingerprint'] or h['epoch']!=epoch:
                raise ValueError('Invalid E1 snapshot')
            model.load_state_dict(state['model'])
            model.eval()
            assess(epoch,dict(loss_reg=h['train_loss'],total_loss=h['train_loss']))
    else:
        src = folder
        sums = {}
        def criterion(z,y):
            loss,stats = hybrid(z,y,T)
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
             train_targets=degradation(a['delta'][tr]),evaluate=validate,recipe=recipe,fingerprint=sig)

        # The pinned trainer also emits an auxiliary MSE file. Only selected.pt is deployed.
        aux = folder/'checkpoints/best.pt'
        if aux.exists():
            aux.replace(folder/'checkpoints/auxiliary_mse.pt')
    history = [read_json(folder/f'val_{e:02}.json') for e in epochs]
    eligible = [h for h in history if h['reached']]
    if not eligible:
        raise ValueError(f'{name}: no eligible validation checkpoint at K=64 +/- 1. See val_*.json.')
    best = min(eligible,key=lambda h:(h['deg_pct'],h['cvar95_pct'],-h['gain_vs_fixed_pct'],
                                       abs(h['mean_k']-64),h['tflops'],h['epoch']))
    state = torch.load(src/'checkpoints'/('epoch_%02d.pt'%best['epoch']),weights_only=True,map_location='cpu')
    model.load_state_dict(state['model'])
    model.eval()
    checkpoint.atomic_save(model.state_dict(),folder/'selected.pt')
    p = save_predictions('val',val)
    thresholds = {}
    for k in config['targets']:
        thresholds[str(k)] = dict(epsilon=calibrate(p,k),lam=float(calibrate_lambda(p,cost_matrix(prompt),k)['lam']))
    assert thresholds['64']['epsilon']==best['epsilon']
    sweep = np.unique(np.r_[0.,np.quantile(p[:,:-1],np.linspace(0,1,101)),1.,
                            [x['epsilon'] for x in thresholds.values()]])
    atomic_json(folder/'selected.json',dict(epoch=best['epoch'],thresholds=thresholds,
                eps_grid=sweep.tolist(),sha=digest(folder/'selected.pt'),validation=best))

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
    base = OUTPUT_ROOT/'E1'
    dataset = digest(TRAIN/'manifest.json')
    inputs = digest(OUTPUT_ROOT/'inputs_meta.json')
    reuse = []
    if (base/'offline.json').exists():
        m = read_json(base/'offline.json')['meta']
        snapshots = [base/'checkpoints'/f'epoch_{i:02}.pt' for i in range(1,recipe['epochs']+1)]
        if (m['variant']=='E1' and m['recipe']==recipe and m['dataset']==dataset and m['inputs_meta']==inputs
                and m['code']==read_json(TRAIN/'version.json') and all(p.exists() for p in snapshots)):
            reuse = [digest(p) for p in snapshots]
    config = dict(temps=temps,alpha=.5,tau=.95,lambda_cost=.05,targets=targets,recipe=recipe,
                  dataset=dataset,inputs=inputs,reuse=reuse,selection='hard first feasible val K64 +/- 1',
                  code=hashlib.sha256((worker+program+json.dumps(MODULES,sort_keys=True)).encode()).hexdigest())
    if (out/'config.json').exists() and read_json(out/'config.json')!=config:
        raise ValueError('A different run exists. Change the output folder for this cell.')
    atomic_json(out/'config.json',config)
    print('L0:', 'rescore E1 snapshots' if reuse else 'train fresh Soft-BCE baseline')
    payload = json.dumps([MODULES,config,program]).encode()
    def launch(mode):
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
        queues = [('L0','L1','L3'),('L2','L4')] if count==2 else [tuple(temps)]
        with ThreadPoolExecutor(count) as pool:
            jobs = [pool.submit(queue,i,names) for i,names in enumerate(queues)]
            try:
                for job in jobs:
                    job.result()
            finally:
                stop.set()

    launch('validation')
    models = {n:read_json(out/n/'selected.json') for n in temps}
    winner = min(temps,key=lambda n:tuple(models[n]['validation'][k] for k in ('deg_pct','cvar95_pct')))
    atomic_json(out/'locked.json',dict(config=config,models=models,validation_winner=winner))
    pd.DataFrame([dict(variant=n,epoch=b['epoch'],target_k=k,**b['thresholds'][str(k)])
                  for n,b in models.items() for k in targets]).to_csv(out/'thresholds.csv',index=False)
    print('Validation choice before test:',winner)
    display(pd.DataFrame({n:b['validation'] for n,b in models.items()}).T)
    launch('test')
    a = load_dataset(TRAIN)['arrays']
    history,reg,alloc,points = [],[],[],[]
    policies = ('First-Feasible','Cost-aware')
    def record(policy,n,split,param,r):
        points.append(dict(policy=policy,variant=n,split=split,parameter=param,
                           mean_k=r['mean_k'],tflops=r['flops']['total']/1e12,
                           deg_pct=r['deg_pct'],cvar95_pct=r['cvar95_pct']))
    for n in temps:
        for e in range(1,recipe['epochs']+1):
            history.append(dict(variant=n,**read_json(out/n/f'val_{e:02}.json')))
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
        for policy in policies:
            for k,r in fixed.items():
                record(policy,'Fixed K',split,float(k),r)
            for r in oracle:
                record(policy,'Oracle',split,r['lam'],r)
        for n,b in models.items():
            with np.load(out/n/(split+'.npz')) as pack:
                np.testing.assert_array_equal(rows,pack['rows'])
                z = pack['logits'].astype(float)
            p = predict_numpy(z)
            err = p-y
            denom = ((y-y.mean())**2).sum()
            r2 = r2_per_k(p,y)
            reg.append(dict(variant=n,split=split,epoch=b['epoch'],T=temps[n],alpha=.5 if temps[n] else 0.,
                            soft_bce=np.mean(np.logaddexp(0,z)-z*y),mae=np.abs(err).mean(),mse=(err**2).mean(),
                            global_r2=1-(err**2).sum()/denom if denom else np.nan,mean_r2=np.nanmean(r2),
                            **{f'r2_{k}':r for k,r in zip(K_VALUES,r2)}))
            for policy in policies:
                hard = policy==policies[0]
                key = 'epsilon' if hard else 'lam'
                def at(v):
                    return measure(first(p,v) if hard else choose(p,cost,v))
                grid = b['eps_grid'] if hard else SWEEP_LAMBDAS
                for v in grid:
                    record(policy,n,split,v,at(v))
                for k in targets:
                    v = b['thresholds'][str(k)][key]
                    r = at(v)
                    record(policy,n,split,v,r)
                    alloc.append(dict(variant=n,split=split,policy=policy,epoch=b['epoch'],target_k=k,
                                      mean_k=r['mean_k'],gap=r['mean_k']-k,within_1=abs(r['mean_k']-k)<=1,
                                      deg_pct=r['deg_pct'],cvar95_pct=r['cvar95_pct'],
                                      gain_vs_fixed_pct=gain_vs_fixed(r,fixed),tflops=r['flops']['total']/1e12,
                                      epsilon=v if hard else np.nan,lam=np.nan if hard else v))
    h,g,d,curves = map(pd.DataFrame,(history,reg,alloc,points))
    curves = curves.drop_duplicates()
    for filename,df in [('epochs',h),('regression',g),('allocation',d),('pareto',curves)]:
        df.to_csv(out/(filename+'.csv'),index=False)
    print('Primary: hard first-feasible. Thresholds and lambdas frozen from validation.')
    display(d[d.target_k==64].sort_values(['policy','split','variant']))
    display(g)
    display(d[d.target_k!=64].pivot(index=['policy','split','variant'],columns='target_k',
                                    values=['mean_k','deg_pct','cvar95_pct']))
    colors = dict(zip(temps,['#233955','#008683','#4f68c4','#c34d28','#983c92']))
    def show(fig,label):
        fig.savefig(out/(label+'.png'),dpi=155,bbox_inches='tight')
        plt.close(fig)
        display(Image(filename=str(out/(label+'.png'))))
    for policy in policies:
        fig,axes = plt.subplots(1,2,figsize=(15,5.4),layout='constrained')
        for ax,split in zip(axes,['val','test']):
            for n,col in {'Fixed K':'#454952','Oracle':'#d79c00',**colors}.items():
                q = curves[(curves.policy==policy)&(curves.split==split)&(curves.variant==n)].sort_values('tflops')
                ax.plot(q.tflops,q.deg_pct,'--o' if n=='Fixed K' else '.-',ms=3,color=col,label=n)
                t = d[(d.policy==policy)&(d.split==split)&(d.variant==n)&(d.target_k==64)]
                if len(t):
                    ax.scatter(t.tflops,t.deg_pct,s=75,color=col,edgecolors='white',zorder=6)
            ax.set(title='Validation' if split=='val' else 'Internal test · frozen validation settings',
                   xlabel='Mean TFLOPs (router + LLM prefill)',ylabel='Mean degradation (%)')
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        fig.suptitle(policy+'   /   Large dots use validation target K = 64. Actual K may differ.')
        show(fig,'pareto_'+policy.lower())
    fig,axes = plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for ax,key in zip(axes.flat,['loss_reg','loss_alloc','total_loss','expected_k','expected_deg','deg_pct']):
        for n,col in colors.items():
            v = h[h.variant==n]
            if v[key].notna().any():
                ax.plot(v.epoch,v[key],'.-',color=col,label=n)
        ax.set(title='Validation hard degradation (%)' if key=='deg_pct' else 'Train · '+key,xlabel='Epoch')
        ax.grid(alpha=.2)
    axes[0,0].legend()
    show(fig,'training')
    fig,axes = plt.subplots(2,3,figsize=(15,8),layout='constrained')
    data64 = d[(d.policy==policies[0])&(d.target_k==64)]
    for ax,key in zip(axes.flat,['deg_pct','cvar95_pct','mean_k','soft_bce','global_r2','mean_r2']):
        frame = data64 if key in data64 else g
        for split,col in [('val','#006e6c'),('test','#b95029')]:
            yv = frame[frame.split==split].set_index('variant')[key]
            ax.plot(range(4),yv.loc[['L1','L2','L3','L4']],'.-',color=col,label=split)
            ax.axhline(yv['L0'],color=col,ls='--',alpha=.65)
        ax.set_xticks(range(4),[str(v) for v in list(temps.values())[1:]])
        ax.set(title=key,xlabel='Temperature')
        ax.grid(alpha=.2)
    axes[0,0].legend()
    fig.suptitle('First-Feasible · validation target K = 64 · dashed lines = L0')
    show(fig,'temperature')
    print('Validation choice:',winner,'· saved in',out)
    display(FileLink(str(bundle(out,'train'))))

run_loss_ablation()

