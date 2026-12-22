# Paste this whole cell after E0 and E1 finish in the Question-Guided Router notebook.
# E0.2 is the existing E1 Original MP4 model. No checkpoint is retrained for either baseline.
def run_complexity_abc():
    import gc, json, os, time, hashlib, subprocess, sys, threading
    from pathlib import Path
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    import pandas as pd
    import torch
    from tqdm.auto import tqdm
    from internvl_benchmark.store import atomic_json, read_json, digest
    from internvl_benchmark.cache import CacheReader
    from internvl_router.data import load_dataset
    from internvl_router.training import precision
    from internvl_router.labels import degradation
    from internvl_router.config import K_VALUES
    from internvl_analysis.runtime import find_cache
    from internvl_analysis.cache import validate_analysis_cache
    import matplotlib.pyplot as plt

    a = load_dataset(TRAIN)['arrays']
    mp = read_json(TRAIN/'pooled.json')
    order = mp['identity']
    keys = order['frame_keys']
    indices = order['source_index']
    frames = a['frame_row']
    nf = len(keys)
    if not mp['complete'] or order['pool'] != 4 or not np.array_equal(np.unique(frames), np.arange(nf)):
        raise ValueError('Expected complete MP4 data and contiguous frame indices.')
    train_frames = np.unique(frames[a['split']==0])
    if np.intersect1d(train_frames, frames[a['split']!=0]).size:
        raise ValueError('Frame leakage across splits')
    dataset_id = digest(TRAIN/'manifest.json')
    baselines = {'E0':'E0', 'E0.2':'E1'}
    for label,v in baselines.items():
        f = OUTPUT_ROOT/v/'offline.json'
        if not f.exists():
            raise FileNotFoundError(f'Wait for baseline {v} to finish before running this cell.')
        meta = read_json(f)['meta']
        if meta['dataset'] != dataset_id or meta['variant']!=v or meta['best']!=meta['selection']['deg']:
            raise ValueError(f'Baseline {v} has a different dataset or checkpoint selection.')
        with np.load(OUTPUT_ROOT/v/'offline_test.npz') as pack:
            np.testing.assert_array_equal(pack['rows'],np.flatnonzero(a['split']==2))

    precision()
    gc.collect()
    torch.cuda.empty_cache()
    gpu_count = min(2,torch.cuda.device_count())
    if not gpu_count:
        raise RuntimeError('Enable a Kaggle GPU.')
    out = OUTPUT_ROOT/'complexity_abc'
    out.mkdir(exist_ok=True)
    cache_dir = out/'features'
    cache_dir.mkdir(exist_ok=True)
    spec = dict(version=1, dataset=dataset_id, pooled=digest(TRAIN/'pooled.json'),
                thresholds=[.85,.90,.95,.99], centered=False, entropy='natural log',
                cosine='all ordered off-diagonal pairs', scaling='unique train frames')
    if (cache_dir/'spec.json').exists() and read_json(cache_dir/'spec.json')!=spec:
        raise ValueError('Incompatible complexity cache. Choose a fresh complexity output directory.')
    atomic_json(cache_dir/'spec.json',spec)

    @torch.no_grad()
    def describe(x):
        # Eigenvalues of X X^T equal squared singular values. No centering or approximate SVD.
        x = x.float()
        gram = x @ x.transpose(-2,-1)
        try:
            energy = torch.linalg.eigvalsh(gram).flip(-1).clamp_min_(0)
        except RuntimeError as exc:
            if 'out of memory' in str(exc).lower():
                raise
            print('Retrying eigensolver on CPU in float64:',str(exc)[:120])
            energy = torch.linalg.eigvalsh(gram.cpu().double()).flip(-1).clamp_min_(0).to(x.device)
        total = energy.sum(-1,keepdim=True)
        if not torch.isfinite(total).all() or (total<=0).any():
            raise ValueError('Nonfinite or empty visual frame')
        p = energy / total
        tau = p.new_tensor(spec['thresholds'])
        ranks = 1 + (p.cumsum(-1).unsqueeze(-1) < tau).sum(-2)
        entropy = -(p*p.clamp_min(1e-30).log()).sum(-1,keepdim=True)
        n = x.shape[-2]
        unit = torch.nn.functional.normalize(x,dim=-1)
        cosine = (unit.sum(-2).square().sum(-1) - unit.square().sum((-2,-1))) / (n*(n-1))
        diversity = 1-cosine.clamp(-1,1)
        return torch.cat([ranks.to(p.dtype),entropy,diversity.unsqueeze(-1)],dim=-1).float()

    def save_array(path, values):
        tmp = path.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.save(f,values,allow_pickle=False)
        tmp.replace(path)

    feature_path = cache_dir/'complexity_features.npy'
    if not feature_path.exists():
        print('Verifying original projected cache before MP4…',flush=True)
        base = find_cache(PROJECTED_CACHE_INPUT)
        receipt = validate_analysis_cache(base,model_identity=read_json(base/'manifest.json')['model_identity'])
        study.data.check_cache(receipt)
        if [receipt['index'][k] for k in keys] != indices:
            raise ValueError('Original cache and MP4 frame order disagree.')
        reader = CacheReader(receipt)
        labels = list(receipt['manifest']['camera_order'])+['GLOBAL']
        atomic_json(cache_dir/'cameras.json',labels)
        chunk = 8
        blocks = list(range(0,nf,chunk))
        def block_path(i):
            return cache_dir/f'block_{i:05d}.npy'
        pending = [i for i in blocks if not block_path(i).exists()]
        start = time.perf_counter()
        completed = nf-sum(min(chunk,nf-i) for i in pending)
        with tqdm(total=nf,initial=completed,desc='Complexity · original 6 × 256 tokens',unit='frame') as bar:
            def extract(slot):
                device = f'cuda:{slot}'
                for i in pending[slot::gpu_count]:
                    x = np.stack([reader[j] for j in indices[i:i+chunk]])
                    if x.shape[1:]!=(6,256,2048):
                        raise ValueError(f'Unexpected raw feature shape {x.shape}')
                    x = torch.as_tensor(x,device=device)
                    local = describe(x.flatten(0,1)).reshape(len(x),6,6)
                    global_stats = describe(x.flatten(1,2))[:,None,:]
                    values = torch.cat([local,global_stats],1).reshape(len(x),42).cpu().numpy()
                    save_array(block_path(i),values)
                    bar.update(len(x))
            with ThreadPoolExecutor(max_workers=gpu_count) as pool:
                list(pool.map(extract,range(gpu_count)))
        elapsed = time.perf_counter()-start
        atomic_json(cache_dir/'timing.json',dict(wall_seconds=elapsed,new_frames=nf-completed,
                    reused_frames=completed,gpus=gpu_count,excludes_cache_validation=True))
        save_array(feature_path,np.concatenate([np.load(block_path(i)) for i in blocks]))
        del reader
        gc.collect()
        torch.cuda.empty_cache()
    raw = np.load(feature_path)
    if raw.shape!=(nf,42) or not np.isfinite(raw).all():
        raise ValueError('Invalid complexity cache')
    labels = read_json(cache_dir/'cameras.json')
    metrics = ['k85','k90','k95','k99','entropy','diversity']
    names = [str(cam)+' / '+key for cam in labels for key in metrics]
    mean = raw[train_frames].astype('float64').mean(0)
    std = raw[train_frames].astype('float64').std(0)
    standardized = ((raw-mean)/np.where(std>1e-8,std,1.)).astype('float32')
    save_array(out/'standardized.npy',standardized)
    atomic_json(out/'scaler.json',dict(features=names,mean=mean.tolist(),std=std.tolist(),
                                      n_train_frames=len(train_frames),frame_keys=keys))
    print('Complexity',raw.shape,'· unique train frames',len(train_frames),read_json(cache_dir/'timing.json'))

    # Within-question Pearson correlation: subtract each question's mean on internal test.
    def correlation():
        test = np.flatnonzero(a['split']==2)
        pairs = np.unique(np.stack([a['question_id'][test],frames[test]],1),axis=0,return_index=True)[1]
        test = test[pairs]
        _,group,n = np.unique(a['question_id'][test],return_inverse=True,return_counts=True)
        valid = n[group]>1
        print('Within-question:',int((n>1).sum()),'questions,',int(valid.sum()),'distinct question/frame pairs')
        if not valid.any():
            return
        def center(x):
            x = x.astype('float64')
            sums = np.zeros((len(n),x.shape[1]))
            np.add.at(sums,group,x)
            residual = (x-sums[group]/n[group,None])[valid]
            norm = np.linalg.norm(residual,axis=0)
            return residual/np.where(norm>1e-12,norm,np.nan)
        x = center(raw[frames[test]])
        fig,axes = plt.subplots(1,2,figsize=(13,13),sharey=True,layout='constrained')
        for ax,(label,y) in zip(axes,[('delta_nll',a['delta'][test]),('degradation',degradation(a['delta'][test]))]):
            corr = x.T @ center(y)
            pd.DataFrame(corr,index=names,columns=K_VALUES).to_csv(out/('within_question_'+label+'.csv'))
            im = ax.imshow(corr,aspect='auto',cmap='RdBu_r',vmin=-.35,vmax=.35)
            ax.set_xticks(range(7),K_VALUES)
            ax.set_yticks(range(42),names,fontsize=8)
            ax.set(title=label,xlabel='K')
            for j in range(6,42,6):
                ax.axhline(j-.5,color='white',lw=1.5)
        fig.colorbar(im,ax=axes,label='Within-question Pearson r',extend='both')
        fig.savefig(out/'within_question.png',dpi=140)
        display(fig)
        plt.close(fig)
    correlation()

    # Work on private copies of the modules. Existing QG variables and files stay unchanged.
    mods = dict(MODULES)
    mods['model'] += """
class ComplexityRouter(nn.Module):
    def __init__(self, variant, max_question):
        super().__init__()
        self.variant = variant
        if variant=='B':
            self.encoder = TextCLS(max_question)
        elif variant=='C':
            self.encoder = CurveRouter(cells=16,max_question=max_question)
            self.encoder.head = nn.Identity()
        self.statistics = nn.Sequential(nn.Linear(42,64),nn.GELU())
        self.head = nn.Linear(64,7) if variant=='A' else nn.Sequential(
            nn.LayerNorm(320),nn.Linear(320,64),nn.GELU(),nn.Linear(64,7))

    def forward(self, inputs, question, mask):
        visual, features = inputs
        stats = self.statistics(features)
        if self.variant=='A':
            return self.head(stats)
        cls = self.encoder(question,mask) if self.variant=='B' else self.encoder(visual,question,mask)
        return self.head(torch.cat([cls,stats],dim=-1))

def make_model(variant,max_question):
    if variant not in ('A','B','C'):
        raise ValueError(variant)
    return ComplexityRouter(variant,max_question)
"""
    training = mods['training'].split('def route(')[0]
    training = training[:training.index('class Inputs:')] + """
class Inputs:
    def __init__(self,work,variant,device,output):
        dataset = load_dataset(work)
        self.a = dataset['arrays']
        self.device = device
        self.variant = variant
        self.stats = torch.as_tensor(np.load(output/'standardized.npy'),device=device)
        if variant=='B':
            self.embedding = torch.as_tensor(dataset['embedding'],device=device)
        if variant=='C':
            self.vision = DeviceData(dataset,work/'pooled.npy',device)

    def batch(self,rows,donors=None):
        lookup = rows if donors is None else donors
        stats = self.stats[torch.as_tensor(self.a['frame_row'][lookup],device=self.device)]
        v = q = mask = None
        if self.variant=='C':
            v,q,mask = self.vision.batch(rows)
        elif self.variant=='B':
            ids,mask = padded_batch(self.a['q_offsets'],self.a['q_tokens'],rows)
            q = self.embedding[torch.as_tensor(ids,device=self.device)]
            mask = torch.as_tensor(mask,device=self.device)
        return (v,stats),q,mask


""" + training[training.index('from internvl_router import checkpoint'):]
    def edit(code,old,new):
        if code.count(old)!=1:
            raise RuntimeError('Incompatible QG notebook. Missing unique source marker '+old)
        return code.replace(old,new)
    training = edit(training,'Inputs(work, variant, device)','Inputs(work, variant, device, output)')
    training = edit(training,'    fingerprint = identity(meta)',"""    meta['complexity'] = digest(output/'experiment.json')
    fingerprint = identity(meta)""")
    training = edit(training,"        raise ValueError('No validation epoch reached 64 ± 1. Inspect training.jsonl.')","""        print('WARNING: no validation checkpoint reached K=64 ± 1, using closest K',flush=True)
        gap = min(abs(h['mean_k']-64) for h in history)
        eligible = [h for h in history if abs(h['mean_k']-64)==gap]""")
    mods['training'] = training
    stats = mods['metrics']
    mods['metrics'] = stats[:stats.index('    n = length')] + """
    feature_cost = 2*42*64
    if variant=='A':
        return np.full_like(length,feature_cost + 2*64*7)
    tokens = length + (96 if variant=='C' else 0)
    n = tokens + 1
    return (2*tokens*2048*256 + 2*(8*n*256**2 + 4*n*n*256 + 4*n*256*512)
            + feature_cost + 2*(320*64+64*7))


""" + stats[stats.index('def update_cost'):]
    diag = mods['diagnostics'].split("    pd.DataFrame(result).to_csv")[0]
    mods['diagnostics'] = diag[:diag.index('                _,q,mask')] + """                return data.batch(rows[ix[local]],donors=rows[donor[local]])
""" + diag[diag.index('            z = predict_logits'):] + """
    pd.DataFrame(result).to_csv(folder/'complexity_shuffle.csv',index=False)
"""
    mods['diagnostics'] = mods['diagnostics'].replace('visual shuffles','complexity-only shuffles')
    report = mods['report']
    mods['report'] = report[:report.index('    colors =')] + """
    colors = {'E0':'#34589e','E0.2':'#8745a5','A':'#bc512c','B':'#347b30','C':'#007786'}
""" + report[report.index('    for name, report in reports.items()'):]
    mods['report'] = edit(mods['report'],"            ax.scatter(r['flops']", "            if not report[split]['reached']:\n                print(name,split,'outside K=64 ± 1; excluded from matched comparison',r['mean_k'])\n                continue\n            ax.scatter(r['flops']")
    for key,code in mods.items():
        compile(code,key,'exec')
    for alias,v in baselines.items():
        (out/alias).mkdir(exist_ok=True)
        atomic_json(out/alias/'offline.json',read_json(OUTPUT_ROOT/v/'offline.json'))
    atomic_json(out/'inputs_meta.json',read_json(OUTPUT_ROOT/'inputs_meta.json'))
    config = dict(modules=hashlib.sha256(json.dumps(mods,sort_keys=True).encode()).hexdigest(),
                  standardized=digest(out/'standardized.npy'),dataset=dataset_id,aliases=baselines,
                  extraction='offline, excluded from router FLOPs',recipe=study.training.RECIPE10)
    if (out/'experiment.json').exists() and read_json(out/'experiment.json')!=config:
        raise RuntimeError('Previous ABC experiment differs. Use a new ABC output directory.')
    atomic_json(out/'experiment.json',config)
    payload = json.dumps(mods).encode()
    stop = threading.Event()
    def worker(slot,variants):
        for variant in variants:
            if stop.is_set():
                return
            path = out/(variant+'.log')
            print(f'GPU {slot} · {variant}',flush=True)
            env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(slot),PYTHONPATH=str(SOURCE),PYTHONUNBUFFERED='1')
            with path.open('a',encoding='utf8') as log:
                proc = subprocess.Popen([sys.executable,'-c',WORKER,'train',str(TRAIN),str(out),variant],
                    env=env,cwd=SOURCE,stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT)
                try:
                    proc.stdin.write(payload)
                    proc.stdin.close()
                    last = None
                    while proc.poll() is None:
                        if stop.wait(3):
                            return
                        lines = path.read_text(errors='replace').splitlines()
                        if lines and lines[-1]!=last:
                            last = lines[-1]
                            print(variant,last[-180:],flush=True)
                    if proc.returncode:
                        raise RuntimeError(path.read_text(errors='replace')[-4000:])
                except BaseException:
                    stop.set()
                    raise
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait()
    queues = [('C',),('A','B')] if gpu_count==2 else [('A','B','C')]
    with ThreadPoolExecutor(max_workers=gpu_count) as pool:
        jobs = [pool.submit(worker,slot,variants) for slot,variants in enumerate(queues)]
        try:
            for job in jobs:
                job.result()
        finally:
            stop.set()

    names5 = ('E0','E0.2','A','B','C')
    namespace = {}
    exec(mods['report'],namespace)
    summary = pd.DataFrame(namespace['plot'](out,names5))
    print('E0.2 = E1 Original MP4. A = Complexity, B = Text + Complexity, C = Original MP4 + Complexity.')
    print('FLOPs: router matmuls + LLM prefill. Complexity extraction measured separately.')
    display(summary)
    from IPython.display import Image, FileLink
    for filename in ('curves.png','pareto.png'):
        display(Image(filename=str(out/filename)))
    reports = {v:read_json(out/v/'offline.json') for v in names5}
    fig,axes = plt.subplots(1,3,figsize=(16,4.9),layout='constrained')
    palette = ['#34589e','#8745a5','#bc512c','#347b30','#007786']
    ks = list(map(str,K_VALUES))
    for v,col in zip(names5,palette):
        m = reports[v]['test']
        axes[0].plot(ks,m['r2_per_k'],'.-',label=v,color=col)
        seq = sorted(m['sweep'],key=lambda x:x['mean_k'])
        for ax,key in zip(axes[1:],('deg_pct','cvar95_pct')):
            ax.plot([x['mean_k'] for x in seq],[x[key] for x in seq],'.-',color=col)
            if m['reached']:
                ax.scatter(m['router']['mean_k'],m['router'][key],s=75,color=col,edgecolor='white',zorder=6)
            ax.set_xscale('log',base=2)
            ax.set_xticks(list(K_VALUES),ks)
    for ax,title in zip(axes,['R² by K','Degradation (%)','CVaR95 (%)']):
        ax.set(title=title,xlabel='K' if ax is axes[0] else 'Mean K')
        ax.grid(alpha=.2)
    axes[0].legend()
    fig.savefig(out/'budgets.png',dpi=150)
    display(Image(filename=str(out/'budgets.png')))
    plt.close(fig)
    shuffle = pd.concat([pd.read_csv(out/v/'complexity_shuffle.csv') for v in ('A','B','C')],ignore_index=True)
    shuffle.to_csv(out/'shuffle_runs.csv',index=False)
    summary = shuffle.groupby(['variant','mode']).agg(matched=('matched','first'),sensitivity=('sensitivity','mean'),
        std=('sensitivity','std'),deg_change=('deg_change','mean'),cvar_change=('cvar_change','mean'),
        full_k=('full_k','mean'),shuffle_k=('shuffle_k','mean'))
    summary.to_csv(out/'shuffle_summary.csv')
    display(summary)
    print('Saved',out)
    display(FileLink(str(bundle(out,'train'))))


run_complexity_abc()
