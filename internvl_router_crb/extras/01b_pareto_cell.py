# 1b · Five Pareto comparisons from Cell 1 predictions. No retraining or GPU required.
def checkpoint_pareto(train, root):
    import zipfile
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from internvl_router.data import load_dataset
    from internvl_router_crb.metrics import evaluate, router_cost

    src = root/'priority_1_checkpoints'
    if not (src/'comparison.csv').is_file():
        raise FileNotFoundError('Run Cell 1 (compare best and latest checkpoints) first.')
    out = root/'priority_1_pareto'
    out.mkdir(exist_ok=True)
    results = pd.read_csv(src/'comparison.csv')
    history = pd.read_csv(src/'history.csv')
    data = load_dataset(train)['arrays']
    lengths = np.diff(data['q_offsets'])
    points, files = [], []
    names = {'E0':'Text-only', 'E1':'Original MP4', 'E8':'Gated Cross-Attention',
             'E9':'Self-Attention + Cross-Attention', 'E10':'Marginal Gain Loss'}

    def cost(name, rows):
        if name in ('E0', 'E1'):
            return router_cost(name, lengths[rows]).mean()
        # Text router + visual projection + two heads, then the E8–E10 attention modules.
        total = router_cost('E2', lengths[rows]).mean() + 2*(2+2*96)*256**2 + 4*96*256
        if name == 'E8':
            total += 2*512*7
        if name == 'E9':
            total += 2*(8*96*256**2 + 4*96**2*256 + 4*96*256*512)
        return total

    for name, title in names.items():
        fig, axes = plt.subplots(1,2,figsize=(14,5.9),sharex=True,sharey=True,layout='constrained')
        fig.suptitle(f'{name}  ·  {title}     |     Best validation MSE vs latest', fontsize=15, weight='bold')
        for ax, (split, code, heading) in zip(axes, [('val',1,'Validation'), ('test',2,'Internal test')]):
            rows = np.flatnonzero(data['split']==code)
            info = results[(results.variant==name)&(results.split==split)].set_index('checkpoint')
            last_epoch = int(history.loc[history.variant==name,'epoch'].max())
            shared = 'latest' not in info.index and int(info.loc['best','epoch'])==last_epoch
            overhead = cost(name,rows)
            notes = []

            def series(kind, seq, epoch=None, router=False):
                xy = []
                for item in seq:
                    x = (item['flops']['llm'] + (overhead if router else 0.))/1e12
                    xy.append((x,item['deg_pct']))
                    points.append(dict(variant=name,split=split,curve=kind,epoch=epoch,
                                       lam=item.get('lam'),mean_k=item['mean_k'],tflops=x,
                                       deg_pct=item['deg_pct'],cvar95_pct=item['cvar95_pct']))
                return np.asarray(sorted(xy)).T

            for tag, color, style, marker in [('best','#2454a6','-','o'), ('latest','#ce5317','--','D')]:
                if tag not in info.index:
                    if not shared:
                        notes.append('Latest checkpoint unavailable')
                    continue
                epoch = int(info.loc[tag,'epoch'])
                with np.load(src/f'{name}_{tag}_{split}.npz') as pack:
                    np.testing.assert_array_equal(pack['rows'],rows)
                    logits = pack['final_logits']
                m = evaluate(name,logits,data,rows,sweep=True)
                r = m['router']
                np.testing.assert_allclose([r['mean_k'],r['deg_pct']],
                    info.loc[tag,['mean_k','deg_pct']].to_numpy(dtype=float), rtol=1e-6, atol=1e-8)
                if tag=='best':
                    ax.plot(*series('fixed',m['fixed_k'].values()),'o--',ms=4,lw=1.3,
                            color='#666b75',label='Fixed K')
                    ax.plot(*series('oracle',m['oracle_sweep']),lw=1.7,color='#00856b',label='Oracle')
                label = 'Best = latest' if shared else tag.capitalize()
                curve = 'best_equals_latest' if shared else tag
                ax.plot(*series(curve,m['sweep'],epoch,True),ls=style,marker=marker,ms=3,lw=1.8,
                        color=color,label=f'{label} · epoch {epoch}')
                ax.scatter(*series(curve+'_target64',[r],epoch,True),s=115 if tag=='best' else 68,
                           marker=marker,color=color,edgecolor='white',linewidth=1.2,zorder=6)
                notes.append(f"{label}   K = {r['mean_k']:.2f}    degradation = {r['deg_pct']:.4f}%")
            ax.set_title(heading,fontsize=13)
            ax.set_xlabel('Mean TFLOPs (router + LLM prefill)\n'+'\n'.join(notes),linespacing=1.6)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=.18)
            ax.legend(fontsize=9)
        axes[0].set_ylabel('Mean degradation (%) ↓')
        fig.supxlabel('Large markers show the calibrated operating point targeting mean K = 64',fontsize=10)
        path = out/f'{name}_pareto.png'
        fig.savefig(path,dpi=160,bbox_inches='tight')
        files.append(path)
        try:
            from IPython.display import Image
        except ImportError:
            display(fig)
        else:
            display(Image(filename=str(path)))
        plt.close(fig)

    table = pd.DataFrame(points)
    files.append(out/'pareto_points.csv')
    table.to_csv(files[-1],index=False)
    display(table[table.curve.str.endswith('_target64')][['variant','split','curve','epoch','mean_k','tflops','deg_pct','cvar95_pct']])
    dest = out.with_suffix('.zip')
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path,path.name)
    print('Saved',dest)
    try:
        from IPython.display import FileLink
    except ImportError:
        return
    display(FileLink(str(dest)))


checkpoint_pareto(TRAIN, OUTPUT_ROOT)
