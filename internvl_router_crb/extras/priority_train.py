from internvl_router.checkpoint import atomic_save
from internvl_router_reg.losses import soft_bce


def allocation_term(logits, targets, costs, budgets, lam):
    # Lambda is calibrated on train predictions only and held fixed within each epoch.
    policy = torch.softmax(-(logits.sigmoid() + lam*costs)/TAU, dim=1)
    expected = (policy * targets).sum(1).mean()
    mean_k = (policy * budgets).sum(1).mean()
    return expected + BETA*(mean_k/64.0-1).square(), mean_k


def train_priority():
    import time
    cfg = RECIPE10
    seed_everything(cfg['seed'])
    data = Inputs(TRAIN, VARIANT, DEVICE)
    a = data.a
    tr,val,test = [np.flatnonzero(a['split']==i) for i in range(3)]
    model = PriorityRouter(VARIANT).to(DEVICE)
    baseline = load_best(OUTPUT_ROOT,'E0',DEVICE)
    model.text.load_state_dict(baseline.state_dict())
    if VARIANT=='E12' and (min(ALPHA, TAU, BETA)<=0 or not np.isfinite([ALPHA,TAU,BETA]).all()):
        raise ValueError('Expected positive finite ALPHA, TAU and BETA')
    manifest = digest(TRAIN/'manifest.json')
    for v in ('E0','E1'):
        if json.loads((OUTPUT_ROOT/v/'model.json').read_text())['dataset']!=manifest:
            raise ValueError(f'{v} dataset mismatch')
    config = dict(variant=VARIANT, recipe=cfg, dataset=manifest, prior=digest(OUTPUT_ROOT/'E0/checkpoints/best.pt'),
                  objective='soft_bce',version=1)
    if VARIANT=='E12':
        config.update(objective='soft_bce+allocation',alpha=ALPHA,tau=TAU,beta_relative=BETA)
    out = OUTPUT_ROOT/('priority_'+VARIANT+'_'+hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:8])
    out.mkdir(exist_ok=True)
    print('Results',out,flush=True)
    atomic_json(out/'config.json',config)
    ckpt = out/'checkpoints'
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    schedule = torch.optim.lr_scheduler.ExponentialLR(optimizer,gamma=cfg['gamma'])
    targets = torch.tensor(degradation(a['delta'][tr]),dtype=torch.float32,device=DEVICE)
    cost = cost_matrix(a['prompt_length'][tr])
    tc = torch.tensor(cost,dtype=torch.float32,device=DEVICE)
    budgets = torch.tensor(K_VALUES,dtype=torch.float32,device=DEVICE)
    with torch.no_grad():
        batch = data.batch(val[:32])
        torch.testing.assert_close(model.eval()(*batch),baseline(*batch),atol=0,rtol=0)
    history, best = [], {}
    latest = ckpt/'latest.pt'
    seed_everything(cfg['seed'])
    if latest.is_file():
        state = torch.load(latest, map_location='cpu', weights_only=True)
        if state['config'] != config:
            raise ValueError('Incompatible checkpoint')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        history,best = state['history'],state['best']
        torch.set_rng_state(state['rng'])
        if DEVICE.startswith('cuda') and state['gpu_rng'] is not None:
            torch.cuda.set_rng_state(state['gpu_rng'],device=DEVICE)
        print('Resuming after epoch',len(history))
    for epoch in range(len(history),cfg['epochs']):
        start = time.monotonic()
        lam = 0.
        if VARIANT=='E12':
            pred = predict_numpy(predict_logits(model,data.batch,tr))
            fit = calibrate_lambda(pred,cost,64)
            lam = float(fit['lam'])
            if not fit['reached']:
                print('Closest training mean K',fit['mean_k'])
        model.train()
        order = torch.randperm(len(tr),generator=torch.Generator().manual_seed(cfg['seed']+epoch)).numpy()
        totals = np.zeros(4)
        for first in range(0,len(tr),cfg['batch_size']):
            ix = order[first:first+cfg['batch_size']]
            logits = model(*data.batch(tr[ix]))
            y = targets[ix]
            bce = soft_bce(logits,y)
            loss = bce
            alloc = mean_k = logits.new_zeros(())
            if VARIANT=='E12':
                alloc,mean_k = allocation_term(logits,y,tc[ix],budgets,lam)
                loss = bce + ALPHA*alloc
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,cfg['clip'],error_if_nonfinite=True)
            optimizer.step()
            totals += torch.stack([bce,alloc,mean_k,loss]).detach().cpu().numpy()*len(ix)
        schedule.step()
        metrics = priority_score(a,val,predict_logits(model,data.batch,val))
        b,al,k,total = (totals/len(tr)).tolist()
        event = dict(epoch=epoch+1,seconds=time.monotonic()-start,train_bce=b,train_objective=total,**metrics)
        if VARIANT=='E12':
            event.update(train_allocation=al,train_soft_k=k,train_lambda=lam)
        history.append(event)
        for tag,key in [('mse','mse'),('bce','soft_bce'),('deg','deg_pct'),('cvar','cvar95_pct')]:
            if tag in ('deg','cvar') and not metrics['reached']:
                continue
            if tag not in best or metrics[key] < best[tag]['value']:
                best[tag] = dict(epoch=epoch+1,value=metrics[key])
                atomic_save(dict(epoch=epoch+1,model=model.state_dict(),config=config),ckpt/f'best_{tag}.pt')
        atomic_save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),schedule=schedule.state_dict(),
                    config=config,history=history,best=best,rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state(DEVICE) if DEVICE.startswith('cuda') else None),latest)
        print(VARIANT,epoch+1,'/ 10 · val BCE %.6f · mean K %.3f · deg %.4f%% · CVaR95 %.4f%%' %
              (metrics['soft_bce'],metrics['mean_k'],metrics['deg_pct'],metrics['cvar95_pct']),flush=True)
    pd.DataFrame(history).to_csv(out/'history.csv',index=False)
    atomic_json(out/'selection.json',best)
    if 'deg' not in best:
        raise RuntimeError('No validation epoch reached mean K within tolerance. See history.csv.')
    records = []
    for split,rows in [('val',val),('test',test)]:
        for v in ('E0','E1'):
            report = json.loads((OUTPUT_ROOT/v/'offline.json').read_text())
            with np.load(OUTPUT_ROOT/v/f'offline_{split}.npz') as pack:
                np.testing.assert_array_equal(pack['rows'],rows)
                records.append(dict(variant=v,checkpoint='best_mse',epoch=report['meta']['best']['epoch'],
                                    split=split,**priority_score(a,rows,pack['logits'])))
    for tag in ('mse','bce','cvar','deg'):
        if tag not in best:
            continue
        state = torch.load(ckpt/f'best_{tag}.pt',map_location=DEVICE,weights_only=True)
        model.load_state_dict(state['model'])
        for key,tensor in model.text.state_dict().items():
            torch.testing.assert_close(tensor,baseline.state_dict()[key],rtol=0,atol=0)
        for split,rows in [('val',val),('test',test)]:
            logits,prior,gate = record_priority(model,data,rows,out/f'best_{tag}_{split}.npz')
            with np.load(OUTPUT_ROOT/'E0'/f'offline_{split}.npz') as pack:
                np.testing.assert_allclose(prior,pack['logits'],rtol=1e-5,atol=1e-6)
            records.append(dict(variant=VARIANT,checkpoint='best_'+tag,epoch=state['epoch'],
                                split=split,**priority_score(a,rows,logits)))
    # The last model loaded is best_deg, fixed on validation before test interventions.
    truth = degradation(a['delta'][test])
    pd.DataFrame(corrections(VARIANT,truth,predict_numpy(prior),predict_numpy(logits))).to_csv(out/'correction.csv',index=False)
    gate_frame = pd.DataFrame(gate,columns=['scalar'] if gate.shape[1]==1 else list(K_VALUES))
    display(gate_frame.describe())
    gate_frame.describe().to_csv(out/'gates.csv')
    checks = []
    for mode,groups,src in [('random',np.zeros(len(test)),'frame_row'),
                            ('question',a['question_id'][test],'log_id'),
                            ('template',a['template_id'][test],'log_id')]:
        for seed in range(5):
            idx,donor = permutation(groups,a[src][test],seed)
            if not len(idx):
                continue
            rows = test[idx]
            def shuffled(local):
                _,q,mask = data.batch(rows[local])
                v,_,_ = data.batch(test[donor[local]])
                return v,q,mask
            shuffled_logits = predict_logits(model,shuffled,np.arange(len(idx)))
            full = priority_score(a,rows,logits[idx])
            swap = priority_score(a,rows,shuffled_logits)
            text_score = priority_score(a,rows,prior[idx])
            checks.append(dict(mode=mode,seed=seed,matched=len(idx),g_comp=text_score['soft_bce']-full['soft_bce'],
                sensitivity=swap['soft_bce']-full['soft_bce'],deg_change=swap['deg_pct']-full['deg_pct'],
                cvar_change=swap['cvar95_pct']-full['cvar95_pct'],full_mean_k=full['mean_k'],shuffle_mean_k=swap['mean_k']))
    if checks:
        df = pd.DataFrame(checks)
        df.to_csv(out/'shuffle_runs.csv',index=False)
        display(df.groupby('mode').mean())
    print('Primary selection: best_deg. Compare best_mse against E0/E1 under the original selection rule.')
    export_priority(out,records)


train_priority()
gc.collect()
torch.cuda.empty_cache()
