def compare_priority():
    previous = Path(E8_RUN) if E8_RUN else OUTPUT_ROOT/'attention_e8_e10'
    if not previous.exists() and previous.with_suffix('.zip').is_file():
        previous = previous.with_suffix('.zip')
    if not previous.exists():
        raise FileNotFoundError('Set E8_RUN to attention_e8_e10.zip or its extracted directory.')
    out = OUTPUT_ROOT/'priority_1_checkpoints'
    out.mkdir(exist_ok=True)

    def read(name, filename):
        if name in ('E0','E1'):
            path = OUTPUT_ROOT/name/filename
            if path.is_file():
                return path.read_bytes()
        if previous.is_dir():
            return (previous/name/filename).read_bytes()
        with zipfile.ZipFile(previous) as archive:
            return archive.read('attention_e8_e10/'+name+'/'+filename)

    data = Inputs(TRAIN, 'E1', DEVICE)
    a = data.a
    records, histories, gates = [], [], []
    reference = {}
    manifest = digest(TRAIN/'manifest.json')
    for name in ('E0','E1','E8','E9','E10'):
        meta = json.loads(read(name,'model.json'))
        if meta['dataset'] != manifest or meta['inputs_meta'] != digest(OUTPUT_ROOT/'inputs_meta.json'):
            raise ValueError(f'{name} dataset mismatch')
        if name not in ('E0','E1') and meta['prior_sha'] != json.loads(read('E0','model.json'))['best_sha']:
            raise ValueError(f'{name} was trained with a different E0')
        history = json.loads(read(name,'offline.json'))['history']
        histories.extend(dict(variant=name, **r) for r in history)
        model = (make_model(name, MAX_Q) if name in ('E0','E1') else PriorityRouter(name)).to(DEVICE)
        for tag in (('best',) if name=='E9' and meta['best']['epoch']==len(history) else ('best','latest')):
            try:
                payload = read(name, f'checkpoints/{tag}.pt')
            except (KeyError, FileNotFoundError):
                if name in ('E0','E1') and tag=='latest':
                    print(name, 'latest.pt unavailable in the baseline output. Reporting best only.')
                    continue
                raise
            if tag=='best' and hashlib.sha256(payload).hexdigest() != meta['best_sha']:
                raise ValueError(f'{name} checkpoint digest mismatch')
            # Legacy latest.pt includes NumPy RNG state. Allow only the required NumPy types.
            core = getattr(np, '_core', None) or np.core
            safe = [core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32))]
            if hasattr(torch.serialization, 'safe_globals'):
                with torch.serialization.safe_globals(safe):
                    state = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
            elif tag=='best':
                state = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
            else:
                raise RuntimeError('Use a Kaggle PyTorch build with torch.serialization.safe_globals for latest.pt')
            if state['fingerprint'] != meta['fingerprint']:
                raise ValueError(f'{name} checkpoint identity mismatch')
            epoch = state['epoch'] if tag=='best' else state['epochs_done']
            model.load_state_dict(state['model'], strict=True)
            print(name,tag,'epoch',epoch,flush=True)
            for split, code in [('val',1),('test',2)]:
                rows = np.flatnonzero(a['split']==code)
                path = out/f'{name}_{tag}_{split}.npz'
                if name in ('E0','E1'):
                    logits = predict_logits(model, data.batch, rows)
                    if name=='E0' and tag=='best':
                        reference[split] = logits
                    np.savez_compressed(path,rows=rows,final_logits=logits)
                else:
                    logits, prior, gate = record_priority(model, data, rows, path)
                    np.testing.assert_allclose(reference[split],prior,atol=1e-6,rtol=1e-5)
                    if name=='E8':
                        for k,x in zip(K_VALUES, gate.T):
                            gates.append(dict(checkpoint=tag,epoch=epoch,split=split,k=k,
                                mean=x.mean(),std=x.std(),below_005=(x<.05).mean(),above_095=(x>.95).mean()))
                if tag=='best' and split=='test':
                    with np.load(io.BytesIO(read(name,'offline_test.npz'))) as saved:
                        np.testing.assert_array_equal(rows, saved['rows'])
                        np.testing.assert_allclose(logits,saved['logits'],atol=2e-5,rtol=1e-5)
                records.append(dict(variant=name,checkpoint=tag,epoch=epoch,split=split,
                                    **priority_score(a,rows,logits)))
    pd.DataFrame(histories).to_csv(out/'history.csv',index=False)
    pd.DataFrame(gates).to_csv(out/'E8_gates.csv',index=False)
    display(pd.DataFrame(gates).query("split == 'test'"))
    export_priority(out,records)


compare_priority()
gc.collect()
torch.cuda.empty_cache()
