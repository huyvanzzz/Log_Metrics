import numpy as np

def test_localization_uses_one_sum_group():
    from internvl_sum24.reporting import aggregate_localization
    result=aggregate_localization([dict(sample_id='x',partition='with_coordinates',targets=[dict(status='eligible',bbox_contains_grid_center=True,group_results=[dict(layer_start=0,layer_end=23,correct=True)])])])
    assert result['with_coordinates']['groups']==[dict(layers=[0,23],correct=1,total=1,accuracy=1.)]
    assert result['without_coordinates']['coverage'] is None

def test_random_average_preserves_negative_drops():
    from internvl_sum24.reporting import causal_item
    conditions={f'{s}_{a}':({'selected_indices':[[1]]},{'scores':np.array([0.]),'drops':np.array([-.5])}) for s in ('top','bottom') for a in ('remove','keep')}
    conditions.update({f'random_{r}_{a}':({'selected_indices':[[1]]},{'scores':np.array([0.]),'drops':np.array([-r-.5])}) for r in range(3) for a in ('remove','keep')})
    item=causal_item(dict(sample_id='x',eval_id=0),dict(generation_status='valid'),True,0,0.,conditions)
    assert item['random']==dict(comp=-1.5,sgap=-1.5)

def test_portable_finalize_score_archive_and_corruption(tmp_path):
    import shutil,zipfile
    import pytest
    from internvl_sum24.state import publish_run,benchmark_store
    from internvl_sum24.reporting import _receipt,finalize_results,score_results,bundle_results,verify_numeric
    from internvl_benchmark.store import atomic_json,atomic_jsonl,identity
    root=tmp_path/'run';rows=[dict(sample_id=str(i),eval_id=i,answer='a') for i in range(3)]
    run=publish_run(root,dict(policy=dict(k=1,batch_size=2,test_count=3,probing_count=0),identities=dict(prompt='p',probing='q',top_k='t',base='b')),rows,[])
    (root/'prompt').mkdir();np.save(root/'prompt'/'attention.npy',np.zeros((3,1536),dtype='f4'))
    _receipt(root,root/'prompt_complete.json','p',['prompt/attention.npy'])
    atomic_json(root/'probing'/'summary.json',dict(questions=0))
    _receipt(root,root/'probing_complete.json','q',['probing/inputs.jsonl','probing/summary.json'])
    for name in ('top_k','base'):
        store=benchmark_store(root,run,name)
        for start in (0,2):store.commit(start,[dict(r,prediction='a',reference='a',generated_length=1,stop_reason='eos') for r in rows[start:start+2]],dict(attempt='one',seconds=1))
    assert finalize_results(root)['benchmark_questions']==3
    calls=[]
    def scorer(values,expected_count):
        calls.append(expected_count);return dict(metrics={'CIDEr':1.},diagnostics={})
    assert len(score_results(root,scorer=scorer)['results'])==2
    with pytest.raises(ValueError,match='Numeric figures'):bundle_results(root)
    figures=root/'figures';figures.mkdir();figure_files={}
    from internvl_benchmark.store import digest
    for stem in ('prompt_tokens','prompt_spatial','prompt_histogram','causal_scatter','localization_with_coordinates','localization_without_coordinates'):
        for suffix in ('.png','.pdf'):
            file=figures/(stem+suffix);file.write_bytes(b'figure receipt fixture');figure_files[str(file.relative_to(root)).replace('\\','/')]=digest(file)
    atomic_json(figures/'metadata.json',dict(identities=run['identities'],files=figure_files))
    (figures/'caption.txt').write_text('fixture')
    archive=bundle_results(root)
    moved=tmp_path/'moved'
    with zipfile.ZipFile(archive) as source:
        assert 'prompt/attention.npy' in source.namelist()
        assert not any('/batches/' in n or '/state/' in n for n in source.namelist())
        source.extractall(moved)
    shutil.rmtree(root)
    assert verify_numeric(moved,run)
    score_results(moved,scorer=scorer)
    assert calls==[3,3]
    metrics=moved/'benchmark/top_k/metrics.json';saved=metrics.read_bytes()
    metrics.write_bytes(saved+b' ')
    with pytest.raises(ValueError,match='checksum'):score_results(moved,scorer=scorer)
    metrics.write_bytes(saved)
    (moved/'prompt'/'attention.npy').write_bytes(b'broken')
    with pytest.raises(ValueError,match='checksum'):finalize_results(moved)

def test_inference_statistics_keep_resumed_attempts_distinct():
    from internvl_sum24.reporting import inference_statistics
    batches=[dict(timing=dict(attempt='a',seconds=2.)),dict(timing=dict(attempt='b',seconds=3.))]
    rows=[dict(generated_length=4,stop_reason='eos'),dict(generated_length=6,stop_reason='length')]
    result=inference_statistics(rows,batches)
    assert result['committed_batch_seconds']==5
    assert result['attempts']==['a','b']
    assert result['inference_wall_seconds'] is None
    assert result['generated_tokens']==10 and result['mean_generated_length']==5
    continuous=inference_statistics(rows,batches[:1],dict(continuous=True,seconds=4.,peak_vram_bytes=123))
    assert continuous['inference_wall_seconds']==4. and continuous['questions_per_second']==.5
    assert continuous['peak_vram_bytes']==123

def test_probing_finalization_one_sum_map_and_negative_causal(tmp_path,monkeypatch):
    from internvl_sum24.reporting import _finalize_probing
    from internvl_sum24.probing import condition_specs
    from internvl_analysis.storage import Journal
    from internvl_benchmark.store import atomic_jsonl,read_json,read_jsonl
    target=dict(object_tag='car1',camera='Front',bbox=[0,0,100,100],image_size=[100,100],reference_span={'text':'car'})
    decision=dict(status='eligible',target=target,object_tag='car1',matched_span={'text':'car'},token_indices=[0])
    row=dict(sample_id='a',eval_id=0,camera_paths={})
    atomic_jsonl(tmp_path/'probing'/'inputs.jsonl',[row])
    run=dict(policy=dict(probing_count=1,batch_size=1),identities={'probing':'x'})
    journal=Journal(tmp_path/'probing/state','x');ids=[0];record=dict(sample_id='a',generation_status='valid')
    journal.save('generation','batch-000000',dict(ids=ids,records=[record]))
    journal.save('baseline','batch-000000',dict(ids=ids,valid_indices=[0],records=[dict(record,localization=[dict(partition='with_coordinates',decisions=[decision],map_indices=[0])])]),dict(valid=np.array([True]),counts=np.array([1]),ranking=np.zeros((1,1536),dtype='f4'),scores=np.array([-1.]),targetmaps=np.full((1,1536),.001,dtype='f4')))
    for spec in condition_specs():journal.save('condition_'+spec['key'],'batch-000000',dict(ids=ids,valid_indices=[0],selected_indices=[[0]]),dict(valid=np.array([True]),scores=np.array([-.5]),drops=np.array([-.5])))
    original_load=Journal.load
    def corrupt_load(self,stage,key):
        result=original_load(self,stage,key)
        if stage=='baseline':result[1]['targetmaps'][:]=1.
        return result
    import pytest
    with monkeypatch.context() as patch:
        patch.setattr(Journal,'load',corrupt_load)
        with pytest.raises(ValueError,match='sum24'):_finalize_probing(tmp_path,run)
    names=_finalize_probing(tmp_path,run)
    assert 'probing/localization_maps.npz' in names
    summary=read_json(tmp_path/'probing/summary.json')
    assert summary['localization']['with_coordinates']['groups'][0]['accuracy']==1.
    assert read_jsonl(tmp_path/'probing/causal.jsonl')[0]['random']['comp']==-.5
    import shutil
    shutil.rmtree(tmp_path/'probing/state')
    assert _finalize_probing(tmp_path,run)

def test_reporting_actions_require_idle_before_work(tmp_path,monkeypatch):
    import pytest
    import internvl_sum24.reporting as reporting
    import internvl_sum24.runtime as runtime
    monkeypatch.setattr(reporting,'_context',lambda path:(tmp_path,{}))
    def busy(root):raise RuntimeError('Workers running')
    monkeypatch.setattr(runtime,'ensure_idle',busy)
    for action in (reporting.score_results,reporting.plot_results,reporting.bundle_results):
        with pytest.raises(RuntimeError,match='Workers running'):action(tmp_path)

def test_prompt_receipt_allowlist_excludes_lock_staging_and_raw(tmp_path,monkeypatch):
    from internvl_sum24.reporting import _finalize_prompt
    import internvl_sum24.data as data
    from types import SimpleNamespace
    folder=tmp_path/'prompt';folder.mkdir()
    for name in ('attention.npy','samples.jsonl','metadata.json','manifest.json','README.md','reduce.lock','raw24.npy','pending.partial'):(folder/name).write_bytes(b'x')
    monkeypatch.setattr(data,'SumReader',lambda path:SimpleNamespace(array=np.zeros((1,1536),dtype='f4')))
    names=_finalize_prompt(tmp_path,dict(identities={'prompt':'x'},policy={'test_count':1}))
    assert set(names)=={'prompt/'+n for n in ('attention.npy','samples.jsonl','metadata.json','manifest.json','README.md','summary.npz')}

def test_bundle_refuses_missing_scores(tmp_path,monkeypatch):
    import pytest
    import internvl_sum24.reporting as reporting
    import internvl_sum24.runtime as runtime
    from internvl_benchmark.store import atomic_json,identity
    run=dict(identities={'prompt':'x'})
    atomic_json(tmp_path/'numeric_complete.json',dict(complete=True,fingerprint=identity(run['identities']),files={}))
    monkeypatch.setattr(reporting,'_context',lambda path:(tmp_path,run))
    monkeypatch.setattr(reporting,'finalize_results',lambda path:{})
    monkeypatch.setattr(runtime,'ensure_idle',lambda root:None)
    with pytest.raises(ValueError,match='Cell 8'):reporting.bundle_results(tmp_path)
