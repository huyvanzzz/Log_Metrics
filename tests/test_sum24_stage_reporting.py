from pathlib import Path
import numpy as np
import pytest


def test_benchmark_finalizes_without_probing(tmp_path,monkeypatch):
    from internvl_sum24 import stage_reporting as report
    from internvl_sum24.state import benchmark_store
    from internvl_benchmark.store import atomic_jsonl
    rows=[dict(sample_id='a',eval_id=0,answer='a')]
    atomic_jsonl(tmp_path/'inputs.jsonl',rows)
    run=dict(policy=dict(test_count=1,batch_size=1),identities=dict(top_k='t',base='b',prompt='p'))
    monkeypatch.setattr(report,'_context',lambda path:(tmp_path,run))
    monkeypatch.setattr(report,'_idle',lambda root:None)
    for name in ('top_k','base'):
        benchmark_store(tmp_path,run,name).commit(0,[dict(rows[0],prediction='a',reference='a',generated_length=1,stop_reason='eos')],dict(attempt='a',seconds=1.))
    result=report.finalize_stage(tmp_path,'benchmark')
    assert result['questions_per_config']==1
    assert not (tmp_path/'probing_v2').exists()
    report.report_benchmark(tmp_path,scorer=lambda rows,expected_count:dict(metrics={'CIDEr':1.}))
    assert (tmp_path/'benchmark_scores.json').exists()


def test_localization_finalize_does_not_require_causal(tmp_path,monkeypatch):
    from internvl_sum24 import stage_reporting as report
    from internvl_benchmark.store import atomic_jsonl
    row=dict(sample_id='x',eval_id=0,camera_paths={},localization_targets={'with_coordinates':[]})
    atomic_jsonl(tmp_path/'probing_v2/inputs.jsonl',[row])
    run=dict(identities=dict(localization='l',generation='g'))
    monkeypatch.setattr(report,'_context',lambda path:(tmp_path,run))
    monkeypatch.setattr(report,'_idle',lambda root:None)
    monkeypatch.setattr(report,'_task_rows',lambda root,task:[row])
    monkeypatch.setattr(report,'_load',lambda root,run,sample_id,stage: ({'record':{'sample_id':'x'}}, {}) if stage=='generation' else ({'localization':[{'partition':'with_coordinates','decisions':[],'map_indices':[]}]},{'targetmaps':np.empty((0,1536),dtype='f4')}))
    value=report.finalize_stage(tmp_path,'localization')
    assert value['questions']==1
    assert (tmp_path/'localization_complete.json').exists()
    assert not (tmp_path/'causal_complete.json').exists()

def test_causal_report_ten_conditions_and_portable_receipt(tmp_path,monkeypatch):
    from internvl_sum24 import stage_reporting as report
    from internvl_sum24.probing import condition_specs
    from internvl_benchmark.store import read_jsonl
    row=dict(sample_id='a',eval_id=0)
    run=dict(identities={'causal':'c'},policy=dict(causal_top_k=64))
    monkeypatch.setattr(report,'_context',lambda path:(tmp_path,run));monkeypatch.setattr(report,'_idle',lambda root:None)
    monkeypatch.setattr(report,'_task_rows',lambda root,task:[row])
    calls=[]
    def load(root,run,sid,stage):
        calls.append(stage)
        if stage=='generation':return {'record':dict(sample_id='a',generation_status='valid')},{}
        if stage=='causal_baseline':return {},dict(ranking=np.full(1536,.001,dtype='f4'),score=np.array(-1.),valid=np.array(True),count=np.array(2))
        return dict(selected_indices=list(range(64))),dict(scores=np.array(-.5),drops=np.array(-.5),valid=np.array(True))
    monkeypatch.setattr(report,'_load',load)
    assert report.finalize_stage(tmp_path,'causal')['valid_questions']==1
    item=read_jsonl(tmp_path/'causal/causal.jsonl')[0]
    assert len(item['conditions'])==10 and item['random']['comp']==-.5
    assert not any('phrase' in stage for stage in calls)
    monkeypatch.setattr(report,'_load',lambda *args:pytest.fail('portable results must not read journals'))
    assert report.finalize_stage(tmp_path,'causal')['questions']==1
    assert report.verify_stage(tmp_path,'causal')
    file=tmp_path/'causal/causal.jsonl';file.write_bytes(file.read_bytes()+b' ')
    with pytest.raises(ValueError,match='checksum'):report.verify_stage(tmp_path,'causal')


def test_mutating_report_actions_refuse_live_workers(tmp_path,monkeypatch):
    from internvl_sum24 import stage_reporting as report
    monkeypatch.setattr(report,'_context',lambda path:(tmp_path,{}))
    monkeypatch.setattr(report,'_prompt_context',lambda path:(tmp_path,{}))
    def busy(root):raise RuntimeError('Workers running')
    monkeypatch.setattr(report,'_idle',busy)
    for action,args in ((report.finalize_stage,('benchmark',)),(report.report_benchmark,()),(report.plot_stage,('prompt',)),(report.bundle_results,())):
        with pytest.raises(RuntimeError,match='Workers running'):action(tmp_path,*args)

def test_benchmark_only_zip_portable_and_excludes_journals(tmp_path,monkeypatch):
    import zipfile
    from internvl_sum24 import stage_reporting as report
    from internvl_sum24.state import benchmark_store
    from internvl_benchmark.store import atomic_jsonl,atomic_json
    root=tmp_path/'run';rows=[dict(sample_id='a',eval_id=0,answer='a')]
    atomic_jsonl(root/'inputs.jsonl',rows);atomic_json(root/'run.json',{})
    run=dict(policy=dict(test_count=1,batch_size=1),identities=dict(prompt='p',top_k='t',base='b'))
    monkeypatch.setattr(report,'_context',lambda path:(Path(path),run));monkeypatch.setattr(report,'_idle',lambda root:None)
    for name in ('top_k','base'):
        benchmark_store(root,run,name).commit(0,[dict(rows[0],prediction='a',reference='a')],dict(attempt='a',seconds=1.))
    report.report_benchmark(root,scorer=lambda rows,expected_count:dict(metrics={'CIDEr':1.}))
    (root/'prompt').mkdir();np.save(root/'prompt/attention.npy',np.zeros((1,1536),dtype='f4'))
    report._receipt(root,root/'prompt_complete.json','p',['prompt/attention.npy'])
    (root/'figures').mkdir();(root/'figures/prompt.png').write_bytes(b'fixture')
    report._receipt(root,root/'figures/prompt_complete.json','p',['figures/prompt.png'])
    archive=report.bundle_results(root,tasks=('benchmark',))
    moved=tmp_path/'moved'
    with zipfile.ZipFile(archive) as source:
        assert not any('probing' in name or '/batches/' in name for name in source.namelist())
        source.extractall(moved)
    assert report.verify_stage(moved,'benchmark')
    assert report.report_benchmark(moved,scorer=lambda *args,**kwargs:pytest.fail('scores should be reused'))['results'][0]['CIDEr']==1.

def test_real_sample_journals_finalize_both_independently(tmp_path,monkeypatch):
    from test_sum24_stage_probing import fixture
    from internvl_sum24.stage_probing import execute_probing
    from internvl_sum24 import stage_reporting as report
    from internvl_benchmark.store import atomic_jsonl
    rows,run,ops,calls=fixture();rows=rows[:1];rows[0].update(eval_id=0,camera_paths={})
    rows[0]['localization_targets']={'with_coordinates':[dict(object_tag='car1',camera='Front',bbox=[0,0,100,100],image_size=[100,100],reference_span={'text':'car'})]}
    class Tok:
        all_special_ids=[]
        def decode(self,ids,**kwargs):return ''.join('car' for token in ids)
    execute_probing(tmp_path,run,0,rows,None,Tok(),[0],operations=ops)
    atomic_jsonl(tmp_path/'probing_v2/inputs.jsonl',rows)
    from internvl_sum24.stages import FILTERED_IDENTITY
    from internvl_benchmark.store import atomic_json,digest
    atomic_json(tmp_path/'probing_v2/plan.json',dict(filtered_identity=FILTERED_IDENTITY,inputs_sha256=digest(tmp_path/'probing_v2/inputs.jsonl')))
    monkeypatch.setattr(report,'_context',lambda path:(tmp_path,run));monkeypatch.setattr(report,'_idle',lambda root:None)
    assert report.finalize_stage(tmp_path,'causal')['valid_questions']==1
    assert report.finalize_stage(tmp_path,'localization')['localization']['with_coordinates']['groups'][0]['accuracy']==1.
    assert calls==dict(generate=1,replay=1,score=11)
    assert report.verify_stage(tmp_path,'probing')

def test_probe_source_mapping_requires_valid_plan_checksum(tmp_path):
    from internvl_sum24.stage_reporting import _task_rows
    from internvl_sum24.stages import FILTERED_IDENTITY
    from internvl_benchmark.store import atomic_jsonl,atomic_json,digest
    file=tmp_path/'probing_v2/inputs.jsonl';atomic_jsonl(file,[dict(sample_id='a',localization_targets={})])
    atomic_json(file.parent/'plan.json',dict(filtered_identity=FILTERED_IDENTITY,inputs_sha256=digest(file)))
    assert len(_task_rows(tmp_path,'causal'))==1
    file.write_bytes(file.read_bytes()+b' ')
    with pytest.raises(ValueError,match='inputs changed'):_task_rows(tmp_path,'causal')


def test_probing_timing_keeps_gpu_attempts_separate(tmp_path):
    from internvl_sum24.stage_reporting import report_probing_timing
    from internvl_benchmark.store import atomic_json
    for attempt,rank in (('first',0),('first',1),('resume',0)):
        atomic_json(tmp_path/f'stages/probing/attempts/{attempt}/work_timing{rank}.json',dict(processed=2,tasks=['causal','localization'],timing=dict(generation_seconds=2.,replay_seconds=3.,causal_seconds=4.),seconds=10.))
    result=report_probing_timing(tmp_path,{})
    assert len(result['records'])==3
    assert result['records'][0]['shared_generation_seconds']==2.
    assert result['records'][0]['shared_replay_seconds']==3.
    assert 'total_seconds' not in result
    assert len(result['sources'])==3

def test_prompt_finalize_and_figures_without_run_or_artifacts(tmp_path,monkeypatch):
    from test_internvl_topk_export import export_fixture
    from internvl_sum24.data import prepare_prompt
    from internvl_sum24 import stage_reporting as report
    from internvl_sum24 import plotting
    source=tmp_path/'source';export_fixture(source)
    root=tmp_path/'output';prepare_prompt(source,root/'prompt',expected_count=3)
    assert report.finalize_stage(root,'prompt')['questions']==3
    assert not (root/'run.json').exists()
    assert report.verify_stage(root,'prompt')
    calls=[]
    def plot(mean,out,dpi):
        calls.append(mean.shape);out.mkdir(exist_ok=True);file=out/'prompt.png';file.write_bytes(b'figure');return [file]
    monkeypatch.setattr(plotting,'plot_prompt',plot)
    assert report.plot_stage(root,'prompt')==[root/'figures/prompt.png']
    assert calls==[(1536,)]
    assert not (root/'run.json').exists()
