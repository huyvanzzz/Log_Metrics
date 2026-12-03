import json
import numpy as np
import pytest
from smolvlm_probing.state import save_record, atomic_json, fingerprint
from smolvlm_localization_layers import runtime


def make_run(tmp_path):
    from test_probing_localization import target, SubwordTokenizer
    from smolvlm_probing.localization import match_targets
    tokenizer = SubwordTokenizer()
    t = target()
    decisions = match_targets(tokenizer,tokenizer.encode('White sedan'),[t])
    rows = [dict(sample_id='a',frame_id='f',question='What?',camera_paths=['a']*6,
        input_ids=[1,2],localization_targets=dict(with_coordinates=[t],without_coordinates=[]))]
    identities = dict(generation='gen',baseline='base',preflight='base',localization='loc')
    config = dict(version=1,method='direct_generated_phrase_singleton_17_22_v1',layer_indices=[17,22],
        output_root=str(tmp_path),identity=identities,shard_count=1,dataset_fingerprint='fixture',
        measurement_sources=runtime.measurement_sources(), versions=runtime._library_versions())
    path = runtime.write_run(tmp_path,config,rows,mode='measure')
    maps = np.zeros((1,2,384),np.float32);maps[0,0,0]=.8;maps[0,1,64]=.9
    base = dict(sample_id='a',status='complete',response='White sedan',generated_ids=tokenizer.encode('White sedan'),
        stop_reason='eos',generation_status='valid',score={},
        target_decisions=dict(with_coordinates=decisions,without_coordinates=[]))
    save_record(tmp_path,'baseline',base,'base',target_maps=maps,ranking=np.zeros((0,384),np.float32))
    return path


def test_localization_only_cpu_stage_resume_and_aggregation(tmp_path):
    from smolvlm_localization_layers.worker import run_worker
    path = make_run(tmp_path)
    assert runtime.resolve_run_mode(tmp_path)=='resume'
    run_worker(path,'localization',0)
    assert runtime.resolve_run_mode(tmp_path)=='plot'
    first = runtime.load_results(path)
    groups=first['summary']['with_coordinates']['groups']
    assert [g['layers'] for g in groups]==[[17,17],[22,22]]
    assert [g['correct'] for g in groups]==[1,0]
    assert [g['total'] for g in groups]==[1,1]
    assert first['metadata']['input_questions']==1
    run_worker(path,'localization',0)
    assert runtime.load_results(path)['summary']==first['summary']
    assert not (tmp_path/'state'/'causal').exists()


def test_reject_legacy_or_causal_identity_and_tampering(tmp_path):
    path=make_run(tmp_path)
    run=json.loads(path.read_text());run['identity']['causal']='old'
    run['fingerprint']=fingerprint(run['identity']);atomic_json(path,run)
    with pytest.raises(ValueError,match='localization-only'):
        runtime.read_run(path)


def test_reject_old_group_map_geometry(tmp_path):
    path=make_run(tmp_path)
    ids=['a']
    from smolvlm_probing.state import load_stage
    baseline=load_stage(tmp_path,'baseline',ids,'base')['a'][0]
    # A valid checksum cannot disguise a different layer geometry.
    file=next((tmp_path/'state'/'baseline').glob('*.npz'));file.unlink()
    save_record(tmp_path,'baseline',baseline,'base',target_maps=np.zeros((1,6,384),np.float32))
    from smolvlm_localization_layers.worker import run_worker
    with pytest.raises(ValueError,match='group count'):
        run_worker(path,'localization',0)


def test_plot_does_not_resolve_model(tmp_path,monkeypatch):
    monkeypatch.setattr(runtime,'resolve_artifacts',lambda *a,**k:pytest.fail('must not resolve inputs'))
    with pytest.raises(FileNotFoundError):
        runtime.prepare_run(tmp_path,mode='plot')


def test_singleton_preflight_native_eager_and_cached_no_perturbation(monkeypatch):
    import torch
    import copy
    from test_attention_collector import fixture
    from smolvlm_localization_layers.preflight import numerical_preflight
    model,batch,_,_=fixture(questions=('What?','What is visible? A road. A car.'))
    text=model.native.model.text_model
    originals=list(text.layers)
    text.layers=torch.nn.ModuleList([copy.deepcopy(originals[i%2]) for i in range(23)])
    for i,layer in enumerate(text.layers):layer.self_attn.layer_idx=i
    text.config.num_hidden_layers=23
    model.eval()
    tokens=model.processor.tokenizer.encode('A car.',add_special_tokens=False)
    eos=model.native.generation_config.eos_token_id
    monkeypatch.setattr(model,'generate_from_features',lambda **kw:torch.tensor([tokens+[eos],tokens+[eos]]))
    import smolvlm_probing.measurement as measurement
    monkeypatch.setattr(measurement,'measure_causal',lambda *a,**k:pytest.fail('no causal'))
    receipt=numerical_preflight(model,batch)
    assert receipt['layer_indices']==[17,22]
    assert receipt['singleton_target_maps_parity']
    assert receipt['cached_decode_attention_parity']
    assert receipt['causal_perturbation'] is False
    assert all(not layer.self_attn._forward_pre_hooks for layer in text.layers)


def test_baseline_generation_commit_survives_replay_crash_then_resumes(tmp_path,monkeypatch):
    import copy
    import torch
    from transformers import Idefics3ForConditionalGeneration
    from test_smolvlm_model import tiny_components
    from test_probing_localization import target
    from smolvlm_inference.model import CachedSmolVLM
    from smolvlm_inference.pruning_text import PruningBatchCollator
    import smolvlm_localization_layers.worker as worker
    import smolvlm_localization_layers.preflight as preflight
    import smolvlm_probing.measurement as measurement
    native,processor=tiny_components()
    cfg=copy.deepcopy(native.config)
    cfg.vision_config.image_size=64
    cfg.text_config.max_position_embeddings=2048
    cfg.text_config.num_hidden_layers=23
    native=Idefics3ForConditionalGeneration._from_config(cfg,
        attn_implementation={'vision_config':'eager','text_config':'sdpa'})
    model=CachedSmolVLM(native,processor).eval()
    item=dict(question='What?',answer='unused',sample_id='a',eval_id=0,
        visual_features=torch.randn(6,256,8))
    collator=PruningBatchCollator(processor,image_seq_len=64,max_length=2048)
    row=dict(sample_id='a',frame_id='f',question='What?',camera_paths=['a']*6,input_ids=[1,2],
        localization_targets=dict(with_coordinates=[target(text='A car')],without_coordinates=[]))
    config=dict(version=1,method=runtime.POLICY,layer_indices=[17,22],output_root=str(tmp_path),
        identity=dict(generation='gen',baseline='base',preflight='base',localization='loc'),
        shard_count=1,dataset_fingerprint='fixture',measurement_sources=runtime.measurement_sources(),
        versions=runtime._library_versions())
    path=runtime.write_run(tmp_path,config,[row],mode='measure')
    monkeypatch.setattr(worker,'_inference_context',lambda *args:(model,None))
    monkeypatch.setattr(worker,'_batch',lambda *args:collator([item]))
    monkeypatch.setattr(preflight,'numerical_preflight',lambda *args:dict(native_attention_parity=True))
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda *args:'CPU fixture')
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda *args:0)
    calls=[]
    tokens=processor.tokenizer.encode('A car.',add_special_tokens=False)
    def generate(**kwargs):
        calls.append(kwargs['generation_config'].max_new_tokens)
        return torch.tensor([tokens+[model.native.generation_config.eos_token_id]])
    monkeypatch.setattr(model,'generate_from_features',generate)
    original=measurement.collect_baseline
    monkeypatch.setattr(measurement,'collect_baseline',lambda *args,**kwargs:(_ for _ in ()).throw(RuntimeError('crash after generation')))
    with pytest.raises(RuntimeError,match='crash after generation'):
        worker.run_worker(path,'baseline',0)
    assert calls==[64]
    monkeypatch.setattr(measurement,'collect_baseline',original)
    worker.run_worker(path,'baseline',0)
    assert calls==[64]  # Original IDs replayed, not regenerated.
    worker.run_worker(path,'localization',0)
    results=runtime.load_results(path)
    assert results['summary']['with_coordinates']['eligible_targets']==1
    assert results['metadata']['layer_indices']==[17,22]
    assert results['responses'][0]['generated_ids']==tokens
    assert not (tmp_path/'state'/'causal').exists()


def test_cleanup_reconnected_pid_requires_verified_ownership(tmp_path,monkeypatch):
    path=make_run(tmp_path)
    run=runtime.read_run(path)
    pidfile=runtime._pid_path(run,'baseline',0)
    atomic_json(pidfile,{'pid':12345})
    killed=[]
    monkeypatch.setattr(runtime.os,'kill',lambda pid,sig:killed.append((pid,sig)))
    monkeypatch.setattr(runtime,'_pid_alive',lambda path:False)
    monkeypatch.setattr(runtime,'_pidfile_worker_matches',lambda *args:False)
    runtime._stop_workers(path,'baseline')
    assert killed==[]
    monkeypatch.setattr(runtime,'_pidfile_worker_matches',lambda *args:True)
    runtime._stop_workers(path,'baseline')
    assert len(killed)==1 and killed[0][0]==12345
    assert pidfile.exists()  # Committed data and diagnostic artifacts retained.


def test_partial_launch_failure_stops_already_started_peer(tmp_path,monkeypatch):
    import torch
    path=make_run(tmp_path)
    run=runtime.read_run(path);run['shard_count']=2;atomic_json(path,run)
    class Process:
        pid=43210
        stopped=False
        def poll(self):return 0 if self.stopped else None
        def terminate(self):self.stopped=True
        def wait(self,timeout=None):return 0
    first=Process();calls=[]
    def popen(*args,**kwargs):
        calls.append(args)
        if len(calls)==2:raise OSError('fixture second GPU launch failure')
        return first
    monkeypatch.setattr(torch.cuda,'device_count',lambda:2)
    monkeypatch.setattr(runtime.subprocess,'Popen',popen)
    monkeypatch.setattr(runtime,'_pid_alive',lambda path:False)
    monkeypatch.setattr(runtime,'_PROCESSES',{})
    with pytest.raises(OSError,match='second GPU'):
        runtime.launch_stage(path,'baseline')
    assert first.stopped
    assert len(calls)==2
