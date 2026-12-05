import json
import pytest
import torch


def recipe():
    return dict(peft_type='LORA',r=32,lora_alpha=64,lora_dropout=.05,bias='none',
                target_modules=['attention.wqkv','attention.wo','feed_forward.w1','feed_forward.w2','feed_forward.w3'],
                base_model_name_or_path='OpenGVLab/InternVL2_5-2B',
                revision='573169ee54df216786bb9a189e9a32a060a008cf')


def test_recipe_rejects_other_base_or_vision_adapter():
    from internvl_analysis.checkpoint import validate_adapter_config
    validate_adapter_config(recipe())
    for change in [dict(r=16),dict(revision='main'),dict(modules_to_save=['vision_model']),dict(use_dora=True),dict(target_modules=['vision_model.proj'])]:
        with pytest.raises(ValueError): validate_adapter_config(dict(recipe(),**change))


@pytest.mark.parametrize('targets',[
    ['wqkv','w1','w3','w2','wo'],
    ['model.layers.0.attention.wqkv','attention.wo','w1','feed_forward.w2','w3'],
])
def test_recipe_accepts_peft_short_target_names_without_rewriting(targets):
    from internvl_analysis.checkpoint import validate_adapter_config
    config=dict(recipe(),target_modules=targets)
    assert validate_adapter_config(config) is config
    assert config['target_modules']==targets


@pytest.mark.parametrize('targets',[
    ['wqkv','wo','w1','w2'],
    ['wqkv','wo','w1','w2','w3','proj'],
    ['q_proj','k_proj','v_proj','wo','w1','w2','w3'],
    ['wqkv','wo','w1','w2',None],
])
def test_short_names_do_not_disable_target_validation(targets):
    from internvl_analysis.checkpoint import validate_adapter_config
    with pytest.raises(ValueError):validate_adapter_config(dict(recipe(),target_modules=targets))


def test_near_tie_is_diagnostic_but_large_error_stops():
    from internvl_analysis.parity import compare_logits
    result=compare_logits(torch.tensor([[1.,1.001,0.]]),torch.tensor([[1.001,1.,0.]]))
    assert result['near_tie_compatible'] and result['argmax_mismatches']==1
    assert result['mismatches'][0]['reference_margin']>0
    with pytest.raises(ValueError,match='logit'): compare_logits(torch.tensor([[3.,0.]]),torch.tensor([[0.,3.]]))
    with pytest.raises(ValueError,match='finite'): compare_logits(torch.tensor([[float('nan')]]),torch.ones(1,1))


def test_manifest_hashes_and_partial_rejected(tmp_path):
    from internvl_analysis.checkpoint import verify_artifact,sha256_file
    (tmp_path/'model.safetensors').write_bytes(b'fixture')
    with pytest.raises(ValueError,match='complete'): verify_artifact(tmp_path)
    manifest=dict(status='complete',schema='internvl-analysis-merged-v1',dtype='float16',files={'model.safetensors':sha256_file(tmp_path/'model.safetensors')})
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    assert verify_artifact(tmp_path)['dtype']=='float16'
    (tmp_path/'model.safetensors').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='hash'): verify_artifact(tmp_path)


def test_controller_uses_fresh_cpu_subprocess_and_requires_success(tmp_path,monkeypatch):
    from internvl_analysis import checkpoint
    monkeypatch.setattr(checkpoint,'resolve_adapter',lambda *a,**k:{'path':'adapter','repo':'r','revision':'a'*40,'hashes':{}})
    monkeypatch.setattr(checkpoint,'base_identity',lambda p:{'base':'fixed'})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PYTHONPATH',str(tmp_path/'existing_source'))
    calls=[]
    original_popen=checkpoint.subprocess.Popen
    def failed(command,**kwargs):
        calls.append((command,kwargs));return type('Process',(),{'pid':134985,'wait':lambda self,timeout=None:1})()
    monkeypatch.setattr(checkpoint.subprocess,'Popen',failed)
    with pytest.raises(RuntimeError,match='merge'): checkpoint.prepare_model('base','r','main',tmp_path/'merged')
    assert calls[0][0][1:3]==['-m','internvl_analysis.merge_worker']
    assert calls[0][1]['env']['CUDA_VISIBLE_DEVICES']==''
    import os
    from pathlib import Path
    paths=calls[0][1]['env']['PYTHONPATH'].split(os.pathsep)
    assert paths[0]==str(Path(checkpoint.__file__).resolve().parent.parent)
    assert str(tmp_path/'existing_source') in paths
    # Exercise a fresh interpreter from outside the checkout, as on Kaggle.
    import subprocess
    monkeypatch.setattr(checkpoint.subprocess,'Popen',original_popen)
    result=subprocess.run([calls[0][0][0],'-c',
        'import importlib.util; assert importlib.util.find_spec("internvl_analysis.merge_worker")'],
        env=calls[0][1]['env'],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_module_merge_matches_independent_fp32_oracle():
    from peft.tuners.lora.layer import Linear
    from internvl_analysis.merge_worker import merge_module
    layer=Linear(torch.nn.Linear(7,5,bias=False),'default',r=3,lora_alpha=6,lora_dropout=0)
    with torch.no_grad(): layer.lora_B['default'].weight.normal_(0,.02)
    expected=layer.base_layer.weight.detach().clone()+2*(layer.lora_B['default'].weight @ layer.lora_A['default'].weight)
    merge_module(layer)
    torch.testing.assert_close(layer.base_layer.weight,expected)
    assert layer.merged


def test_hash_manifest_rejects_path_escape(tmp_path):
    from internvl_analysis.checkpoint import verify_artifact
    (tmp_path/'manifest.json').write_text(json.dumps(dict(status='complete',schema='internvl-analysis-merged-v1',dtype='float16',files={'../other':'bad'})))
    with pytest.raises(ValueError,match='hash'):verify_artifact(tmp_path)


def test_interrupted_merge_is_registered_terminated_and_unregistered(tmp_path,monkeypatch):
    from internvl_analysis import checkpoint
    monkeypatch.setattr(checkpoint,'resolve_adapter',lambda *a,**k:{'path':'adapter','repo':'r','revision':'a'*40,'hashes':{}})
    monkeypatch.setattr(checkpoint,'base_identity',lambda p:{'base':'fixed'})
    monkeypatch.setattr(checkpoint.tempfile,'gettempdir',lambda:str(tmp_path/'temp'))
    registration=tmp_path/'temp'/'internvl-analysis-processes'/'worker-134986.json'
    class Process:
        pid=134986
        stopped=False
        def wait(self,timeout=None):
            if self.stopped:return 1
            assert registration.exists() and self.pid in checkpoint._PROCESSES
            raise KeyboardInterrupt
        def poll(self):return 1 if self.stopped else None
        def terminate(self):self.stopped=True
    process=Process();monkeypatch.setattr(checkpoint.subprocess,'Popen',lambda *a,**k:process)
    with pytest.raises(KeyboardInterrupt):checkpoint.prepare_model('base','r','main',tmp_path/'merged')
    assert process.stopped and not registration.exists() and process.pid not in checkpoint._PROCESSES
