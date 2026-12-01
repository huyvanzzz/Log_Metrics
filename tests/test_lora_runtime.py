import json
from pathlib import Path
import pytest


def fixture_artifacts(tmp_path):
    path=tmp_path/'inputs'; path.mkdir()
    receipt=dict(fingerprint='inputs',counts=dict(train=5,val=2,test=3))
    (path/'receipt.json').write_text(json.dumps(receipt))
    return dict(model_dir=str(tmp_path/'model'),model_identity={'weights':'frozen'},
                inputs_dir=str(path),inputs_receipt=receipt)


def test_profile_requires_explicit_approval_and_fixed_effective_batch():
    from internvl_lora.runtime import approved_profile
    report=dict(backend='sdpa',selected=dict(microbatch=8,gradient_accumulation_steps=8,checkpointing=True,passed=True))
    with pytest.raises(ValueError,match='approve'):
        approved_profile(report,False)
    profile=approved_profile(report,True)
    assert profile['microbatch']*profile['gradient_accumulation_steps']==64
    report['selected']['gradient_accumulation_steps']=4
    with pytest.raises(ValueError,match='64'):
        approved_profile(report,True)


def test_resume_rejects_batch_change_before_overwriting(tmp_path):
    from internvl_lora.runtime import prepare_run
    artifacts=fixture_artifacts(tmp_path)
    cache=dict(manifest={'payload_sha256':'cache'},path='/local/cache')
    profile=dict(microbatch=8,gradient_accumulation_steps=8,checkpointing=True,backend='sdpa')
    config=prepare_run(tmp_path/'out',tmp_path/'drive',artifacts,cache,profile)
    before=Path(config).read_bytes()
    changed=dict(profile,microbatch=16,gradient_accumulation_steps=4)
    with pytest.raises(ValueError,match='identity'):
        prepare_run(tmp_path/'out',tmp_path/'drive',artifacts,cache,changed)
    assert Path(config).read_bytes()==before
    assert prepare_run(tmp_path/'out',tmp_path/'drive',artifacts,cache,profile)==config


def test_resume_new_local_session_checks_drive_identity(tmp_path):
    from internvl_lora.runtime import prepare_run
    a=fixture_artifacts(tmp_path); c=dict(manifest={},path='/cache')
    p=dict(microbatch=8,gradient_accumulation_steps=8,checkpointing=False,backend='sdpa')
    prepare_run(tmp_path/'one',tmp_path/'drive',a,c,p)
    with pytest.raises(ValueError,match='identity'):
        prepare_run(tmp_path/'two',tmp_path/'drive',a,c,dict(p,microbatch=4,gradient_accumulation_steps=16))


def test_pull_guard_detects_lora_process(tmp_path,monkeypatch):
    import importlib.util,sys,types
    spec=importlib.util.spec_from_file_location('setup_lora','scripts/kaggle_source_setup.py')
    helper=importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    module=types.ModuleType('internvl_lora.runtime')
    class Live:
        def poll(self):return None
    module._PROCESSES={1:Live()}
    monkeypatch.setitem(sys.modules,module.__name__,module)
    with pytest.raises(RuntimeError,match='worker'):
        helper.ensure_no_workers([tmp_path])


def test_worker_rejects_edited_operational_profile(tmp_path):
    from internvl_lora.runtime import prepare_run,validate_run
    from internvl_benchmark.store import read_json
    a=fixture_artifacts(tmp_path)
    c=dict(manifest={},path='/cache')
    p=dict(microbatch=8,gradient_accumulation_steps=8,checkpointing=False,backend='sdpa')
    path=prepare_run(tmp_path/'out',tmp_path/'drive',a,c,p)
    config=read_json(path);config['profile']=dict(p,microbatch=16,gradient_accumulation_steps=4)
    with pytest.raises(ValueError,match='profile'):
        validate_run(config)
