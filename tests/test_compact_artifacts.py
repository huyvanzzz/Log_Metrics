from pathlib import Path
import pytest
from internvl_benchmark.store import atomic_jsonl,identity,digest


def inputs():
    rows=[dict(sample_id=str(i),localization_targets={'with_coordinates':[{'object_tag':'x'}] if i<3 else [],'without_coordinates':[]}) for i in range(5)]
    return rows,dict(model='m',cache='c',prepared='p',filtered='f'),dict(merged_model_dir='merged',cache_dir='cache')


def test_add_causal_keeps_old_generation_schedule(tmp_path,monkeypatch):
    from internvl_compact_checks import artifacts,state
    monkeypatch.setattr(artifacts,'_resolve_inputs',lambda *a,**k:inputs())
    monkeypatch.setattr(artifacts,'execution_identity',lambda:{})
    monkeypatch.setattr(state,'execution_identity',lambda:{})
    p=artifacts.prepare_run_impl(tmp_path,tasks=['localization_16'],batch_size=2)
    old=state.read_run(p)
    assert len(old['work_ids'])==3
    p=artifacts.prepare_run_impl(tmp_path,tasks=['localization_16','causal_16'],batch_size=2)
    new=state.read_run(p)
    assert new['batches'][:len(old['batches'])]==old['batches']
    assert len(new['work_ids'])==5
    assert old['identities']==new['identities']


def test_changed_k_fails_before_resolving_artifacts(tmp_path,monkeypatch):
    from internvl_compact_checks import artifacts
    monkeypatch.setattr(artifacts,'_resolve_inputs',lambda *a,**k:inputs())
    monkeypatch.setattr(artifacts,'execution_identity',lambda:{})
    artifacts.prepare_run_impl(tmp_path,tasks=['causal_16'])
    monkeypatch.setattr(artifacts,'_resolve_inputs',lambda *a,**k:pytest.fail('external resolve before reject'))
    with pytest.raises(ValueError,match='OUTPUT'):
        artifacts.prepare_run_impl(tmp_path,tasks=['causal_16'],top_k=32)


def test_report_does_not_resolve_artifacts(tmp_path,monkeypatch):
    from internvl_compact_checks import artifacts
    monkeypatch.setattr(artifacts,'_resolve_inputs',lambda *a,**k:inputs())
    monkeypatch.setattr(artifacts,'execution_identity',lambda:{})
    p=artifacts.prepare_run_impl(tmp_path,tasks=['causal_16'])
    monkeypatch.setattr(artifacts,'_resolve_inputs',lambda *a,**k:pytest.fail('report opened artifacts'))
    monkeypatch.setattr(artifacts,'task_complete',lambda *a,**k:True)
    assert artifacts.prepare_run_impl(tmp_path,tasks=['causal_16'],mode='report')==p



def test_preparing_during_pending_command_rejected(tmp_path,monkeypatch):
    from internvl_compact_checks.artifacts import _idle
    from internvl_benchmark.store import atomic_json
    monkeypatch.setattr('internvl_compact_checks.runtime.pid_alive',lambda pid:True)
    atomic_json(tmp_path/'workers/worker0.json',dict(pid=100,rank=0,attempt='a'))
    atomic_json(tmp_path/'workers/status0.json',dict(state='idle',attempt='a'))
    atomic_json(tmp_path/'commands/active.json',dict(id='pending',attempt='a',task='shared'))
    with pytest.raises(RuntimeError,match='command'):_idle(tmp_path)


def test_merged_artifact_requires_loadable_payload():
    from internvl_compact_checks.artifacts import require_artifact_files
    with pytest.raises(ValueError):require_artifact_files({'files':{'model.safetensors':'x'}})
