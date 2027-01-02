import json
from pathlib import Path
import numpy as np
import pytest
from internvl_benchmark.store import atomic_json,atomic_jsonl,digest,identity
from selected_k_eval.fresh import all_jobs,append_references,validate_generated,read_measurements,MODE
from selected_k_eval.runtime import batch_jobs
from selected_k_eval import TARGETS,EXPERIMENTS


def test_default_preparation_generates_references_without_requiring_old_file(monkeypatch,tmp_path):
    import selected_k_eval.fresh as fresh
    import selected_k_eval.runtime as runtime
    seen={}
    def fake_prepare(output,**kwargs):
        seen.update(kwargs);return {'reference_mode':MODE}
    monkeypatch.setattr(fresh,'prepare',fake_prepare)
    result=runtime.prepare(tmp_path,reference_mode=MODE,generation_batch_size=4)
    assert result['reference_mode']==MODE
    assert 'references' not in seen and seen['generation_batch_size']==4


def test_fresh_job_union_includes_ref_and_all_seven_budgets_once():
    from rd_router import K7
    jobs=all_jobs([[0,43],[0,43],[1,76]],2)
    assert len(jobs)==18
    assert len(jobs)==len(set(map(tuple,jobs)))
    assert all([i,k] in jobs for i in range(2) for k in (*K7,1536))
    assert [0,43] in jobs and [1,76] in jobs


def test_fresh_reference_ids_are_preserved_and_eos_policy_is_shared():
    prompts=[dict(input_ids=[1,2],image_positions=[]),dict(input_ids=[3],image_positions=[])]
    refs=[dict(qa_index=0,generated_ids=[5,6,92542]),dict(qa_index=1,generated_ids=[92542])]
    prepared=append_references(prompts,refs,2)
    assert prepared[0]['input_ids']==[1,2,5,6] and prepared[0]['answer_len']==2
    assert prepared[1]['input_ids']==[3,92542] and prepared[1]['answer_len']==1
    assert refs[0]['generated_ids']==[5,6,92542]
    with pytest.raises(ValueError):append_references(prompts,refs+refs[:1],2)


def test_generated_journal_rejects_wrong_qa_and_malformed_generation():
    qa=[dict(qa_id='a')]
    row=dict(qa_index=0,qa_id='a',generated_ids=[5,92542],generated_length=2,stop_reason='eos')
    validate_generated([row],[0],qa)
    with pytest.raises(ValueError):validate_generated([dict(row,qa_id='other')],[0],qa)
    with pytest.raises(ValueError):validate_generated([dict(row,generated_length=1)],[0],qa)


def fresh_fixture(tmp_path):
    n=3;plan=dict(fingerprint='synthetic-fresh-only',seed=42,targets=list(TARGETS),policy=dict(references_sha256='OLD-REF-NOT-USED'))
    qa=[dict(qa_id=f'synthetic-{i}') for i in range(n)]
    atomic_json(tmp_path/'qa.json',qa)
    off_grid=[[i,k] for i in range(n) for k in (43,76,153)]
    atomic_json(tmp_path/'jobs.json',off_grid)
    jobs=all_jobs(off_grid,n)
    parts=[[j for j in jobs if j[0] in (0,2)],[j for j in jobs if j[0]==1]]
    np.save(tmp_path/'order.npy',np.tile(np.arange(1536,dtype='uint16'),(n,1)))
    spec=dict(fingerprint=plan['fingerprint'],reference_mode=MODE,files={},partitions=parts,ranking_source='original_layer17_targets',batch_size=4)
    atomic_json(tmp_path/'execution_spec.json',spec)
    protocol=identity(dict(plan=plan['fingerprint'],spec=spec))
    for rank,part in enumerate(parts):
        folder=tmp_path/f'gpu_{rank}';(folder/'batches').mkdir(parents=True)
        ids=sorted({i for i,k in part})
        refs=[dict(qa_index=i,qa_id=qa[i]['qa_id'],generated_ids=[5,92542],generated_length=2,stop_reason='eos') for i in ids]
        atomic_jsonl(folder/'generated_ids.jsonl',refs)
        batches=batch_jobs(part,4)
        phase=dict(protocol=protocol,plan_fingerprint=plan['fingerprint'],references_sha=digest(folder/'generated_ids.jsonl'),
            order_sha=digest(tmp_path/'order.npy'),members=ids,batches=batches,reference_mode=MODE)
        phase['fingerprint']=identity(phase);atomic_json(folder/'nll_phase.json',phase)
        atomic_json(folder/'complete.json',dict(phase_fingerprint=phase['fingerprint'],jobs=len(part)))
        atomic_json(folder/'preflight.json',dict(passed=True,phase_fingerprint=phase['fingerprint']))
        for b,members in enumerate(batches):
            nll=[.1 if k==1536 else .2+k*1e-6 for i,k in members]
            atomic_json(folder/'batches'/f'{b:06d}.json',dict(fingerprint=phase['fingerprint'],jobs=members,nll=nll,
                        payload_sha=identity(nll),seconds=1.))
    return plan,jobs


def test_fresh_labels_and_journals_are_bound_to_generated_token_ids(tmp_path):
    plan,jobs=fresh_fixture(tmp_path)
    measured,seconds,ref,nll7=read_measurements(tmp_path,plan)
    assert len(measured)==len(jobs)==33
    np.testing.assert_array_equal(ref,[.1,.1,.1])
    assert nll7.shape==(3,7) and seconds>0
    assert len((tmp_path/'full_answers/predictions.jsonl').read_text().splitlines())==3
    path=tmp_path/'gpu_0/generated_ids.jsonl'
    refs=[json.loads(s) for s in path.read_text().splitlines()]
    refs[0]['generated_ids']=[9,92542];atomic_jsonl(path,refs)
    with pytest.raises(ValueError,match='Generated IDs changed'):read_measurements(tmp_path,plan)


def test_fresh_finalization_never_uses_cached_old_nll(tmp_path,monkeypatch):
    import selected_k_eval.report as report
    plan,jobs=fresh_fixture(tmp_path);n=3
    # These intentionally incompatible old labels must never become quality metrics.
    np.savez(tmp_path/'labels.npz',nll_ref=np.full(n,99.),nll7=np.full((n,7),100.),
        prompt_length=np.arange(n)+1630,ids=np.array([f'synthetic-{i}' for i in range(n)]))
    arrays={e:np.full((len(TARGETS),n),43 if e in ('rd_e4','rd_e7') else 32) for e in EXPERIMENTS}
    np.savez(tmp_path/'allocations.npz',**arrays)
    np.savez(tmp_path/'predicted_degradation.npz',**{e:np.full((len(TARGETS),n),.999) for e in EXPERIMENTS})
    atomic_json(tmp_path/'calibration.json',{e:[dict(lam=.1,source='validation',mean_k=t) for t in TARGETS] for e in EXPERIMENTS})
    monkeypatch.setattr(report,'validate_plan',lambda output:plan)
    frame=report.finalize(tmp_path)
    assert set(frame.experiment)==set(EXPERIMENTS)|{'fixed_k','oracle'}
    assert (frame.evaluation_source=='measured_fresh_reference').all()
    assert (frame.reused_7_count==0).all()
    e4=frame[frame.experiment=='rd_e4']
    np.testing.assert_allclose(e4.deg_pct,100*(1-np.exp(-(.2+43e-6-.1))))
    with np.load(tmp_path/'labels_fresh.npz') as labels:np.testing.assert_array_equal(labels['nll_ref'],[.1]*n)
    done=json.loads((tmp_path/'evaluation_complete.json').read_text())
    assert done['baseline_generations']==3 and done['measured_unique_jobs']==33
    assert done['refs_sha']!='OLD-REF-NOT-USED'
