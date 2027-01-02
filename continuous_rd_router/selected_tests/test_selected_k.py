import ast
import base64
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zlib
import numpy as np
import pytest
import torch
from internvl_benchmark.store import atomic_json,identity
from selected_k_eval.plan import unique_jobs
from selected_k_eval.runtime import reference_tokens,find_references,partition_jobs,batch_jobs,nll_for_jobs
from selected_k_eval.report import measured_lookup,read_measurements,degradation


def test_nine_target_defaults_include_16_and_76():
    from selected_k_eval import TARGETS
    assert TARGETS==(8,16,32,64,76,128,153,256,512)


def test_reference_token_policy_is_exact_and_never_retokenizes():
    assert reference_tokens([11,12,92542])==[11,12]
    assert reference_tokens([92542])==[92542]
    assert reference_tokens([])==[92542]
    assert reference_tokens([11,92542,12])==[11,92542,12]
    with pytest.raises(ValueError):reference_tokens('decoded answer')
    with pytest.raises(ValueError):reference_tokens([1.5])
    with pytest.raises(ValueError):reference_tokens([-1])


def test_reference_checksum_rejects_changed_answers(tmp_path):
    p=tmp_path/'predictions.jsonl';p.write_bytes(b'{"generated_ids":[1,2]}\n')
    sha=hashlib.sha256(p.read_bytes()).hexdigest()
    assert find_references(str(p),sha)==p
    with pytest.raises(ValueError):find_references(str(p),'wrong')
    with pytest.raises(FileNotFoundError):find_references('',sha,root=tmp_path/'missing')


def test_deduplicate_across_models_targets_and_fixed_controls():
    selected={'rd_e4':np.array([[8,43],[43,76],[43,153]]),
              'rd_e7':np.array([[8,43],[43,76],[64,153]])}
    jobs=unique_jobs(selected,(8,76,153))
    assert len(jobs)==len(set(map(tuple,jobs)))
    assert (0,8) not in map(tuple,jobs) and (0,64) not in map(tuple,jobs)
    assert set(map(tuple,jobs))=={(0,43),(1,43),(0,76),(1,76),(0,153),(1,153)}


def test_two_gpu_partition_keeps_frames_and_batches_have_one_k():
    qa=[dict(frame_key=f'f{i//2}',prompt_length=1630+i) for i in range(8)]
    jobs=[[i,k] for i in range(8) for k in (43,76,153)]
    parts=partition_jobs(jobs,qa,[5]*8,2)
    assert sorted(sum(parts,[]))==sorted(jobs)
    frame_sets=[{qa[i]['frame_key'] for i,k in p} for p in parts]
    assert not(frame_sets[0]&frame_sets[1])
    assert parts==partition_jobs(jobs,qa,[5]*8,2)
    for part in parts:
        batches=batch_jobs(part,4)
        assert sum(map(len,batches))==len(part)
        assert all(len(b)<=4 and len({k for _,k in b})==1 for b in batches)


def test_degradation_and_measured_labels_never_interpolate():
    y=degradation(np.array([1.,.9,1.2]),np.ones(3))
    np.testing.assert_allclose(y,[0.,0.,1-np.exp(-.2)])
    nll7=np.ones((3,7))
    values,source=measured_lookup([8,43,153],nll7,{(1,43):.4,(2,153):.2})
    np.testing.assert_array_equal(values,[1.,.4,.2])
    assert source==['measured_7_reused','measured_selected_k','measured_selected_k']
    with pytest.raises(ValueError,match='No teacher-forced label'):measured_lookup([8,44,153],nll7,{(1,43):.4,(2,153):.2})


def test_real_chunked_nll_matches_full_logits_and_singletons():
    from internvl_benchmark.adapter import fuse_and_compact
    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__();self.layers=[SimpleNamespace(attention=SimpleNamespace())]
        def forward(self,inputs_embeds,attention_mask,position_ids=None,**kwargs):
            masked=inputs_embeds*attention_mask[:,:,None]
            return SimpleNamespace(last_hidden_state=inputs_embeds+.0001*masked.cumsum(1))
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self.embedding=torch.nn.Embedding(10,2048)
            self.model=Decoder();self.output=torch.nn.Linear(2048,10,bias=False)
        def get_input_embeddings(self):return self.embedding
    torch.manual_seed(19);model=Model().eval()
    rng=np.random.default_rng(12)
    features=rng.normal(0,.01,size=(2,6,256,2048)).astype('float16')
    reader=SimpleNamespace(index={'f0':0,'f1':1},__getitem__=None)
    class Reader:
        index={'f0':0,'f1':1}
        def __getitem__(self,i):return features[i]
    prepared=[dict(input_ids=[1]+[3]*1536+[4]+answer,image_positions=list(range(1,1537)),answer_len=len(answer))
              for answer in ([5,6],[7,8,9])]
    qa=[dict(frame_key='f0'),dict(frame_key='f1')]
    order=np.tile(np.arange(1536),(2,1))
    jobs=[[0,43],[1,95]]
    measured=nll_for_jobs(model,prepared,qa,Reader(),order,jobs)
    singleton=[nll_for_jobs(model,prepared,qa,Reader(),order,[j])[0] for j in jobs]
    np.testing.assert_allclose(measured,singleton,rtol=1e-6,atol=1e-6)
    batch=[dict(prepared[i],selection=list(range(k))) for i,k in jobs]
    fused=fuse_and_compact(model,batch,features,topk=True)
    hidden=model.model(inputs_embeds=fused['inputs_embeds'],attention_mask=fused['attention_mask']).last_hidden_state
    logits=model.output(hidden).float();labels=torch.full_like(fused['input_ids'],-100)
    for i,p in enumerate(batch):labels[i,-p['answer_len']:]=fused['input_ids'][i,-p['answer_len']:]
    losses=torch.nn.functional.cross_entropy(logits[:,:-1].transpose(1,2),labels[:,1:],ignore_index=-100,reduction='none')
    full=(losses.sum(1)/labels.ne(-100).sum(1)).detach().numpy()
    np.testing.assert_allclose(measured,full,rtol=1e-6,atol=1e-6)
    assert np.isfinite(nll_for_jobs(model,prepared,qa,Reader(),order,[[0,1536]])).all()
    with pytest.raises(ValueError):nll_for_jobs(model,prepared,qa,Reader(),order,[[0,1536],[1,43]])


def test_measurement_journals_resume_validate_and_refuse_missing_or_tampered(tmp_path):
    fingerprint='synthetic-only'
    parts=[[[0,43],[1,95]],[[2,76]]]
    plan=dict(fingerprint=fingerprint)
    atomic_json(tmp_path/'execution_spec.json',dict(fingerprint=fingerprint,partitions=parts,batch_size=4))
    atomic_json(tmp_path/'jobs.json',sum(parts,[]))
    for rank,part in enumerate(parts):
        folder=tmp_path/f'gpu_{rank}';(folder/'batches').mkdir(parents=True)
        atomic_json(folder/'complete.json',dict(fingerprint=fingerprint,jobs=len(part)))
        atomic_json(folder/'preflight.json',dict(fingerprint=fingerprint,passed=True))
        for b,jobs in enumerate(batch_jobs(part,4)):
            values=[.1+row*.01 for row,k in jobs]
            atomic_json(folder/'batches'/f'{b:06d}.json',dict(fingerprint=fingerprint,jobs=jobs,nll=values,
                        payload_sha=identity(values),seconds=1.))
    measured,_=read_measurements(tmp_path,plan)
    assert set(measured)=={(0,43),(1,95),(2,76)}
    assert read_measurements(tmp_path,plan)[0]==measured
    path=tmp_path/'gpu_0/batches/000000.json';payload=json.loads(path.read_text());payload['nll'][0]=9
    atomic_json(path,payload)
    with pytest.raises(ValueError):read_measurements(tmp_path,plan)


def test_notebook_only_internal_no_training_and_bundled_code_current():
    here=Path(__file__).resolve().parents[1]
    nb_path=here/'kaggle_internal_selected_k_e4_e7.ipynb'
    if not nb_path.exists():pytest.skip('Source-only execution inside embedded notebook')
    nb=json.loads(nb_path.read_text(encoding='utf8'))
    code='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
    assert 'run_selected_k.py' in code and "'train'" not in code and "'generate'" not in code
    for c in nb['cells']:
        if c['cell_type']=='code':compile(''.join(c['source']),c['id'],'exec')
    tree=ast.parse(''.join(nb['cells'][1]['source']))
    encoded=next(n.value.args[0].args[0].value for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='payload' for t in n.targets))
    files=json.loads(zlib.decompress(base64.b64decode(encoded)))
    for p in (here/'selected_k_eval').glob('*.py'):
        assert files['selected_k_eval/'+p.name]==p.read_text(encoding='utf8')
    assert 'router_kaggle.py' in files


def test_final_report_uses_measured_nll_and_emits_all_variants(tmp_path,monkeypatch):
    import selected_k_eval.report as report
    from selected_k_eval import TARGETS,EXPERIMENTS
    targets=list(TARGETS);n=3
    plan=dict(fingerprint='synthetic-test-only',seed=42,targets=targets,
              policy=dict(references_sha256='synthetic-references'))
    nll_ref=np.full(n,.1)
    nll7=np.tile(np.linspace(.8,.15,7),(n,1))
    np.savez(tmp_path/'labels.npz',nll_ref=nll_ref,nll7=nll7,prompt_length=np.arange(n)+1630,
             ids=np.array([f'synthetic-{i}' for i in range(n)]))
    allocations={e:np.full((len(targets),n),43 if e in ('rd_e4','rd_e7') else 32) for e in EXPERIMENTS}
    np.savez(tmp_path/'allocations.npz',**allocations)
    np.savez(tmp_path/'predicted_degradation.npz',**{e:np.full((len(targets),n),.999) for e in EXPERIMENTS})
    atomic_json(tmp_path/'calibration.json',{e:[dict(lam=.1,source='validation',mean_k=t) for t in targets] for e in EXPERIMENTS})
    measured={(i,k):.2 for i in range(n) for k in (43,76,153)}
    monkeypatch.setattr(report,'validate_plan',lambda output:plan)
    monkeypatch.setattr(report,'read_measurements',lambda output,p:(measured,1.))
    frame=report.finalize(tmp_path)
    assert set(frame.experiment)==set(EXPERIMENTS)|{'fixed_k','oracle'}
    assert len(frame)==9*len(targets)
    dense=frame[frame.experiment.isin(['rd_e4','rd_e7'])]
    np.testing.assert_allclose(dense.deg_pct,100*(1-np.exp(-.1)),rtol=0,atol=1e-10)
    fixed_new=frame[(frame.experiment=='fixed_k')&frame.target.isin([76,153])]
    assert (fixed_new.evaluation_source=='measured_selected_k').all()
    assert all((tmp_path/name).is_file() for name in ('pareto.png','pareto.pdf','pareto_cvar95.png','summary.csv','allocation.csv'))
