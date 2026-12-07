import numpy as np
import pytest
from internvl_benchmark.store import atomic_json,atomic_jsonl,identity,digest


def fixture_run(tmp_path,tasks=None):
    from internvl_compact_checks.state import new_schedule
    rows=[dict(sample_id=str(i),localization_targets={'with_coordinates':[{'object_tag':'x'}] if i<3 else [],'without_coordinates':[]}) for i in range(5)]
    atomic_jsonl(tmp_path/'inputs.jsonl',rows)
    run=dict(schema='internvl-compact-checks-v1',top_k=64,batch_size=2,tasks=tasks or ['causal_16'],work_ids=[r['sample_id'] for r in rows],identities=dict(generation='g',shared='s',causal='c'),inputs_sha256=digest(tmp_path/'inputs.jsonl'),execution={})
    run['batches']=new_schedule(rows,run['work_ids'],2)
    return run,rows


def test_schedule_expands_without_reassigning_old_batches(tmp_path):
    from internvl_compact_checks.state import new_schedule
    ids=[str(i) for i in range(7)];rows=[dict(sample_id=i) for i in ids]
    old=new_schedule(rows,ids[:3],2)
    result=new_schedule(rows,ids,2,previous=old)
    assert result[:len(old)]==old
    flat=[i for b in result for i in b['sample_ids']]
    assert sorted(flat)==ids and len(flat)==len(set(flat))
    assert [sum(len(b['sample_ids']) for b in old if b['rank']==r) for r in (0,1)]==[2,1]


def test_journals_are_checked_and_generation_k_independent(tmp_path):
    from internvl_compact_checks.state import save_record,load_record
    run,_=fixture_run(tmp_path)
    save_record(tmp_path,run,'0','generation',{'record':{'sample_id':'0','generation_status':'valid'}})
    assert load_record(tmp_path,dict(run,top_k=1),'0','generation')[0]['record']['sample_id']=='0'
    save_record(tmp_path,run,'0','baseline',{},dict(score=np.array(-1.),count=np.array(1),valid=np.array(True)))
    arrayfile=next((tmp_path/'work/generation').glob('*.npz'))
    arrayfile.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='checksum'):
        load_record(tmp_path,run,'0','generation')


def test_state_fingerprint_and_relative_mapping(tmp_path):
    from internvl_compact_checks.state import read_run,publish_run
    run,_=fixture_run(tmp_path)
    publish_run(tmp_path,run)
    assert read_run(tmp_path)['inputs_sha256']==run['inputs_sha256']
    raw=__import__('json').loads((tmp_path/'run.json').read_text());raw['top_k']=1
    atomic_json(tmp_path/'run.json',raw)
    with pytest.raises(ValueError,match='fingerprint'):
        read_run(tmp_path)


def test_config_rejects_bad_options():
    from internvl_compact_checks.config import validate_options
    for k in (True,0,1537,2.5):
        with pytest.raises(ValueError):validate_options(k,8,['causal_16'])
    with pytest.raises(ValueError):validate_options(64,8,['causal_16','causal_16'])
    with pytest.raises(ValueError):validate_options(64,8,['benchmark'])


@pytest.mark.parametrize('stage,meta,arrays',[
    ('ranking_16',{},dict(map=np.ones(1536,dtype='f4'),valid=np.array(True))),
    ('ranking_sum24',{},dict(map=np.zeros(12,dtype='f4'),valid=np.array(True))),
    ('baseline',{},dict(score=np.array(float('nan')),count=np.array(1),valid=np.array(True))),
    ('condition_top_16_keep',dict(selected_indices=list(range(63))),dict(score=np.array(-1.),drop=np.array(.3),valid=np.array(True))),
    ('phrase_16',dict(localization=[dict(partition='with_coordinates',decisions=[],map_indices=[0])]),dict(maps=np.zeros((1,1536),dtype='f4'))),
])
def test_reject_semantically_invalid_commits(tmp_path,stage,meta,arrays):
    from internvl_compact_checks.state import save_record
    run,_=fixture_run(tmp_path)
    with pytest.raises(ValueError):save_record(tmp_path,run,'0',stage,meta,arrays)
