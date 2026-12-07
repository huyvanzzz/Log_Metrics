import numpy as np
import pytest


def test_prompt_shards_commit_merge_reader_and_corruption(tmp_path):
    from internvl_analysis.storage import PromptShard, finalize_prompt, AttentionReader
    config = dict(output=str(tmp_path), fingerprint='fixture', count=5, layers=[0,1], visual_tokens=3, shards=2)
    rows=[dict(row_index=i,sample_id=f'test-{i}',eval_id=i) for i in range(5)]
    for rank in range(2):
        shard=PromptShard(config,rank)
        n=len(shard.rows)
        values=np.stack([np.full((2,3),i/100,dtype='f4') for i in shard.rows])
        shard.commit(0,values)
        assert len(PromptShard(config,rank).done)==n
        with pytest.raises(ValueError,match='commit'):shard.commit(0,values)
    path=finalize_prompt(config,rows,dict(policy='direct'))
    reader=AttentionReader(path)
    assert reader.array.dtype==np.float32 and reader.array.shape==(5,2,3)
    assert reader.lookup('test-3')[0,0]==np.float32(.03)
    np.testing.assert_array_equal(reader.array[:,0,0],np.arange(5,dtype='f4')/100)
    del reader
    payload=tmp_path/'shards'/'prompt-0.npy'
    a=np.load(payload,mmap_mode='r+');a[0]=.02;a.flush();del a
    with pytest.raises(ValueError,match='checksum'):PromptShard(config,0)


def test_journal_atomic_conditions_detect_identity_and_corruption(tmp_path):
    from internvl_analysis.storage import Journal
    journal=Journal(tmp_path,'fingerprint')
    journal.save('random_0_remove','batch-0',dict(ids=['a']),dict(values=np.array([.2],dtype='f4')))
    meta, arrays=journal.load('random_0_remove','batch-0')
    assert meta['ids']==['a'] and arrays['values'][0]==np.float32(.2)
    with pytest.raises(ValueError,match='identity'):Journal(tmp_path,'different').load('random_0_remove','batch-0')
    payload=next(tmp_path.rglob('*.npz'));payload.write_bytes(b'broken')
    with pytest.raises(ValueError,match='checksum'):journal.load('random_0_remove','batch-0')


def test_run_identity_rejects_mismatch_before_mutation(tmp_path):
    from internvl_analysis.runtime import publish_run
    cfg=dict(fingerprint='old',output=str(tmp_path),measurement=dict(value=1))
    publish_run(cfg,[],mode='auto')
    before=(tmp_path/'run.json').read_bytes()
    with pytest.raises(ValueError,match='identity'):
        publish_run(dict(cfg,fingerprint='new'),[],mode='resume')
    assert (tmp_path/'run.json').read_bytes()==before


def test_resume_sources_include_storage_and_runtime_semantics():
    from internvl_analysis.runtime import sources
    hashed=sources()
    assert 'storage.py' in hashed and 'runtime.py' in hashed
    assert 'plotting.py' not in hashed and 'reporting.py' not in hashed


def test_run_layer_axis_is_locked_by_fingerprinted_policy(tmp_path):
    from internvl_analysis.runtime import read_run
    from internvl_benchmark.store import atomic_json,atomic_jsonl,digest,identity
    from internvl_analysis.config import POLICY
    inputs=tmp_path/'inputs.jsonl';atomic_jsonl(inputs,[])
    measurement=dict(policy=dict(POLICY,kind='prompt'))
    config=dict(measurement=measurement,fingerprint=identity(measurement),inputs_file=str(inputs),inputs_sha256=digest(inputs),
        kind='prompt',count=16817,layers=list(range(24)),batch_size=16,shards=2,visual_tokens=1536)
    path=tmp_path/'run.json';atomic_json(path,config)
    assert read_run(path,check_execution=False)['layers']==list(range(24))
    atomic_json(path,dict(config,layers=list(reversed(config['layers']))))
    with pytest.raises(ValueError,match='fingerprinted measurement policy'):read_run(path,check_execution=False)


def test_run_k_is_locked_by_fingerprinted_policy(tmp_path):
    from internvl_analysis.runtime import read_run
    from internvl_benchmark.store import atomic_json,atomic_jsonl,digest,identity
    from internvl_analysis.config import POLICY
    inputs=tmp_path/'inputs.jsonl';atomic_jsonl(inputs,[])
    measurement=dict(policy=dict(POLICY,kind='probing',k=17))
    config=dict(measurement=measurement,fingerprint=identity(measurement),inputs_file=str(inputs),inputs_sha256=digest(inputs),
        kind='probing',count=2581,layers=list(range(24)),batch_size=16,shards=2,visual_tokens=1536,top_k=17)
    path=tmp_path/'run.json';atomic_json(path,config)
    assert read_run(path,check_execution=False)['top_k']==17
    atomic_json(path,dict(config,top_k=64))
    with pytest.raises(ValueError,match='fingerprinted measurement policy'):read_run(path,check_execution=False)
