import numpy as np
import pytest
from internvl_benchmark.store import atomic_json,atomic_jsonl,digest,identity


def fixture_config(tmp_path,kind):
    rows=[dict(sample_id=f'test-{i}',eval_id=i,row_index=i,question='what?',answer='car',camera_paths={}) for i in range(3)]
    inputs=tmp_path/'inputs.jsonl';atomic_jsonl(inputs,rows)
    cfg=dict(kind=kind,output=str(tmp_path),count=3,layers=list(range(24)),visual_tokens=1536,shards=2,batch_size=16,
        fingerprint=identity({}),measurement={},inputs_file=str(inputs),inputs_sha256=digest(inputs),source_provenance={})
    path=tmp_path/'run.json';atomic_json(path,cfg)
    return path,cfg,rows


def test_generated_finalize_weighted_means_and_cpu_only_bundle(tmp_path):
    from internvl_analysis.storage import Journal,shard_indices
    from internvl_analysis.reporting import finalize_results,verify_complete,bundle_results
    path,cfg,rows=fixture_config(tmp_path,'generated');j=Journal(tmp_path/'state',cfg['fingerprint'])
    for rank in range(2):
        ids=shard_indices(3,rank);key=f'batch-{ids[0]:06d}'
        records=[dict(sample_id=rows[i]['sample_id'],generation_status='valid',generated_ids=[7],response='car') for i in ids]
        j.save('generation',key,dict(ids=ids,records=records))
        visual=np.stack([np.full((24,1536),(i+1)/10000,dtype='f4') for i in ids])
        groups=np.tile(np.array([.2,.7,.1],dtype='f4'),(len(ids),24,1))
        j.save('baseline',key,dict(ids=ids,audit=[]),dict(visual=visual,groups=groups,counts=np.ones(len(ids),dtype='i8'),valid=np.ones(len(ids),dtype=bool)))
    result=finalize_results(path)
    np.testing.assert_allclose(np.load(tmp_path/'summary.npz')['visual_mean'],.0002)
    assert result['valid_questions']==3
    archive=bundle_results(path)
    import zipfile
    with zipfile.ZipFile(archive) as z:
        assert 'responses.jsonl' in z.namelist() and 'summary.npz' in z.namelist()
        assert 'reduced.npz' in z.namelist()
        assert not any(n.startswith('state/') or 'projected.npy' in n for n in z.namelist())
    (tmp_path/'summary.json').write_text('{}')
    with pytest.raises(ValueError,match='checksum'):verify_complete(path)
