import json
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from smolvlm_attention.sample_store import (ShardStore, write_run, read_run,
    finalize_export, atomic_json, digest, fingerprint)


def export_fixture(tmp_path):
    from smolvlm_direct_attention_analysis.visualization import CAMERAS, QUERY_POLICY, CHECKPOINT_SHA256
    identity = dict(model='huyvanzzz/smolvlm256M_base',
        revision='f9d4e9a4d704078f9e7f39f061d13602cf251c78',
        checkpoint_sha256=CHECKPOINT_SHA256, camera_order=list(CAMERAS), policy=QUERY_POLICY,
        precision='float32_no_tf32', reduction='mean_heads_only_per_sample_v1')
    rows = [dict(row_index=i, sample_id=f's{i}', eval_id=i, input_ids=[9]*384+[7],
        image_token_id=9, prompt_length=385, query_position=384, query_token_id=7)
        for i in range(3)]
    path = write_run(tmp_path/'source', dict(identity=identity, geometry=[30,384],
        shard_count=1, batch_size=32, camera_order=list(CAMERAS)), rows)
    run = read_run(path)
    values = np.zeros((3,30,384), np.float32)
    values[:,22] = .0001
    values[:,24] = .0002
    values[:,23] = np.arange(1,385,dtype=np.float32)[None,:]*.000001
    values[1,23] *= 2
    store = ShardStore(tmp_path/'source/shards/0', run['fingerprint'], [0,1,2])
    store.write([0,1,2],values); store.commit(batch_size=32)
    return finalize_export(path,progress=False),values


def test_chunked_visualization_has_exact_raw_mean_and_small_archive(tmp_path):
    from smolvlm_direct_attention_analysis.visualization import visualize_export
    source,values=export_fixture(tmp_path)
    original={p.name:digest(p) for p in source.iterdir() if p.is_file()}
    result=visualize_export(source,tmp_path/'analysis',expected_count=3,chunk_size=2)
    expected=values[:,23].mean(axis=0,dtype=np.float64)
    np.testing.assert_array_equal(np.load(result['mean']),expected)
    metadata=json.loads(result['metadata'].read_text())
    assert metadata['count']==3 and metadata['histogram_entries']==384
    assert metadata['score_layer_index']==23 and metadata['score_layer_number']==24
    assert result['archive'].name=='direct_attention_index23.zip'
    assert len(result['figures'])==6 and all(p.stat().st_size for p in result['figures'])
    with zipfile.ZipFile(result['archive']) as z:
        assert 'mean.npy' in z.namelist() and len(z.namelist())==9
        assert not any('attention.npy' in n or 'samples.jsonl' in n for n in z.namelist())
    assert original=={p.name:digest(p) for p in source.iterdir() if p.is_file()}


@pytest.mark.parametrize('field,value', [('axes',['sample','visual_token','layer']),
    ('layer_ids',list(reversed(range(30)))), ('query','generated answer query'),
    ('reduction','mean layers')])
def test_reject_semantic_metadata_changes(tmp_path,field,value):
    from smolvlm_direct_attention_analysis.visualization import visualize_export
    source,_=export_fixture(tmp_path)
    metadata=json.loads((source/'metadata.json').read_text());metadata[field]=value
    atomic_json(source/'metadata.json',metadata)
    manifest=json.loads((source/'manifest.json').read_text())
    manifest['sha256']['metadata.json']=digest(source/'metadata.json')
    atomic_json(source/'manifest.json',manifest)
    with pytest.raises(ValueError):visualize_export(source,tmp_path/'analysis',expected_count=3)


def test_count_and_hash_corruption_rejected(tmp_path):
    from smolvlm_direct_attention_analysis.visualization import visualize_export
    source,_=export_fixture(tmp_path)
    with pytest.raises(ValueError):visualize_export(source,tmp_path/'analysis')
    with (source/'README.md').open('a') as stream:stream.write('changed')
    with pytest.raises(ValueError,match='hash'):visualize_export(source,tmp_path/'analysis',expected_count=3)


def test_import_has_no_torch_or_inference_dependency():
    result=subprocess.run([sys.executable,'-c',
        "import sys; import smolvlm_direct_attention_analysis.visualization; "
        "assert 'torch' not in sys.modules; assert 'smolvlm_inference.model' not in sys.modules"],
        capture_output=True,text=True)
    assert result.returncode==0,result.stderr


@pytest.mark.parametrize('key,value', [('model','huyvanzzz/256M_reverse'),
    ('revision','wrong'),('policy','answer_query'),('precision','float16'),
    ('checkpoint_sha256',''),('reduction','mean_layers')])
def test_pinned_identity_rejection(tmp_path,key,value):
    from smolvlm_direct_attention_analysis.visualization import visualize_export
    source,_=export_fixture(tmp_path)
    metadata=json.loads((source/'metadata.json').read_text())
    metadata['identity'][key]=value
    metadata['fingerprint']=fingerprint(metadata['identity'])
    atomic_json(source/'metadata.json',metadata)
    manifest=json.loads((source/'manifest.json').read_text())
    manifest['fingerprint']=metadata['fingerprint']
    manifest['sha256']['metadata.json']=digest(source/'metadata.json')
    atomic_json(source/'manifest.json',manifest)
    with pytest.raises(ValueError):visualize_export(source,tmp_path/'analysis',expected_count=3)


def test_output_reuse_requires_same_source_and_rejects_orphans(tmp_path,monkeypatch):
    from smolvlm_direct_attention_analysis import visualization as viz
    source,_=export_fixture(tmp_path)
    # Fast artifact fixture isolates the guard from rendering costs.
    monkeypatch.setattr(viz,'_figures',lambda mean,output,layer_index=23: [])
    output=tmp_path/'analysis'
    first=viz.visualize_export(source,output,expected_count=3)
    viz.visualize_export(source,output,expected_count=3)
    metadata=json.loads(first['metadata'].read_text())
    metadata['source_manifest_sha256']='b'*64
    atomic_json(first['metadata'],metadata)
    before={p.name:p.read_bytes() for p in output.iterdir()}
    with pytest.raises(ValueError,match='different|incompatible'):
        viz.visualize_export(source,output,expected_count=3)
    assert before=={p.name:p.read_bytes() for p in output.iterdir()}
    orphan=tmp_path/'orphan';orphan.mkdir();(orphan/'mean.npy').write_bytes(b'old')
    with pytest.raises(ValueError,match='Orphan|orphan'):
        viz.visualize_export(source,orphan,expected_count=3)
    assert (orphan/'mean.npy').read_bytes()==b'old'
    harmless=tmp_path/'harmless';harmless.mkdir();(harmless/'note.log').write_text('keep')
    viz.visualize_export(source,harmless,expected_count=3)
    assert (harmless/'note.log').read_text()=='keep'
    with pytest.raises(ValueError,match='layer_index'):
        viz.visualize_export(source,tmp_path/'bad_layer',expected_count=3,layer_index=30)
    with pytest.raises(ValueError,match='incompatible'):
        viz.visualize_export(source,output,expected_count=3,layer_index=17)
