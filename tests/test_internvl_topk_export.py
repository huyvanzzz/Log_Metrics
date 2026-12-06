import copy
from pathlib import Path
import numpy as np
import pytest
from internvl_benchmark.store import atomic_json,atomic_jsonl,digest,identity


def export_fixture(root,count=3):
    from internvl_analysis.config import POLICY
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    rows=[dict(row_index=i,eval_id=i,sample_id=str(i)) for i in range(count)]
    from internvl_analysis.checkpoint import MODEL_ID,REVISION
    measurement=dict(policy=dict(POLICY,kind='prompt'),mapping=identity(rows),model=dict(base={'model_id':MODEL_ID,'revision':REVISION},adapter={'repo':'r','revision':'a'*40,'hashes':{'adapter_config.json':'x','adapter_model.safetensors':'y'}},merge='fp32-cpu-to-fp16-v1',merge_code={'old':'hash'}),merged_files={'model.safetensors':'abc'})
    np.save(root/'attention.npy',np.zeros((count,24,1536),dtype='f4'))
    atomic_jsonl(root/'samples.jsonl',rows)
    atomic_json(root/'metadata.json',dict(measurement=measurement,layer_ids=list(range(24))))
    (root/'README.md').write_text('fixture')
    names=('attention.npy','samples.jsonl','metadata.json','README.md')
    atomic_json(root/'manifest.json',dict(complete=True,fingerprint=identity(measurement),shape=[count,24,1536],files={n:digest(root/n) for n in names}))
    return measurement,rows


def test_old_export_no_producer_execution_check_and_artifact_bytes(tmp_path):
    from internvl_topk_benchmark.data import open_export,artifact_matches
    measurement,rows=export_fixture(tmp_path)
    reader=open_export(tmp_path,expected_count=3)
    assert reader.samples==rows
    artifact=dict(identity=copy.deepcopy(measurement['model']),files=measurement['merged_files'])
    artifact['identity']['merge_code']={'new':'controller'}
    assert artifact_matches(artifact,measurement) is artifact
    artifact['files']={'model.safetensors':'wrong'}
    with pytest.raises(ValueError,match='bytes'):artifact_matches(artifact,measurement)


@pytest.mark.parametrize('mutation',['missing_manifest_file','wrong_kind','negative','nonfinite','over_one','mapping','axis'])
def test_export_rejects_invalid_payload_and_policy(tmp_path,mutation):
    from internvl_topk_benchmark.data import open_export
    from internvl_benchmark.store import read_json
    export_fixture(tmp_path)
    manifest=read_json(tmp_path/'manifest.json');meta=read_json(tmp_path/'metadata.json')
    if mutation=='missing_manifest_file':del manifest['files']['samples.jsonl']
    elif mutation=='wrong_kind':meta['measurement']['policy']['kind']='generated'
    elif mutation=='mapping':meta['measurement']['mapping']='wrong'
    elif mutation=='axis':meta['layer_ids']=list(reversed(meta['layer_ids']))
    else:
        a=np.load(tmp_path/'attention.npy',mmap_mode='r+');a[0,0,0]={'negative':-1,'nonfinite':float('nan'),'over_one':2}[mutation];a.flush();del a
    atomic_json(tmp_path/'metadata.json',meta)
    for name in manifest['files']:manifest['files'][name]=digest(tmp_path/name)
    manifest['fingerprint']=identity(meta['measurement']);atomic_json(tmp_path/'manifest.json',manifest)
    with pytest.raises(ValueError):open_export(tmp_path,expected_count=3)


def test_selection_checksum_axis_and_mapping(tmp_path):
    from internvl_topk_benchmark.data import open_export,save_selection,read_selection,align_rows
    export_fixture(tmp_path/'export');reader=open_export(tmp_path/'export',expected_count=3)
    save_selection(tmp_path/'run',reader,21,64)
    folder=tmp_path/'run/configs/layer_21_top_0064'
    assert read_selection(folder,3,64).tolist()==[list(range(64))]*3
    assert save_selection(tmp_path/'run',reader,21,64)['shape']==[3,64]
    with pytest.raises(ValueError):align_rows(reader.samples,list(reversed(reader.samples)))
    (folder/'selection.npy').write_bytes(b'bad')
    with pytest.raises(ValueError,match='checksum'):read_selection(folder,3,64)
