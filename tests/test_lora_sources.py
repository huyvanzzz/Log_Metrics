import json
import pytest
from internvl_lora.sources import frame_catalog

def test_catalog_all_splits_dense_and_disjoint(tmp_path):
    files={}
    for split in ('train','val','test'):
        p=tmp_path/(split+'.jsonl'); p.write_text(json.dumps({'camera_paths':{c:f'{split}/{c}.jpg' for c in ('Front','Front-Left','Front-Right','Back','Back-Left','Back-Right')}})+'\n'); files[split]=str(p)
    c=frame_catalog(files,verify=False)
    assert c['split_counts']==dict(train=1,val=1,test=1)
    assert list(c['index'].values())==[0,1,2]
    files['test']=files['train']
    with pytest.raises(ValueError,match='overlap'): frame_catalog(files,verify=False)

def test_image_mapping_exact_metadata_missing_only(tmp_path,monkeypatch):
    import sys,types,hashlib
    from internvl_lora.cache_worker import resolve_images
    from internvl_lora.sources import IMAGE_REVISION
    names=[f'samples/camera{i}/same.jpg' for i in range(6)]
    content=b'jpeg fixture';blob=hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
    metas=[types.SimpleNamespace(rfilename=n,size=len(content),lfs=None,blob_id=blob) for n in names]
    hub=types.ModuleType('huggingface_hub');hub.HfApi=lambda:types.SimpleNamespace(repo_info=lambda *a,**k:types.SimpleNamespace(sha=IMAGE_REVISION,siblings=metas))
    calls=[]
    def download(repo,name,**kwargs):
        calls.append(name);p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(content);return str(p)
    hub.hf_hub_download=download
    utils=types.ModuleType('huggingface_hub.utils');utils.disable_progress_bars=lambda:None
    monkeypatch.setitem(sys.modules,'huggingface_hub',hub);monkeypatch.setitem(sys.modules,'huggingface_hub.utils',utils)
    existing=tmp_path/names[0];existing.parent.mkdir(parents=True);existing.write_bytes(content)
    frames=[[f'data/{n}' for n in names]]
    mapping=resolve_images(frames,'',tmp_path)
    assert len(mapping)==6 and len(calls)==5
    calls.clear();resolve_images(frames,'',tmp_path);assert not calls
    with pytest.raises(ValueError,match='mapping'):resolve_images([['wrong/same.jpg']*6],'',tmp_path)

def test_catalog_rejects_duplicate_prepared_ids_and_modified_eval_id(tmp_path):
    files={}
    cameras=('Front','Front-Left','Front-Right','Back','Back-Left','Back-Right')
    for split in ('train','val','test'):
        row=dict(sample_id=split+'-0',eval_id=0,split=split,camera_paths={c:f'{split}/{c}.jpg' for c in cameras})
        p=tmp_path/(split+'.jsonl');p.write_text(json.dumps(row)+'\n');files[split]=str(p)
    p=tmp_path/'train.jsonl';original=p.read_text();p.write_text(original+original)
    with pytest.raises(ValueError,match='sample|ID'):frame_catalog(files,verify=False)
    row=json.loads(original);row['eval_id']=7;p.write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError,match='eval_id'):frame_catalog(files,verify=False)
