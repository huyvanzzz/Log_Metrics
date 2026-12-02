import numpy as np
import pytest

from internvl_analysis.localization import (match_targets, evaluate_targets,
    aggregate_localization, bbox_contains_grid_center, LAYER_GROUPS, select_examples)


def target(phrase='Red car', camera='Front'):
    return dict(object_tag='car', camera=camera, image_size=[1600, 900],
                bbox=[0, 0, 100, 56.25], reference_span={'text': phrase})


class Tokenizer:
    all_special_ids = [0]
    def decode(self, ids, **kwargs):
        return ''.join({0:'', 1:'Red', 2:' car', 3:' red', 4:' car', 5:' '}[i] for i in ids)


def test_literal_original_ids_specials_and_overlap():
    decisions = match_targets(Tokenizer(), [0, 1, 0, 2], [target(), target('red car')])
    assert decisions[0]['token_indices'] == [1, 3]
    assert decisions[1]['status'] == 'missing_phrase'
    assert match_targets(Tokenizer(), [1,2,5,1,2], [target()])[0]['status'] == 'repeated_phrase'
    assert all(d['status']=='ambiguous_binding' for d in match_targets(Tokenizer(),[1,2],[target(),target('car')]))


def test_global_peak_inclusive_boundary_zeros_and_denominator():
    decisions=match_targets(Tokenizer(),[1,2],[target()])
    maps=np.zeros((1,6,1536)); maps[0,1,256]=1
    result=evaluate_targets(decisions,maps)
    groups=result[0]['group_results']
    assert groups[0]['correct'] and groups[0]['zero_map']
    assert groups[0]['tied_peak_count']==1536
    assert not groups[1]['correct'] and groups[1]['peak_camera']=='Front-Left'
    assert groups[0]['peak_center']==[50.,28.125]
    summary=aggregate_localization([dict(sample_id='a',partition='with_coordinates',targets=result)])
    assert summary['with_coordinates']['coverage']==1
    assert [g['total'] for g in summary['with_coordinates']['groups']]==[1]*6
    assert summary['without_coordinates']['coverage'] is None
    assert LAYER_GROUPS==((0,3),(4,7),(8,11),(12,15),(16,19),(20,23))
    assert bbox_contains_grid_center(target())
    with pytest.raises(ValueError): evaluate_targets(decisions,np.full((1,6,1536),-1.))


def test_examples_best_group_and_hit_miss():
    records=[]
    for i in range(4):
        maps=np.zeros((1,6,1536)); maps[:,:,0 if i%2 else 256]=1
        records.append(dict(sample_id=str(i),partition='with_coordinates',targets=evaluate_targets(match_targets(Tokenizer(),[1,2],[target()]),maps),camera_paths={}))
    examples=select_examples(records,aggregate_localization(records))
    selected=examples['with_coordinates']
    assert len(selected)==3 and {e['group_result']['correct'] for e in selected}=={True,False}
    assert all(e['group_result']['layer_start']==0 for e in selected)


@pytest.mark.parametrize('http_status',[None,429])
def test_only_montage_images_download_and_valid_local_reused(tmp_path, monkeypatch,http_status):
    import sys, types, hashlib
    from internvl_analysis.localization import resolve_montage_images
    content=b'image'; sha=hashlib.sha256(content).hexdigest(); calls=[]
    names=['samples/front/a.jpg','samples/back/b.jpg']
    hub=types.ModuleType('huggingface_hub')
    meta=[types.SimpleNamespace(rfilename=n,size=len(content),lfs={'sha256':sha},blob_id=None) for n in names]
    hub.HfApi=lambda:types.SimpleNamespace(repo_info=lambda *a,**k:types.SimpleNamespace(sha='pinned',siblings=meta))
    hub.hf_hub_url=lambda repo,name,**kwargs:name
    utils=types.ModuleType('huggingface_hub.utils');utils.build_hf_headers=lambda:{}
    monkeypatch.setitem(sys.modules,'huggingface_hub',hub)
    monkeypatch.setitem(sys.modules,'huggingface_hub.utils',utils)
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def raise_for_status(self):pass
        def iter_content(self,chunk_size):yield content
    class Session:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def mount(self,*args):pass
        def get(self,url,**kwargs):calls.append(url);return Response()
    import requests
    monkeypatch.setattr(requests,'Session',Session)
    example=dict(camera_paths={'Front':'data/nuscenes/'+names[0],'Back':'data/nuscenes/'+names[1]},target={'camera':'Front'},group_result={'peak_camera':'Back'})
    result=resolve_montage_images([example],tmp_path,revision='pinned')
    assert len(result)==2 and calls==names
    calls.clear();resolve_montage_images([example],tmp_path,revision='pinned');assert not calls
    (tmp_path/names[0]).unlink()
    def fail(self,url,**k):
        calls.append(url)
        exc=ConnectionError('offline')
        if http_status:
            exc.response=types.SimpleNamespace(status_code=http_status,headers={'Retry-After':'120'})
        raise exc
    monkeypatch.setattr(Session,'get',fail)
    with pytest.raises(RuntimeError,match='a.jpg') as caught:resolve_montage_images([example],tmp_path,revision='pinned')
    if http_status:assert '429' in str(caught.value) and '120' in str(caught.value)
    assert calls==[names[0]]
