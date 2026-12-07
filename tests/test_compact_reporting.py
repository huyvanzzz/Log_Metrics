import json
from pathlib import Path
import zipfile
import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg",force=True)
from internvl_benchmark.store import atomic_json,atomic_jsonl,read_json
from internvl_compact_checks import reporting


def fixture_records(tmp_path,monkeypatch,tasks):
    run=dict(tasks=list(tasks),top_k=64,batch_size=8,identities=dict(generation='g',shared='s',causal='c'),work_ids=['a','b'])
    rows=[dict(sample_id=s,eval_id=i,camera_paths={'Front':'frame.jpg'},localization_targets={'with_coordinates':[{}]} if i==0 else {}) for i,s in enumerate(('a','b'))]
    atomic_jsonl(tmp_path/'inputs.jsonl',rows)
    atomic_json(tmp_path/'run.json',run)
    monkeypatch.setattr(reporting,'_context',lambda path:(tmp_path,run))
    records={}
    for sid in ('a','b'):
        records[sid,'generation']=(dict(record=dict(sample_id=sid,generated_ids=[7],generation_status='valid')),dict())
        records[sid,'baseline']=({},dict(score=np.array(-1.),valid=np.array(True),count=np.array(1)))
        for ranking in ('sum24','16','17'):
            records[sid,'ranking_'+ranking]=({},dict(map=np.ones(1536,dtype='f4')/1536,valid=np.array(True)))
            for strategy in ('top','bottom'):
                for action in ('remove','keep'):
                    key=f'{strategy}_{ranking}_{action}';records[sid,'condition_'+key]=(dict(selected_indices=list(range(64))),dict(score=np.array(-2.),drop=np.array(.6),valid=np.array(True)))
        for repeat in range(3):
            for action in ('remove','keep'):
                records[sid,f'condition_random_{repeat}_{action}']=(dict(selected_indices=list(range(64))),dict(score=np.array(-2.),drop=np.array(.3+repeat*.1),valid=np.array(True)))
    monkeypatch.setattr(reporting,'_load',lambda root,config,sid,stage:records[sid,stage])
    return run,records


def test_causal_finalize_random_mean_receipts_and_portable_zip(tmp_path,monkeypatch):
    run,records=fixture_records(tmp_path,monkeypatch,['causal_sum24'])
    summary=reporting.finalize_task(tmp_path,'causal_sum24')
    assert summary['questions']==2 and summary['top_k']==64
    rows=[json.loads(line) for line in (tmp_path/'results/causal_sum24/scores.jsonl').read_text().splitlines()]
    assert rows[0]['random']['comp']==pytest.approx(.4)
    assert len(rows[0]['conditions'])==10 and rows[0]['content_count']==1
    reporting.verify_task(tmp_path,run,'causal_sum24')
    (tmp_path/'private_model.bin').write_bytes(b'private')
    archive=reporting.bundle_results(tmp_path)
    with zipfile.ZipFile(archive) as z:
        assert all(i.compress_type==zipfile.ZIP_STORED for i in z.infolist())
        assert 'private_model.bin' not in z.namelist()
        assert 'results/causal_sum24/rankings.npz' in z.namelist()
    (tmp_path/'results/causal_sum24/scores.jsonl').write_text('corrupt')
    with pytest.raises(ValueError,match='checksum'):reporting.bundle_results(tmp_path)


def test_incomplete_task_prevents_complete_zip(tmp_path,monkeypatch):
    fixture_records(tmp_path,monkeypatch,['causal_16','causal_17'])
    reporting.finalize_task(tmp_path,'causal_16')
    with pytest.raises(FileNotFoundError):reporting.bundle_results(tmp_path)


def test_localization_singleton_zero_map_remains_denominator(tmp_path,monkeypatch):
    run,records=fixture_records(tmp_path,monkeypatch,['localization_16'])
    target=dict(camera='Front',bbox=[0,0,100,100],image_size=[100,100],reference_span=dict(text='car'),object_tag='car')
    decision=dict(target=target,object_tag='car',status='eligible',reason='literal',matched_span=dict(text='car'),token_indices=[0])
    records['a','phrase_16']=(dict(localization=[dict(partition='with_coordinates',decisions=[decision],map_indices=[0])]),dict(maps=np.zeros((1,1536),dtype='f4')))
    summary=reporting.finalize_task(tmp_path,'localization_16')
    info=summary['with_coordinates'];assert info['eligible_targets']==1 and info['groups'][0]['accuracy']==1
    assert info['groups'][0]['layers']==[16,16]
    audit=json.loads((tmp_path/'results/localization_16/audit.jsonl').read_text())
    assert audit['targets'][0]['group_results'][0]['zero_map']
    assert summary['without_coordinates']['groups'][0]['accuracy'] is None


def test_causal_plot_limits_retain_negative_outliers_and_common_axes(tmp_path):
    from internvl_compact_checks.plotting import causal_limits,plot_causal
    groups={'causal_sum24':[dict(strategy='top',comp=-8.,sgap=4.)],'causal_16':[dict(strategy='random',comp=1.,sgap=-2.)]}
    x,y=causal_limits(groups);assert x[0]<-8 and y[0]<-2 and y[1]>4
    files=plot_causal(groups,tmp_path,top_k=64,dpi=20)
    assert len(files)==6 and all(p.is_file() for p in files)

def test_localization_eligibility_must_match_between_layers(tmp_path,monkeypatch):
    run,records=fixture_records(tmp_path,monkeypatch,['localization_16','localization_17'])
    target=dict(camera='Front',bbox=[0,0,100,100],image_size=[100,100],reference_span=dict(text='car'),object_tag='car')
    decision=dict(target=target,object_tag='car',status='eligible',reason='literal',matched_span=dict(text='car'),token_indices=[0])
    records['a','phrase_16']=(dict(localization=[dict(partition='with_coordinates',decisions=[decision],map_indices=[0])]),dict(maps=np.ones((1,1536),dtype='f4')))
    missing=dict(decision,status='missing_phrase')
    records['a','phrase_17']=(dict(localization=[dict(partition='with_coordinates',decisions=[missing],map_indices=[])]),dict(maps=np.zeros((0,1536),dtype='f4')))
    reporting.finalize_task(tmp_path,'localization_16')
    with pytest.raises(ValueError,match='eligibility differs'):reporting.finalize_task(tmp_path,'localization_17')
    assert not (tmp_path/'results/localization_17/complete.json').exists()

def test_report_subset_archives_only_requested_results(tmp_path,monkeypatch):
    run,records=fixture_records(tmp_path,monkeypatch,['causal_16','causal_17'])
    reporting.finalize_task(tmp_path,'causal_16')
    atomic_json(tmp_path/'requested.json',dict(mode='report',tasks=['causal_16']))
    reporting.plot_results(tmp_path,dpi=20)
    archive=reporting.bundle_results(tmp_path)
    with zipfile.ZipFile(archive) as z:
        assert 'run.json' in z.namelist() and 'requested.json' in z.namelist()
        assert not any('causal_17' in name for name in z.namelist())
        assert json.loads(z.read('results_manifest.json'))['tasks']==['causal_16']
    with pytest.raises(ValueError,match='not requested'):reporting.finalize_task(tmp_path,'causal_17')


def test_montage_labels_actual_singleton_layer(tmp_path,monkeypatch):
    from PIL import Image
    from internvl_compact_checks import plotting
    image=tmp_path/'frame.png';Image.new('RGB',(32,32)).save(image)
    example=dict(target=dict(camera='Front',image_size=[32,32],bbox=[0,0,32,32]),group_map=np.ones(1536,dtype='f4'),
        group_result=dict(peak_camera='Front',peak_index=0,correct=True),matched_span=dict(text='car'),camera_paths={'Front':'frame.png'})
    labels=[]
    def capture(fig,*args):
        labels.extend(ax.get_title() for ax in fig.axes);labels.append(fig._suptitle.get_text())
        plotting.plt.close(fig)
        return []
    monkeypatch.setattr(plotting,'_export',capture)
    plotting.plot_montage([example],{'frame.png':image},tmp_path,partition='with_coordinates',layer=16,dpi=20)
    assert any('Layer index 16' in label for label in labels)
    assert not any('Sum layers' in label for label in labels)
