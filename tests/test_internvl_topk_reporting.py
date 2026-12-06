import shutil
import zipfile
import numpy as np
import pytest
from internvl_benchmark.store import read_json


def test_fixture_end_to_end_resume_metrics_zip_and_portable_report(tmp_path):
    from internvl_topk_benchmark.state import initialize
    from internvl_topk_benchmark.data import save_selection
    from internvl_topk_benchmark.worker import execute_config
    from internvl_topk_benchmark.reporting import score_results,bundle_results
    from internvl_benchmark.store import atomic_json
    root=tmp_path/'source'
    rows=[dict(sample_id=str(i),eval_id=i,feature_index=i,question='q',answer='a') for i in range(3)]
    run=initialize(root,dict(count=3,k=2,batch_size=2),rows,[1,4],'measure')
    atomic_json(root/'requested.json',dict(layers=[1,4]))
    reader=type('Export',(),dict(samples=rows,metadata={'layer_ids':[1,4]},manifest={'fingerprint':'x','files':{'attention.npy':'y'}},array=np.zeros((3,2,1536),dtype='f4')))()
    calls=[]
    def generate(model,tok,batch,features):
        return [dict(prediction='a',generated_ids=[7],generated_length=1,stop_reason='eos') for r in batch]
    for layer in (1,4):
        save_selection(root,reader,layer,2)
        execute_config(root,run,layer,rows,None,None,[np.zeros((6,256,2048),dtype='f2')]*3,'attempt',generate_fn=generate)
    def scorer(rows,expected_count):
        calls.append(expected_count)
        return dict(metrics={'BLEU-1':1.,'BLEU-2':1.,'BLEU-3':1.,'BLEU-4':1.,'METEOR':1.,'ROUGE-L':1.,'CIDEr':1.},diagnostics={})
    result=score_results(root/'run.json',scorer=scorer)
    assert len(result['results'])==2 and calls==[3,3]
    archive=bundle_results(root/'run.json')
    with zipfile.ZipFile(archive) as z:
        assert not any(n.endswith('attention.npy') or 'batches' in n or n.endswith('projected.npy') for n in z.namelist())
        assert all(i.compress_type==zipfile.ZIP_STORED for i in z.infolist())
        z.extractall(tmp_path/'moved')
    shutil.rmtree(root)
    from internvl_topk_benchmark.runtime import resolve_mode
    assert resolve_mode(tmp_path/'moved','report',[],2,2)=='report'
    score_results(tmp_path/'moved/run.json',scorer=scorer)
    assert calls==[3,3]  # scoring already committed, no external inputs needed


def test_report_checks_complete_predictions_before_metrics(tmp_path):
    from internvl_topk_benchmark.runtime import resolve_mode
    from internvl_topk_benchmark.state import initialize
    initialize(tmp_path,dict(k=2,batch_size=1),[dict(sample_id='a',eval_id=0)],[3],'measure')
    with pytest.raises(ValueError,match='completed'):resolve_mode(tmp_path,'report',[3],2,1)
