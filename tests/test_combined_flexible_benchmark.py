"""Flexible combined benchmark artifacts retain layer order and one explicit budget."""
import json
from types import SimpleNamespace
import numpy as np
import pytest


def fixture(tmp_path, monkeypatch, k=16):
    from smolvlm_combined_topk.config import validate_settings
    from smolvlm_combined_topk import store
    from smolvlm_combined_topk.benchmark import prepare_benchmark
    from smolvlm_topk_benchmark.state import read_run, save_batch
    settings=validate_settings(dict(top_k=k,layer_indices=[9,11,22]))
    rows=[dict(row_index=0,sample_id='sample',eval_id=0,question='Question?',answer='Answer',
        input_ids=[9]*384+[7],image_positions=list(range(384)),image_token_id=9,
        prompt_length=385,query_position=384,query_token_id=7)]
    export=tmp_path/'export';export.mkdir();(export/'manifest.json').write_text('{}')
    scores=np.ones((1,3,384),dtype=np.float32)
    monkeypatch.setattr(store,'open_attention',lambda *args:SimpleNamespace(
        samples=rows,attention=scores,metadata=dict(layer_ids=[9,11,22],fingerprint='measurement')))
    compact=tmp_path/'compact.json';compact.write_text(json.dumps(dict(source_identity='source',counts={'test':1},
        geometry={},max_length=8192,pad_token_id=0,splits={})))
    run=dict(settings=settings,output_root=str(tmp_path),fingerprint='measurement',
        identity=dict(checkpoint_sha256='checkpoint',projected_fingerprint='projected'),
        store=str(compact),projected_receipt='receipt',artifacts={'model':{'checkpoint':'checkpoint'}})
    path=prepare_benchmark(run,export); saved=read_run(path)
    record=dict(sample_id='sample',eval_id=0,reference='Answer',raw_prediction='Answer',prediction='Answer',
        generated_ids=[1],generated_token_count=1,stop_reason='eos')
    for layer in settings['layer_indices']:save_batch(saved,f'layer_{layer:02d}',0,[record])
    return path,export,settings


@pytest.mark.parametrize('k',[1,16,32,384])
def test_dynamic_selection_shape_and_ties(tmp_path,monkeypatch,k):
    from smolvlm_topk_benchmark.state import read_run,load_selection
    path,_,settings=fixture(tmp_path,monkeypatch,k)
    run=read_run(path)
    assert run['identity']['settings']==settings
    for layer in [9,11,22]:
        indices,positions=load_selection(run,f'layer_{layer:02d}')[:2]
        assert indices.tolist()==[list(range(k))]
        assert positions.tolist()==[list(range(k))]


def test_dynamic_score_archive_and_requested_identity(tmp_path,monkeypatch):
    import zipfile
    from smolvlm_combined_topk.benchmark import score_results,bundle_results
    from smolvlm_topk_benchmark.scoring import METRICS
    from smolvlm_attention.sample_store import atomic_json
    path,export,settings=fixture(tmp_path,monkeypatch)
    identity=dict(pycocoevalcap_version='1.2',java_version='test',meteor_jar_sha256='jar',
        scorer_sources={'x':{'sha256':'x'}},tokenization='direct',meteor_sanitization='minimal')
    def scorer(output,**kwargs):
        result=(dict(scoring_identity=identity,metrics={metric:.5 for metric in METRICS},
            diagnostics={'empty_prediction_count':0}) if kwargs else identity)
        atomic_json(output,result);return result
    with pytest.raises(ValueError,match='settings differ'):
        score_results(path,settings=dict(top_k=32,layer_indices=[9,11,22]),scorer_command=scorer)
    summary=score_results(path,settings=settings,scorer_command=scorer)
    assert not summary['baseline_available']
    assert [item['layer'] for item in summary['results']]==[9,11,22]
    assert all(item['k']==16 for item in summary['results'])
    archive=bundle_results(path,export,settings=settings)
    assert archive.name=='combined_attention_top16_results.zip'
    with zipfile.ZipFile(archive) as zipped:
        assert 'Top-16' in zipped.read('README.md').decode()
        assert len([name for name in zipped.namelist() if name.endswith('/predictions.jsonl')])==3
