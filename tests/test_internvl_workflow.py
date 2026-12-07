import ast
import json
from pathlib import Path

import pytest


def test_mode_report_does_not_resolve_artifacts(tmp_path):
    from internvl_benchmark.workflow import resolve_mode
    from internvl_benchmark.store import atomic_json
    assert resolve_mode(tmp_path,'auto')=='measure'
    with pytest.raises(FileNotFoundError):resolve_mode(tmp_path,'report')
    atomic_json(tmp_path/'run.json',{'fingerprint':'f','schema_version':2,'top_k':64,'configs':['base','top_k']})
    assert resolve_mode(tmp_path,'auto')=='resume'
    with pytest.raises(FileExistsError):resolve_mode(tmp_path,'measure')
    atomic_json(tmp_path/'results_manifest.json',{'complete':True,'fingerprint':'f'})
    assert resolve_mode(tmp_path,'auto')=='report'
    assert resolve_mode(tmp_path,'report')=='report'


def test_new_notebook_reproducible_and_offline_report_branch():
    from scripts.build_internvl_notebook import make_notebook
    notebook=make_notebook()
    path=Path(__file__).resolve().parents[1]/'notebooks/kaggle_internvl2_5_2b_timing_benchmark.ipynb'
    assert notebook==json.loads(path.read_text(encoding='utf-8'))
    codes=[''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code']
    assert len(codes)==9
    for code in codes:ast.parse(code)
    assert 'internvl2-5-2b-benchmark' in codes[0]
    assert 'BATCH_SIZE = 16' in codes[1]
    assert "if MODE != 'report':" in codes[2]
    assert 'zip_cache' in codes[4] and 'wait_workers' in codes[6]
    assert not any(c.get('outputs') for c in notebook['cells'])


def test_auto_recognizes_complete_predictions_before_metrics(tmp_path):
    from internvl_benchmark.workflow import resolve_mode
    from internvl_benchmark.store import atomic_json,atomic_jsonl
    from internvl_benchmark.worker import execute_config
    rows=[dict(row_index=i,sample_id=str(i),quota=1) for i in range(2)]
    inputs=tmp_path/'inputs.jsonl';atomic_jsonl(inputs,rows)
    config=dict(output=str(tmp_path),fingerprint='f',count=2,batch_size=16,
                schema_version=2,top_k=64,configs=['base','top_k'],artifacts={'inputs_file':str(inputs)})
    atomic_json(tmp_path/'run.json',config)
    for name in config['configs']:
        for rank in range(2):
            execute_config(config,rank,name,rows,lambda batch:[dict(prediction='',generated_ids=[92542],quota=1) for r in batch],lambda:None)
    assert resolve_mode(tmp_path,'auto')=='report'


def test_report_export_notebook_cells_work_in_fresh_namespace(tmp_path,monkeypatch):
    from scripts.build_internvl_notebook import make_notebook
    import internvl_benchmark.report as reporting
    import sys,types
    displayed=[]
    display_module=types.ModuleType('IPython.display')
    display_module.display=displayed.append
    display_module.FileLink=lambda p:'link:'+p
    monkeypatch.setitem(sys.modules,'IPython.display',display_module)
    monkeypatch.setattr(reporting,'report_run',lambda path:dict(configs={'base':dict(count=3,metrics={})}))
    monkeypatch.setattr(reporting,'zip_results',lambda path:tmp_path/'results.zip')
    codes=[''.join(c['source']) for c in make_notebook()['cells'] if c['cell_type']=='code']
    namespace={'OUTPUT':tmp_path,'RUN_CONFIG':tmp_path/'run.json'}
    exec(codes[7],namespace)
    exec(codes[8],namespace)
    assert displayed[-1]=='link:'+str(tmp_path/'results.zip')


@pytest.mark.parametrize('top_k', [True, 0, 1537, '64'])
def test_invalid_top_k_fails_before_artifact_download(tmp_path, monkeypatch, top_k):
    from internvl_benchmark import workflow
    monkeypatch.setattr(workflow, 'assert_hardware', lambda: pytest.fail('hardware reached'))
    with pytest.raises(ValueError, match='top_k'):
        workflow.prepare_artifacts(tmp_path, top_k=top_k)


def test_mode_rejects_legacy_run_and_changed_top_k(tmp_path):
    from internvl_benchmark.workflow import resolve_mode
    from internvl_benchmark.store import atomic_json
    atomic_json(tmp_path/'run.json', {'fingerprint':'old', 'configs':['base','top32']})
    with pytest.raises(ValueError, match='legacy|schema'):
        resolve_mode(tmp_path)
    atomic_json(tmp_path/'run.json', {'fingerprint':'new','schema_version':2,'top_k':32,'configs':['base','top_k']})
    with pytest.raises(ValueError, match='identity'):
        resolve_mode(tmp_path, top_k=64)
    assert resolve_mode(tmp_path, top_k=32) == 'resume'
