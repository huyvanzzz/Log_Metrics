import numpy as np
import pytest
from smolvlm_combined_topk.config import validate_settings


def test_pending_dynamic_geometry():
    from smolvlm_combined_topk.attention_worker import process_pending
    class Store:
        geometry=(2,384)
        completed=set()
        def write(self,rows,values):self.pending=rows
        def commit(self):self.completed.update(self.pending)
    store=Store()
    process_pending(list(range(65)),store,lambda rows:np.full((len(rows),2,384),.001,np.float32))
    assert store.completed==set(range(65))


def test_mode_checks_settings_before_score(tmp_path,monkeypatch):
    from smolvlm_combined_topk import runtime,store
    output=tmp_path/'run';output.mkdir();(output/'combined_run.json').write_text('{}')
    settings=validate_settings({'top_k':16,'layer_indices':[22]})
    monkeypatch.setattr(store,'read_run',lambda path:{'settings':settings})
    with pytest.raises(ValueError,match='settings'):
        runtime.resolve_run_mode(output,'score',settings=dict(settings,top_k=32))

def test_wait_single_layer_skips_idle_worker(tmp_path,monkeypatch):
    import json
    from smolvlm_combined_topk import runtime
    import smolvlm_topk_benchmark.state as state
    settings=validate_settings({'top_k':16,'layer_indices':[22]})
    root=tmp_path/'output';logs=root/'logs';logs.mkdir(parents=True)
    run={'identity':{'settings':settings,'k':16,'layer_ids':[22]},'count':5,
         'fingerprint':'fixture','operational':{'logs_root':str(logs)}}
    monkeypatch.setattr(state,'read_run',lambda path:run)
    (logs/'benchmark_0.status.json').write_text(json.dumps({'fingerprint':'fixture','status':'complete',
        'stage':'complete','processed':5,'counts':{'layer_22':5}}))
    runtime.wait_workers(root/'benchmark'/'benchmark_run.json',phase='benchmark',poll_seconds=0)
