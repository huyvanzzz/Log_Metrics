import ast
import base64
import hashlib
import json
from pathlib import Path
import zlib
import numpy as np
import pytest
from internvl_benchmark.store import atomic_json,digest,identity
from internvl_router.data import save_dataset
from rd_router.data import Inputs

HERE=Path(__file__).resolve().parents[1]


def test_checked_prepared_data_ids_split_and_shape(tmp_path):
    rng=np.random.default_rng(1)
    a=dict(q_offsets=np.arange(7)*2,q_tokens=np.tile([0,1],6),frame_row=np.repeat(np.arange(3),2),
           split=np.repeat(np.arange(3),2),delta=rng.uniform(0,.1,(6,7)),prompt_length=np.arange(6)+1630)
    save_dataset(tmp_path,a,rng.normal(size=(2,2048)),[1,2],dict(cells=16,max_question=119))
    visual=rng.normal(size=(3,6,16,2048)).astype('float16')
    np.save(tmp_path/'pooled.npy',visual)
    layout=dict(pool=4,frame_keys=['f0','f1','f2'],source_index=[0,1,2],source_fingerprint='synthetic')
    atomic_json(tmp_path/'pooled.json',dict(identity=layout,complete=True,
        frame_sha256=[hashlib.sha256(v.tobytes()).hexdigest() for v in visual]))
    ids=[f'smoke-{i}' for i in range(6)]
    receipt=dict(ids=ids,ids_sha=identity(ids),dataset_sha=digest(tmp_path/'dataset.npz'))
    atomic_json(tmp_path/'qa_ids.json',receipt)
    data=Inputs(tmp_path,production=False)
    assert [len(x) for x in data.rows]==[2,2,2]
    assert data.batch([0,4])[0].shape==(2,6,16,2048)
    with pytest.raises(ValueError):Inputs(tmp_path) # synthetic split must not enter core runs
    receipt['ids'][0]='tampered'
    atomic_json(tmp_path/'qa_ids.json',receipt)
    with pytest.raises(ValueError):Inputs(tmp_path,production=False)


def test_notebook_is_compilable_and_embedded_sources_match():
    path=HERE/'kaggle_continuous_rd_e1_e7.ipynb'
    if not path.exists():
        pytest.skip('Notebook built after source tests')
    nb=json.loads(path.read_text(encoding='utf8'))
    setup=''.join(nb['cells'][1]['source'])
    tree=ast.parse(setup)
    encoded=next(node.value.args[0].args[0].value for node in tree.body if isinstance(node,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='payload' for t in node.targets))
    files=json.loads(zlib.decompress(base64.b64decode(encoded)))
    for name,code in files.items():
        if name.endswith('.py'):compile(code,name,'exec')
    for p in (HERE/'rd_router').glob('*.py'):
        assert files['rd_router/'+p.name]==p.read_text(encoding='utf8')
    for cell in nb['cells']:
        if cell['cell_type']=='code':compile(''.join(cell['source']),cell['id'],'exec')
    for name in ('rd_router/training.py','drivevqa_eval/data/test_key.jsonl','internvl_router_crb/reference.py'):
        assert name in files
    manifest=json.loads(files['drivevqa_eval/data/manifest.json'])
    assert hashlib.sha256(files['drivevqa_eval/data/test_key.jsonl'].encode()).hexdigest()==manifest['test_key_sha256']


def test_two_worker_scheduler_cli_smoke_and_failure(tmp_path):
    from rd_router.scheduler import run_jobs
    run_jobs([['--help'],['--help']],HERE,tmp_path/'ok',gpu_count=2)
    assert len(list((tmp_path/'ok').glob('*.log')))==2
    with pytest.raises(RuntimeError,match='worker failed'):
        run_jobs([['bad-command']],HERE,tmp_path/'failed',gpu_count=1)
