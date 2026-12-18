"""CPU tests with the same pinned InternVL modules as the generated notebooks."""
import json
from pathlib import Path
import numpy as np
import pytest
torch = pytest.importorskip('torch')
pytest.importorskip('internvl_router_reg')
from internvl_router.data import save_dataset
from internvl_router_reg.policy import router_flops
from internvl_router_reg.model import CurveRouter
from internvl_benchmark.store import atomic_json
from . import VARIANTS
from .features import statistics, fit_scaler
from .model import Ablation
from .metrics import router_cost
from .reference import SPLIT
from .training import fit, load_best, Inputs
from .report import plot


def test_features():
    x = np.ones((3,1536))
    x[1] = 0
    x[1,300] = 1
    x[2] = np.arange(1536)
    y = statistics(x)
    assert y.shape == (3,29)
    np.testing.assert_allclose(y[0,:3], [1,0,1/1536], atol=1e-7)
    np.testing.assert_allclose(y[1,:3], [0,1535/1536,1], atol=1e-7)
    np.testing.assert_allclose(y[1,3:10], 1)
    np.testing.assert_allclose(y[0,10:17], 0)
    np.testing.assert_allclose(y[1,17:23], [0,1,0,0,0,0])
    np.testing.assert_allclose(y[1,23:],0)
    np.testing.assert_allclose(y[2,10:17],1/x[2].sum())
    np.testing.assert_allclose(statistics(x*3), y)
    m,s = fit_scaler(y, np.array([0,1,2]))
    np.testing.assert_array_equal(m,y[0])
    np.testing.assert_array_equal(s,1)
    np.testing.assert_array_equal(np.bincount(SPLIT),[27313,3412,3413])
    np.testing.assert_array_equal(router_cost('E0.2',np.array([8,32])),router_flops(np.array([8,32]),cells=64))
    with pytest.raises(ValueError):
        statistics(np.zeros((1,1536)))


def test_five(tmp_path):
    torch.set_num_threads(3)
    rng = np.random.default_rng(42)
    n = 36
    a = dict(stats=rng.normal(size=(n,29)).astype('float32'), frame_row=np.arange(n)%2,
             q_offsets=np.arange(n+1)*3, q_tokens=np.arange(n*3)%5, split=np.arange(n)%3,
             prompt_length=np.full(n,1650), delta=rng.random((n,7))*.1)
    np.save(tmp_path/'pooled.npy', rng.normal(size=(2,6,64,2048)).astype('float16'))
    atomic_json(tmp_path/'version.json',dict(test=True))
    atomic_json(tmp_path/'scaler.json',dict(test=True))
    save_dataset(tmp_path,a,rng.normal(size=(5,2048)),np.arange(5),dict(cells=64))
    for name in VARIANTS:
        batch = Inputs(tmp_path,name,'cpu').batch(np.arange(3))
        model = Ablation(name,119)
        result = model(*batch)
        assert result.shape == (3,7)
        result.sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        if name == 'E0.2':
            base = CurveRouter(cells=64,max_question=119)
            base.load_state_dict(model.encoder.state_dict())
            torch.testing.assert_close(model.eval()(*batch),base.eval()(batch[0][0],*batch[1:]))
        fit(tmp_path,tmp_path,name,'cpu')
        pred = load_best(tmp_path,name,'cpu')(*batch)
        assert torch.isfinite(pred).all()
        report = json.loads((tmp_path/name/'offline.json').read_text())
        assert len(report['history']) == 10 and len(report['test']['sweep']) == 40
    assert len(plot(tmp_path,VARIANTS)) == 10
    assert (tmp_path/'pareto.png').stat().st_size > 1024


def test_batch_journal(tmp_path):
    from types import SimpleNamespace
    from internvl_benchmark.store import atomic_jsonl
    from internvl_router.selection import build_selection
    from internvl_router.bench_worker import configuration_plan
    from internvl_router.benchmark import execute_benchmark
    from internvl_router.state import BenchmarkStore
    n = 7
    rows = [dict(sample_id=str(i), eval_id=i, input_ids=[0,1], feature_index=0,
                 question='question', answer='answer') for i in range(n)]
    atomic_jsonl(tmp_path/'inputs.jsonl', rows)
    reader = SimpleNamespace(samples=rows, manifest={'fingerprint':'fixture'},
                             array=np.full((n,1536),1/1536,np.float32))
    run = dict(policy=dict(test_count=n,bench_batch=8), identities={'benchmark':{'E3':'test'}})
    build_selection(tmp_path,reader,{'E3':np.arange(n)},loss_names=['E3'],fingerprint='test',expected_count=n)
    rows,order,ks,batches = configuration_plan(tmp_path,run,'E3')
    cache = [np.zeros((6,256,2048),np.float16)]
    calls = []

    def generate(model, tokenizer, batch, features):
        calls.append(len(batch[0]['selection']))
        return [dict(prediction='test') for row in batch]

    for _ in range(2):
        execute_benchmark(tmp_path,run,'E3',rows,None,None,cache,batches,order,ks,generate_fn=generate)
    assert calls == [8,16,32,64,128,256,512]
    assert len(BenchmarkStore(tmp_path,run,'E3',batches).finalized_rows()) == n
