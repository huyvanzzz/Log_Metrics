import json
import numpy as np
import pytest
torch = pytest.importorskip('torch')
pytest.importorskip('internvl_router_reg')
from internvl_router.data import save_dataset
from internvl_benchmark.store import atomic_json
from . import VARIANTS
from .model import make_model
from .training import fit, load_best, Inputs
from .report import plot
from .reference import SPLIT


def test_controlled_training(tmp_path):
    assert np.bincount(SPLIT).tolist() == [27313, 3412, 3413]
    torch.set_num_threads(3)
    rng = np.random.default_rng(42)
    n = 36
    a = dict(frame_row=np.arange(n)%4, log_id=np.arange(n)%4,
             question_id=np.arange(n)%5, template_id=np.arange(n)%2,
             q_offsets=np.arange(n+1)*3, q_tokens=np.arange(n*3)%5, split=np.arange(n)%3,
             prompt_length=np.full(n,1650), delta=rng.random((n,7))*.1)
    np.save(tmp_path/'pooled.npy', rng.normal(size=(4,6,16,2048)).astype('float16'))
    atomic_json(tmp_path/'version.json',dict(test=True))
    atomic_json(tmp_path/'inputs_meta.json',dict(test=True))
    save_dataset(tmp_path,a,rng.normal(size=(5,2048)),np.arange(5),dict(cells=16))
    for name in VARIANTS:
        batch = Inputs(tmp_path,name,'cpu').batch(np.arange(3))
        model = make_model(name,119).train()
        result = model(*batch)
        assert result.shape == (3,7)
        result.sum().backward()
        if name in ('E2','E3'):
            assert model.text.training == (name == 'E2')
            assert all(p.requires_grad == (name == 'E2') for p in model.text.parameters())
            assert model.projection[1].weight.grad.count_nonzero() == 0
            assert model.residual[-1].weight.grad.count_nonzero() > 0
        fit(tmp_path,tmp_path,name,'cpu')
        pred = load_best(tmp_path,name,'cpu')(*batch)
        assert torch.isfinite(pred).all()
        report = json.loads((tmp_path/name/'offline.json').read_text())
        assert len(report['history']) == 10 and len(report['test']['sweep']) == 40
    from .diagnostics import analyze, permutation
    tables = analyze(tmp_path, tmp_path, seeds=range(2), device='cpu')
    assert len(tables['correction']) == 14
    assert len(tables['shuffle_runs']) == 18
    sources = np.array([0,0,0,1,2,3,3])
    groups = np.array([0,0,0,0,0,1,1])
    ix, donor = permutation(groups, sources, 0)
    assert len(ix) == 4 and set(ix) == set(donor)
    assert (sources[ix] != sources[donor]).all()
    assert (groups[ix] == groups[donor]).all()
    assert len(plot(tmp_path,VARIANTS)) == 8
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
