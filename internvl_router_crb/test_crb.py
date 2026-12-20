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
             prompt_length=np.full(n,1650),
             delta=rng.random((n,7))*.05 + np.array([.8,.6,.5,.005,.005,.005,.005]))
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
    check_extension(tmp_path)
    check_advanced_extension(tmp_path)


def check_advanced_extension(root):
    import importlib
    import sys
    import pandas as pd
    from pathlib import Path
    src = root/'src'
    cell = (Path(__file__).parent/'extras/E8_E10_cell.py').read_text(encoding='utf8')
    scope = {}
    exec(cell.rsplit('\nrun_advanced_extension(', 1)[0], scope)
    package, out = scope['install_advanced_extension'](src, root, root)
    sys.path.insert(0, str(src))
    try:
        training = importlib.import_module(package+'.training')
        for v in ('E8','E9','E10'):
            training.fit(root, out, v, 'cpu')
            model = training.load_best(out, v, 'cpu').train()
            assert not model.text.training and all(not p.requires_grad for p in model.text.parameters())
            assert (model.gate is not None) == (v == 'E8')
            assert len(model.blocks) == (2 if v == 'E9' else 0)
        history = json.loads((out/'E10/offline.json').read_text())['history']
        assert all(r['train_objective'] > r['train_loss'] for r in history)
        scope['show_advanced_results'](package, root, out, lambda x: None, lambda filename: filename, device='cpu')
        df = pd.read_csv(out/'test_comparison.csv')
        assert list(df.variant) == ['E0','E1','E8','E9','E10']
        assert np.isfinite(df.marginal_mae).all()
        assert len(pd.read_csv(out/'shuffle_runs.csv')) == 60
        for name in ('01_checkpoints','02_E11','03_E12'):
            source = (Path(__file__).parent/f'extras/{name}_cell.py').read_text(encoding='utf8')
            scope = dict(OUTPUT_ROOT=root, TRAIN=root, display=lambda value: None)
            exec(source,scope)
            if name=='01_checkpoints':
                df = pd.read_csv(root/'priority_1_checkpoints/comparison.csv')
                assert set(df.variant)=={'E0','E1','E8','E9','E10'}
                assert set(df.checkpoint)=={'best','latest'}
                pareto = (Path(__file__).parent/'extras/01b_pareto_cell.py').read_text(encoding='utf8')
                exec(pareto,scope)
                folder = root/'priority_1_pareto'
                assert len(list(folder.glob('*_pareto.png'))) == 5
                points = pd.read_csv(folder/'pareto_points.csv')
                assert len(points[points.curve.str.endswith('_target64')]) == len(df)
            else:
                folder = next(x for x in root.glob('priority_'+scope['VARIANT']+'_*') if x.is_dir())
                pack = np.load(folder/'best_deg_test.npz')
                assert pack['gate_values'].shape[1] == (1 if name=='02_E11' else 7)
                np.testing.assert_allclose(pack['text_logits']+pack['gate_values']*pack['raw_residual_logits'],pack['final_logits'])
                assert len(pd.read_csv(folder/'shuffle_runs.csv'))==15
    finally:
        sys.path.remove(str(src))


def check_extension(root):
    import importlib
    import sys
    from pathlib import Path
    from shutil import copytree
    here = Path(__file__).parent
    src = root/'src'
    copytree(here, src/here.name)
    cell = (here/'extras/E4_E7_cell.py').read_text(encoding='utf8')
    scope = {}
    exec(cell.rsplit('\nrun_attention_extension(', 1)[0], scope)
    package, out = scope['install_attention_extension'](src, root, root)
    sys.path.insert(0, str(src))
    try:
        training = importlib.import_module(package+'.training')
        for v in ('E4','E5','E6','E7'):
            training.fit(root, out, v, 'cpu')
            model = training.load_best(out, v, 'cpu').train()
            assert model.text.training == (v in ('E5','E7'))
            assert model.cross == (v in ('E6','E7'))
        variants = importlib.import_module(package).VARIANTS
        assert len(importlib.import_module(package+'.report').plot(out, variants)) == 16
        tables = importlib.import_module(package+'.diagnostics').analyze(root,out,seeds=range(2),device='cpu')
        assert len(tables['correction']) == 42
        assert len(tables['shuffle_runs']) == 42
    finally:
        sys.path.remove(str(src))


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
