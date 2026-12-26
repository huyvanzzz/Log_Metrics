"""End-to-end CPU checks of every method plan, MAP teacher/training and reporting on a tiny model."""
import json
import urllib.request

import numpy as np
import pytest
import torch

URL = 'https://huggingface.co/OpenGVLab/InternVL2_5-2B/resolve/573169ee54df216786bb9a189e9a32a060a008cf/'
VIEWS, PER = 6, 256


class Tok:
    def decode(self, ids, skip_special_tokens=True):
        return ' '.join(f'w{i}' for i in ids if i not in (2, 63))


@pytest.fixture(scope='module')
def tiny(tmp_path_factory):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from internvl_benchmark.adapter import build_adapter
    p = tmp_path_factory.mktemp('native_integration')
    for name in ['modeling_internlm2.py', 'configuration_internlm2.py']:
        try:
            (p / name).write_bytes(urllib.request.urlopen(URL + name, timeout=30).read())
        except OSError as exc:
            pytest.skip(f'Pinned native source unavailable: {exc}')
    cls = get_class_from_dynamic_module('modeling_internlm2.InternLM2ForCausalLM', str(p))
    cfg = get_class_from_dynamic_module('configuration_internlm2.InternLM2Config', str(p))
    torch.manual_seed(0)
    model = cls(cfg(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                    num_key_value_heads=2, max_position_embeddings=4096)).eval()
    return build_adapter(model)


def rows_and_features(count=2):
    rng = np.random.default_rng(0)
    rows, feats = [], []
    for i in range(count):
        ids = [1, 7, 8] + [9] * (VIEWS * PER) + [20 + j for j in range(3 + i)] + [62]
        image = [j for j, v in enumerate(ids) if v == 9]
        rows.append(dict(input_ids=ids, image_positions=image, sample_id=f's{i}', eval_id=i, question='q',
                         answer='A' if i == 0 else 'a car', feature_index=i, feature_key=f'k{i}'))
        feats.append(rng.standard_normal((VIEWS, PER, 32)).astype(np.float32))
    return rows, feats


def patch_ids(monkeypatch):
    """Tiny vocab: map the template ids the helpers look for onto in-vocab ids."""
    import internvl_driving_pruners.common as common
    monkeypatch.setattr(common, 'EOS', 62)


@pytest.mark.parametrize('config', [
    dict(method='full'),
    dict(method='prune2drive', layer=1, tokens_per_view=16, ratios=[1, 2, 1, 1, 1, 1]),
    dict(method='mvpruner', stage1_layer=0, stage2_layer=2, r1=0.25, r2=0.5, relevance_norm='minmax'),
    dict(method='map', tokens_per_view=16, mode='global', k0_ratio=0.5),
    dict(method='map', tokens_per_view=16, mode='per_view', k0_ratio=0.5),
])
def test_every_method_generates_with_expected_budgets(tiny, config, tmp_path, monkeypatch):
    from internvl_driving_pruners import bench
    from internvl_driving_pruners.config import normalize_config
    from internvl_driving_pruners.map_method import AttentionPredictor, save_predictor
    patch_ids(monkeypatch)
    c = normalize_config(config)
    if c['method'] == 'map':
        path = tmp_path / 'p.pt'
        save_predictor(path, AttentionPredictor(input_dim=32, hidden_dim=16, proj_dim=8), {})
        from internvl_benchmark.store import digest
        c.update(predictor=str(path), predictor_sha256=digest(path))
    rows, feats = rows_and_features()
    log = []
    plan = bench.build_plan(c, tiny, torch.device('cpu'), log)
    from internvl_driving_pruners import engine
    monkeypatch.setattr(engine, 'EOS', 63)
    result, seconds = bench.run_batch(tiny, Tok(), rows, [torch.from_numpy(f) for f in feats], plan, max_new_tokens=3)
    assert len(result) == 2 and seconds >= 0
    for rec in result:
        assert 0 < rec['avg_retention'] <= 1 and rec['generated_length'] >= 1
        if c['method'] == 'full':
            assert rec['kept_per_view'] == {} and rec['avg_retention'] == 1
        elif c['method'] == 'prune2drive':
            assert list(rec['kept_per_view']) == ['1']  # pruned only before layer 1
            assert sum(rec['kept_per_view']['1']) == 96 and rec['kept_per_view']['1'][1] == max(rec['kept_per_view']['1'])
        elif c['method'] == 'mvpruner':
            assert sum(rec['kept_per_view']['0']) == 384
            assert all(a >= b for a, b in zip(rec['kept_per_view']['0'], rec['kept_per_view']['2']))
        elif c['mode'] == 'global':
            assert sum(rec['kept_per_view']['0']) == 96
        else:
            assert rec['kept_per_view']['0'] == [16] * 6
    if c['method'] == 'mvpruner':
        assert len(log) == 2 and sum(log[0]['k1']) == 384


def test_map_teacher_and_training_step(tiny, monkeypatch):
    from internvl_driving_pruners.map_method import AttentionPredictor, kl_loss, qcts
    from internvl_driving_pruners.teacher import _batch_inputs, layer_distributions
    patch_ids(monkeypatch)
    rows, feats = rows_and_features()
    cache = {i: torch.from_numpy(f) for i, f in enumerate(feats)}
    dist = layer_distributions(tiny, rows, [cache[r['feature_index']] for r in rows])
    assert dist.shape == (2, 4, VIEWS * PER)
    assert torch.allclose(dist.sum(-1), torch.ones(2, 4), atol=1e-4)
    teacher, layer, js = qcts(dist[0], dist[1])
    assert 0 <= layer < 4 and js.shape == (4,)
    predictor = AttentionPredictor(input_dim=32, hidden_dim=16, proj_dim=8)
    inputs = _batch_inputs(tiny, rows, cache)
    assert inputs[0].shape[:2] == (2, 4) and inputs[3].shape == (2, VIEWS * PER, 32)
    assert inputs[4][0, 0].item() == 3  # original position of the first visual token
    loss = kl_loss(dist[:, layer], predictor(*inputs))
    loss.backward()
    assert torch.isfinite(loss) and predictor.w_q.weight.grad is not None


def test_config_validation_and_names():
    from internvl_driving_pruners.config import assignments, validate_configs
    configs = validate_configs([dict(method='prune2drive'), dict(method='mvpruner', stage2_layer=16),
                                dict(method='map', mode='per_view')], 8)
    assert [c['name'] for c in configs] == ['prune2drive_l01_k064_uniform',
                                            'mvpruner_s00-16_r1-0.500_r2-0.500_raw', 'map_per_view_k064_k0-0.50']
    assert assignments(['a', 'b', 'c']) == [['a', 'c'], ['b']]
    mv = validate_configs([dict(method='mvpruner', total_tokens=153), dict(method='mvpruner', total_tokens=76)], 8)
    assert [(c['name'], c['k1_total'], c['k2_total'], c['avg_visual_tokens']) for c in mv] == [
        ('mvpruner_t0153_s00-12_raw', 261, 45, 153.0), ('mvpruner_t0076_s00-12_raw', 139, 13, 76.0)]
    for bad in (dict(method='mvpruner', stage1_layer=5, stage2_layer=3), dict(method='prune2drive', layer=24),
                dict(method='mvpruner', total_tokens=153, r1=0.5), dict(method='mvpruner', total_tokens=3),
                dict(method='map', mode='x'), dict(method='nope')):
        with pytest.raises(ValueError):
            validate_configs([bad], 8)
    with pytest.raises(ValueError):
        validate_configs([dict(method='full'), dict(method='full')], 8)


def test_tpe_score_split_by_acc_type(monkeypatch):
    """0.5*language (non-ACC rows) + 0.5*exact-match ACC on drivevqa_eval closed-vocabulary rows."""
    from internvl_driving_pruners import tpe
    seen = {}
    monkeypatch.setattr(tpe, 'language_score', lambda p, r: seen.update(p=p, r=r) or 0.3)
    value = tpe.score([dict(prediction='Yes.', reference='Yes.', acc_type='yes_no'),
                       dict(prediction='yes.', reference='Yes.', acc_type='yes_no'),  # exact match, case matters
                       dict(prediction='x', reference='a car', acc_type=None)])
    assert value['accuracy'] == 0.5 and value['n_acc'] == 2 and abs(value['score'] - 0.4) < 1e-9
    assert seen == dict(p=['x'], r=['a car'])
    assert tpe.score([dict(prediction='x', reference='a car', acc_type=None)])['score'] == 0.3
    # paper Eq. 2: minus lambda * sum(alpha)
    rows = [dict(prediction='Yes.', reference='Yes.', acc_type='yes_no'), dict(prediction='x', reference='y', acc_type=None)]
    penalised = tpe.score(rows, [0.5] * 6, 0.05)
    assert abs(penalised['reward'] - 0.65) < 1e-9 and abs(penalised['penalty'] - 0.15) < 1e-9
    assert abs(penalised['score'] - 0.5) < 1e-9


def test_tpe_search_counts_follow_official_fastv_r():
    """Official llava_arch.py: fastv_r = alpha * 0.1 * 6, kept = int(256 * fastv_r), not normalised."""
    from internvl_driving_pruners.tpe import search_counts
    assert search_counts([0.9] * 6) == [138] * 6                # int(256 * 0.54), first trial
    assert search_counts([1 / 6] * 6) == [25] * 6               # sum(alpha) = 1 -> about 10% (153.6)
    assert search_counts([0.01, 1, 0.5, 0.2, 0.3, 0.4]) == [1, 153, 76, 30, 46, 61]
    assert search_counts([0.001] * 6) == [1] * 6                # at least one token per view


def test_prepare_tpe_takes_rows_500_to_1000_and_yes_no_acc(tmp_path, monkeypatch):
    from internvl_driving_pruners import data, runtime
    pool = [dict(sample_id=f'train-{i}', question='Is it a car?' if i % 3 == 0 else f'What is {i}?',
                 answer=('Yes.' if i % 2 else 'No.') if i % 3 == 0 else 'A car.', feature_index=0)
            for i in range(1200)]
    pool[700]['question'], pool[700]['answer'] = 'What is the moving status of object <c1,CAM_BACK,1.0,2.0>?', 'Going ahead.'

    class Dataset:
        views = 6
        def rows(self, split):
            return pool
    monkeypatch.setattr(runtime, '_common', lambda *a, **k: (dict(path='m', identity={}), dict(index={})))
    monkeypatch.setattr(runtime, 'cache_fingerprint', lambda cache: 'c')
    monkeypatch.setattr(runtime, 'identity', lambda rows: 'i')
    monkeypatch.setattr(runtime, 'code_identity', lambda: 'code')
    monkeypatch.setattr(data, 'make_dataset', lambda name, prepared_input='': Dataset())
    monkeypatch.setattr(data, 'tokenize', lambda rows, *a, **k: rows)
    root, run = runtime.prepare_tpe(tmp_path / 'search')
    from internvl_benchmark.store import read_jsonl
    rows = read_jsonl(root / 'inputs.jsonl')
    assert [r['sample_id'] for r in rows] == [f'train-{i}' for i in range(500, 1000)]
    assert {r['acc_type'] for r in rows} == {'yes_no', None}
    assert all((r['acc_type'] == 'yes_no') == r['question'].startswith('Is it') for r in rows)
    exp = run['experiment']
    assert (exp['rows'], exp['search_rule'], exp['penalty'], exp['layer']) == ([500, 1000], 'int(256*alpha*0.1*6)', 0.05, 1)
    with pytest.raises(ValueError, match='exceeds'):
        runtime.prepare_tpe(tmp_path / 'other', rows=(500, 5000))


def _llama_item(i, answer):
    cams = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')
    return dict(id=f'scene_frame_{i}', image=[f'data/nuscenes/samples/{c}/f{i % 7}__{c}__1.jpg' for c in cams],
                conversations=[dict(**{'from': 'human'}, value=f'<image>\nQuestion {i}? Options: A. x B. y'),
                               dict(**{'from': 'gpt'}, value=answer)])


def test_llama_rows_follow_official_parsing(tmp_path, monkeypatch):
    from internvl_driving_pruners import data
    from internvl_benchmark.cache import CAMERAS
    path = tmp_path / 'test_llama.json'
    path.write_text(json.dumps([_llama_item(0, 'B'), _llama_item(1, 'No.')]), encoding='utf-8')
    with pytest.raises(ValueError, match='sha256'):
        data.llama_rows(path)
    monkeypatch.setattr(data, 'LLAMA_SHA256', data.digest(path))
    rows = data.llama_rows(tmp_path)  # folder works too
    assert rows[0]['question'] == 'Question 0? Options: A. x B. y'  # drive_nni.py:115 question[8:]
    assert rows[0]['answer'] == 'B' and rows[1]['answer'] == 'No.' and rows[1]['sample_id'] == 'llama-1'
    assert list(rows[0]['camera_paths']) == list(CAMERAS)
    assert rows[0]['camera_paths']['Back-Left'].endswith('__CAM_BACK_LEFT__1.jpg')


def test_official_choice_rule_and_acc_exact():
    from internvl_driving_pruners import tpe
    assert tpe.is_official_choice('A') and not tpe.is_official_choice(' A') and not tpe.is_official_choice('A.')
    assert not tpe.is_official_choice('No.') and not tpe.is_official_choice('1')


def test_tpe_score_choice_rows_first_character(monkeypatch):
    """ACC = first character of the output == one-letter GT, paired row by row; other rows (yes/no too) by language."""
    from internvl_driving_pruners import tpe
    seen = {}
    monkeypatch.setattr(tpe, 'language_score', lambda p, r: seen.update(p=p, r=r) or 0.2)
    value = tpe.score([dict(prediction='B', reference='B', acc_type='choice'),
                       dict(prediction='C. Going ahead.', reference='C', acc_type='choice'),
                       dict(prediction='Going ahead.', reference='A', acc_type='choice'),
                       dict(prediction='No.', reference='No.', acc_type=None)], [0.5] * 6, 0.05)
    assert value['n_acc'] == 3 and abs(value['accuracy'] - 2 / 3) < 1e-12
    assert tpe.acc_prediction('', 'choice') == '' and tpe.acc_prediction('Yes.', 'yes_no') == 'Yes.'
    assert seen == dict(p=['No.'], r=['No.'])
    assert abs(value['score'] - (0.5 * 0.2 + 0.5 * 2 / 3 - 0.15)) < 1e-12


def test_prepare_tpe_on_test_llama(tmp_path, monkeypatch):
    from internvl_driving_pruners import data, runtime
    items = [_llama_item(i, 'ABCD'[i % 4] if i % 5 == 0 else ('Yes.' if i % 2 else 'A car.')) for i in range(1100)]
    path = tmp_path / 'in' / 'test_llama.json'
    path.parent.mkdir()
    path.write_text(json.dumps(items), encoding='utf-8')
    monkeypatch.setattr(data, 'LLAMA_SHA256', data.digest(path))
    monkeypatch.setattr(runtime, '_common', lambda *a, **k: (dict(path='m', identity={}), dict(index={})))
    monkeypatch.setattr(runtime, 'cache_fingerprint', lambda cache: 'c')
    monkeypatch.setattr(runtime, 'identity', lambda rows: 'i')
    monkeypatch.setattr(runtime, 'code_identity', lambda: 'code')
    monkeypatch.setattr(data, 'tokenize', lambda rows, *a, **k: rows)
    root, run = runtime.prepare_tpe(tmp_path / 'search', llama_input=str(path.parent))
    from internvl_benchmark.store import read_jsonl
    rows = read_jsonl(root / 'inputs.jsonl')
    assert [r['sample_id'] for r in rows] == [f'llama-{i}' for i in range(500, 1000)]
    assert all((r['acc_type'] == 'choice') == (i % 5 == 0) for i, r in zip(range(500, 1000), rows))
    exp = run['experiment']
    assert (exp['split'], exp['acc_rule'], exp['max_new_tokens'], exp['penalty'], exp['layer']) == \
        ('test_llama', 'choice', 1024, 0.05, 1)
    assert exp['data']['sha256'] == data.digest(path)
    with pytest.raises(ValueError, match='exceeds'):
        runtime.prepare_tpe(tmp_path / 'other', rows=(500, 2000), llama_input=str(path))


def test_notebooks_are_built_and_parse():
    import ast
    from pathlib import Path
    from scripts.build_internvl_driving_pruners_notebooks import NOTEBOOKS
    root = Path(__file__).resolve().parents[1] / 'notebooks'
    for name, build in NOTEBOOKS.items():
        stored = json.loads((root / name).read_text(encoding='utf-8'))
        assert stored == json.loads(json.dumps(build())), f'{name} is stale; rerun the builder'
        for cell in stored['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))
                assert cell['outputs'] == []
        text = json.dumps(stored)
        assert "SOURCE_BRANCH = 'duong-ablation'" in text and 'internvl_driving_pruners' in text


def test_execute_config_resume_and_report(tiny, tmp_path, monkeypatch):
    """Batch journal, resume without recomputation, predictions file and summary (stub scorer)."""
    from internvl_benchmark.store import atomic_json, read_json
    from internvl_driving_pruners import bench, engine, reporting, runtime
    patch_ids(monkeypatch)
    monkeypatch.setattr(engine, 'EOS', 63)
    rows, feats = rows_and_features(3)
    cache = {i: f.astype(np.float16) for i, f in enumerate(feats)}
    experiment = dict(stage='benchmark', count=3, batch_size=2, code=runtime.code_identity())
    runtime._init_run(tmp_path, experiment, {'inputs.jsonl': rows})
    config = dict(method='prune2drive', layer=1, tokens_per_view=16, budget=96, ratios=[1.0] * 6, name='p2d')
    atomic_json(tmp_path / 'configs' / 'p2d' / 'config.json', config)
    atomic_json(tmp_path / 'requested.json', dict(configs=['p2d']))
    original = bench.run_batch
    calls = []

    def short(*args, **kwargs):
        calls.append(1)
        return original(*args, **dict(kwargs, max_new_tokens=2))
    monkeypatch.setattr(bench, 'run_batch', short)
    progress = []
    bench.execute_config(tmp_path, 'p2d', tiny, Tok(), cache, update=lambda **k: progress.append(k), check=lambda: None)
    assert len(calls) == 2 and runtime.config_complete(tmp_path, 'p2d')
    (tmp_path / 'configs' / 'p2d' / 'complete.json').unlink()
    bench.execute_config(tmp_path, 'p2d', tiny, Tok(), cache, update=lambda **k: None, check=lambda: None)
    assert len(calls) == 2  # resumed entirely from the journal
    stub = lambda rows: dict(metrics={'BLEU-4': 0.1, 'CIDEr': 0.2},
                             acc=dict(overall=dict(acc=0.5, majority_baseline=0.4)))
    summary = reporting.score_benchmark(tmp_path, scorer=stub)
    assert summary[0]['final_visual_tokens'] == 96 and summary[0]['scored']
    assert summary[0]['BLEU-4'] == 0.1 and summary[0]['ACC-overall'] == 0.5
    assert (tmp_path / 'reports' / 'summary.csv').exists()
    # Default scorer is drivevqa_eval; a 3-row run is a subset, so it is reported but not scored.
    unscored = reporting.score_benchmark(tmp_path)
    assert not unscored[0]['scored'] and 'BLEU-4' not in unscored[0]
    assert reporting.bundle(tmp_path).exists()
    run = read_json(tmp_path / 'run.json')
    with pytest.raises(ValueError):
        runtime._init_run(tmp_path, dict(run['experiment'], batch_size=4), {'inputs.jsonl': rows})


def test_map_phases_end_to_end(tiny, tmp_path, monkeypatch):
    from internvl_driving_pruners import runtime, teacher
    from internvl_driving_pruners.map_method import load_predictor
    patch_ids(monkeypatch)
    rows, feats = rows_and_features(3)
    cache = {i: f.astype(np.float16) for i, f in enumerate(feats)}
    train, val = rows[:2], rows[2:]
    refs = [dict(r, sample_id='ref-' + r['feature_key'], question='ref') for r in rows]
    experiment = dict(stage='map', batch_size=2, seed=1, predictor=dict(input_dim=32, hidden_dim=16, proj_dim=8,
                      rope_base=10000.0), epochs=2, learning_rate=1e-3, weight_decay=0.0, train_batch_size=2,
                      code=runtime.code_identity())
    runtime._init_run(tmp_path, experiment, {'train.jsonl': train, 'val.jsonl': val, 'ref.jsonl': refs})
    noop = dict(update=lambda **k: None, check=lambda: None)
    for phase in ('teacher_ref', 'teacher'):
        assert not teacher.phase_complete(tmp_path, phase)
        for items in teacher.work_for(tmp_path, phase):
            teacher.run_teacher(tmp_path, phase, items, tiny, cache, **noop)
        assert teacher.phase_complete(tmp_path, phase) and teacher.work_for(tmp_path, phase) == [[]]
    loaded, teachers, layers = teacher.load_teachers(tmp_path, 'train')
    assert teachers.shape == (2, VIEWS * PER) and np.allclose(teachers.sum(-1), 1, atol=1e-3)
    assert layers.min() >= 0 and layers.max() < 4
    teacher.run_train(tmp_path, tiny, cache, **noop)
    assert teacher.phase_complete(tmp_path, 'train')
    predictor, meta = load_predictor(tmp_path / 'predictor' / 'best.pt', 'cpu')
    assert len(meta['history']) >= 1 and predictor.config['input_dim'] == 32


def test_tpe_storage_resume_and_best(tmp_path):
    optuna = pytest.importorskip('optuna')
    from internvl_benchmark.store import atomic_json
    from internvl_driving_pruners import tpe
    atomic_json(tmp_path / 'run.json', dict(experiment=dict(layer=1, budget=153, split='train', seed=0,
                                                            search_space=[0.01, 1.0], initial_ratio=0.9)))
    tpe.enqueue_initial(tmp_path)
    tpe.enqueue_initial(tmp_path)  # only once
    study = tpe._study(tmp_path, 0)
    first = study.ask()
    assert [first.suggest_float(f'view_{i + 1}', 0.01, 1.0) for i in range(6)] == [0.9] * 6  # uniform split
    first.set_user_attr('counts', [26, 26, 26, 25, 25, 25])
    study.tell(first, 0.3)
    for value in (0.2, 0.5):
        trial = study.ask()
        for i in range(6):
            trial.suggest_float(f'view_{i + 1}', 0.1, 1.0)
        trial.set_user_attr('counts', [64] * 6)
        study.tell(trial, value)
    study.ask()  # left RUNNING, as after a crash
    assert tpe.finished_trials(tmp_path) == 3
    assert tpe.mark_stale_running(tmp_path) == 1
    best = tpe.write_best(tmp_path)
    assert best['score'] == 0.5 and best['schema'] == 'prune2drive-tpe-best-v1' and len(best['ratios']) == 6
    assert best['uniform_score'] == 0.3 and best['budget'] == 153 and best['split'] == 'train'


def test_tpe_best_v2_keeps_raw_ratios(tmp_path):
    pytest.importorskip('optuna')
    from internvl_benchmark.store import atomic_json
    from internvl_driving_pruners import tpe
    atomic_json(tmp_path / 'run.json', dict(experiment=dict(layer=1, split='train', seed=0, rows=[500, 1000],
                                                            search_rule='int(256*alpha*0.1*6)', penalty=0.05, search_space=[0.01, 1.0],
                                                            initial_ratio=0.9)))
    study = tpe._study(tmp_path, 0)
    trial = study.ask()
    ratios = [trial.suggest_float(f'view_{i + 1}', 0.01, 1.0) for i in range(6)]
    trial.set_user_attr('counts', tpe.search_counts(ratios))
    trial.set_user_attr('reward', 0.7)
    study.tell(trial, 0.7 - 0.05 * sum(ratios))
    best = tpe.write_best(tmp_path)
    assert best['schema'] == 'prune2drive-tpe-best-v2' and best['budget'] is None and best['ratios'] == ratios
    assert best['search_tokens'] == sum(tpe.search_counts(ratios)) and abs(best['sum_ratios'] - sum(ratios)) < 1e-12
    assert (best['search_rule'], best['penalty'], best['rows']) == ('int(256*alpha*0.1*6)', 0.05, [500, 1000])


def test_prune2drive_total_tokens_and_tpe_budget_check(tmp_path):
    from internvl_benchmark.store import atomic_json
    from internvl_driving_pruners.config import validate_configs
    from internvl_driving_pruners.prune2drive import view_counts
    from internvl_driving_pruners.runtime import _resolve_config
    c153, c76 = validate_configs([dict(method='prune2drive', total_tokens=153),
                                  dict(method='prune2drive', total_tokens=76, ratios=[2, 1, 1, 1, 1, 1])], 8)
    assert (c153['name'], c153['budget'], c76['name'], c76['budget']) == (
        'prune2drive_l01_t0153_uniform', 153, 'prune2drive_l01_t0076_custom', 76)
    assert sum(view_counts(c153['ratios'], 153)) == 153 and sum(view_counts(c76['ratios'], 76)) == 76
    with pytest.raises(ValueError):
        validate_configs([dict(method='prune2drive', total_tokens=153, tokens_per_view=64)], 8)
    best = tmp_path / 'best.json'
    atomic_json(best, dict(schema='prune2drive-tpe-best-v1', ratios=[1, 2, 1, 1, 1, 1], layer=1, budget=153))
    ok = _resolve_config(validate_configs([dict(method='prune2drive', total_tokens=153, ratios=f'tpe:{best}')], 8)[0])
    assert ok['ratios'] == [1.0, 2.0, 1.0, 1.0, 1.0, 1.0] and ok['ratios_source']['budget'] == 153
    with pytest.raises(ValueError, match='searched for 153 tokens'):
        _resolve_config(validate_configs([dict(method='prune2drive', total_tokens=76, ratios=f'tpe:{best}')], 8)[0])
    # v2: raw ratios of one search serve every budget, normalised to the config's budget
    raw = tmp_path / 'best_v2.json'
    atomic_json(raw, dict(schema='prune2drive-tpe-best-v2', ratios=[0.9, 0.5, 0.1, 0.8, 0.2, 0.1], layer=1,
                          budget=None, search_rule='int(256*alpha*0.1*6)'))
    for total in (153, 76):
        c = _resolve_config(validate_configs([dict(method='prune2drive', total_tokens=total, ratios=f'tpe:{raw}')], 8)[0])
        assert c['ratios'] == [0.9, 0.5, 0.1, 0.8, 0.2, 0.1] and sum(view_counts(c['ratios'], c['budget'])) == total
        assert c['ratios_source']['schema'] == 'prune2drive-tpe-best-v2'
    with pytest.raises(ValueError, match='searched at layer 1'):
        _resolve_config(validate_configs([dict(method='prune2drive', layer=2, total_tokens=153, ratios=f'tpe:{raw}')], 8)[0])


def test_preflight_engine_matches_native(tiny):
    from internvl_driving_pruners.bench import preflight
    rows, feats = rows_and_features(2)
    assert preflight(tiny, rows, {i: torch.from_numpy(f) for i, f in enumerate(feats)}, steps=4)['equal']


def test_direct_configs_and_validation():
    from internvl_driving_pruners.config import normalize_config
    from internvl_driving_pruners.direct import configs, sources_needed
    normalized = [normalize_config(c) for c in configs([153, 76], {153: 76, 76: 38}, ('last', 'mean'))]
    assert [c['name'] for c in normalized] == [
        'direct_sum24-last_t0153', 'direct_sum24-mean_t0153', 'direct_qcts-mean_t0153_topk',
        'direct_qcts-mean_t0153_k0-0076', 'direct_sum24-last_t0076', 'direct_sum24-mean_t0076',
        'direct_qcts-mean_t0076_topk', 'direct_qcts-mean_t0076_k0-0038']
    assert sources_needed(normalized) == ['qcts-mean', 'sum24-last', 'sum24-mean']
    raw = [normalize_config(c) for c in configs([153], {153: 76}, ('meanraw',), ())]
    assert [c['name'] for c in raw] == ['direct_sum24-meanraw_t0153'] and sources_needed(raw) == ['sum24-meanraw']
    from internvl_driving_pruners.direct import needs_export, needs_reference, needs_teacher
    assert needs_teacher(['sum24-meanraw']) and needs_reference(['sum24-meanraw']) and not needs_export(['sum24-meanraw'])
    with pytest.raises(ValueError):
        configs([153], {153: 76}, ('last',), ('meanraw',))  # meanraw is a Sum24 query only
    both = [normalize_config(c) for c in configs([153], {153: 76}, ('last',), ('mean', 'last'))]
    assert [c['name'] for c in both] == ['direct_sum24-last_t0153', 'direct_qcts-mean_t0153_topk',
                                         'direct_qcts-mean_t0153_k0-0076', 'direct_qcts-last_t0153_topk',
                                         'direct_qcts-last_t0153_k0-0076']
    assert sources_needed(both) == ['qcts-last', 'qcts-mean', 'sum24-last']
    for bad in (dict(method='direct', score='qcts', total_tokens=153, k0=153),
                dict(method='direct', score='qcts', total_tokens=153, k0=0.5),
                dict(method='direct', score='sum24', total_tokens=153, k0=10),
                dict(method='direct', score='sum24', query='first', total_tokens=153),
                dict(method='direct', score='other', total_tokens=153),
                dict(method='direct', score='qcts', query='first', total_tokens=153)):
        with pytest.raises(ValueError):
            normalize_config(bad)
    with pytest.raises(ValueError):
        configs([153, 76], {153: 76}, ('last',))  # one K0 per budget


def test_observer_raw_is_question_mean_before_renormalisation():
    from internvl_driving_pruners.map_method import layer_distribution, make_observer
    rng = np.random.default_rng(1)
    att = torch.from_numpy(rng.dirichlet(np.ones(40), size=(2, 5)).astype(np.float32))  # [rows, Nq, T]
    phys = torch.arange(10, 34)

    class Ctx:
        batch = 2
        def visual(self, row):
            return phys, phys - 10
        def question(self, row):
            return torch.arange(5)
        def attention(self, row, queries):
            return att[row][queries]
    store, raw = {}, {}
    make_observer(store, raw)(Ctx())
    for row in range(2):
        want_raw = att[row][:, phys].mean(0)
        assert torch.equal(raw[row][0], want_raw) and want_raw.sum() < 1  # not renormalised
        assert torch.equal(store[row][0], layer_distribution(att[row], phys))
    alone = {}
    make_observer(alone)(Ctx())  # MAP path unchanged without `raw`
    assert all(torch.equal(alone[r][0], store[r][0]) for r in range(2))


def test_build_scores_writes_sum24_meanraw(tmp_path):
    from internvl_benchmark.store import atomic_json, atomic_jsonl, read_json
    from internvl_driving_pruners import direct, teacher
    rows = [dict(eval_id=i, sample_id=f's{i}') for i in range(70)]  # two teacher chunks
    atomic_jsonl(tmp_path / 'inputs.jsonl', rows)
    rng = np.random.default_rng(2)
    raw_all = rng.random((70, VIEWS * PER)).astype(np.float32)
    for i, start, end in teacher._chunks(rows):
        n = end - start
        teacher._save_npz(teacher._chunk_path(tmp_path, 'test', i), eval_ids=np.arange(start, end),
                          sample_ids=np.array([r['sample_id'] for r in rows[start:end]]),
                          teacher=np.zeros((n, VIEWS * PER), np.float32), layer=np.zeros(n, np.int16),
                          js=np.zeros((n, 24), np.float32), layer_sum=np.ones((n, VIEWS * PER), np.float32),
                          layer_sum_raw=raw_all[start:end])
    atomic_json(tmp_path / 'direct.json', dict(sources=['sum24-mean', 'sum24-meanraw'], names=[], attention_input='',
                                               export=None))
    direct.build_scores(tmp_path)
    assert np.array_equal(direct.load_scores(tmp_path, 'sum24-meanraw'), raw_all)
    assert np.array_equal(direct.load_scores(tmp_path, 'sum24-mean'), np.ones((70, VIEWS * PER), np.float32))
    # chunks written before this change have no layer_sum_raw
    data = dict(np.load(teacher._chunk_path(tmp_path, 'test', 0)))
    data.pop('layer_sum_raw')
    teacher._save_npz(teacher._chunk_path(tmp_path, 'test', 0), **data)
    with pytest.raises(ValueError, match='predate'):
        direct.build_scores(tmp_path)


def test_direct_top_k_matches_sum24_selection():
    from internvl_sum24.data import topk_indices
    from internvl_driving_pruners.direct import top_k
    rng = np.random.default_rng(3)
    scores = rng.integers(0, 40, (16, VIEWS * PER)).astype(np.float32)  # many ties
    scores = (scores / scores.sum(-1, keepdims=True) * 20).astype(np.float32)
    for k in (1, 76, 153):
        want = topk_indices(scores, k)
        for i in range(len(scores)):
            assert sorted(top_k(torch.from_numpy(scores[i]), k).tolist()) == want[i].tolist()


def test_direct_pipeline_end_to_end(tiny, tmp_path, monkeypatch):
    """Teacher on test rows -> scores -> six direct configs -> generation -> smoke checks."""
    from internvl_benchmark.store import atomic_json, atomic_jsonl
    from internvl_driving_pruners import bench, direct, engine, runtime, teacher
    from internvl_driving_pruners.config import normalize_config
    patch_ids(monkeypatch)
    rows, feats = rows_and_features(3)
    cache = {i: f.astype(np.float16) for i, f in enumerate(feats)}
    refs = [dict(r, sample_id='ref-' + r['feature_key'], question='ref', eval_id=j) for j, r in enumerate(rows)]
    for r in refs:
        r['input_ids'] = r['input_ids'][:-2] + [r['input_ids'][-1]]  # a different (shorter) question
    runtime._init_run(tmp_path, dict(stage='benchmark', batch_size=2, code=runtime.code_identity()),
                      {'inputs.jsonl': rows, 'ref.jsonl': refs})
    noop = dict(update=lambda **k: None, check=lambda: None)
    for phase in ('teacher_ref', 'teacher'):
        for items in teacher.work_for(tmp_path, phase):
            teacher.run_teacher(tmp_path, phase, items, tiny, cache, **noop)
        assert teacher.phase_complete(tmp_path, phase)
    configs = [normalize_config(c) for c in direct.configs([153, 76], {153: 76, 76: 38}, ('last', 'mean', 'meanraw'),
                                                           ('mean', 'last'))]
    atomic_json(tmp_path / 'direct.json', dict(sources=direct.sources_needed(configs), names=[c['name'] for c in configs],
                                               attention_input='export', export='fingerprint'))
    rng = np.random.default_rng(0)
    export = (rng.dirichlet(np.ones(VIEWS * PER), size=(len(rows), 4)) * 0.6).astype(np.float32)  # raw mass < 1
    export = np.concatenate([export] * 6, axis=1)  # 24 layers like the real export
    monkeypatch.setattr(direct, 'export_layers', lambda path, rs: iter([(0, export[[r['eval_id'] for r in rs]])]))
    assert not (tmp_path / 'scores' / 'manifest.json').exists()
    real_refs = direct.reference_last(tmp_path)  # tiny model: 4 layers, from the collector
    assert all(v.shape == (4, VIEWS * PER) and 0 < v.sum(-1).min() and v.sum(-1).max() <= 1 + 1e-5
               for v in real_refs.values())
    refs_last = {k: np.concatenate([v] * 6) for k, v in real_refs.items()}  # 24 layers like the real model
    monkeypatch.setattr(direct, 'reference_last', lambda root: refs_last)
    manifest = direct.build_scores(tmp_path)
    assert direct.build_scores(tmp_path)['files'] == manifest['files'] and direct.scores_complete(tmp_path)
    assert all(sum(h) == len(rows) for h in manifest['layer_histograms'].values())
    assert set(manifest['layer_histograms']) == {'qcts-mean', 'qcts-last'}
    # qcts-last: l* and the score follow from the export and the last-query reference of the same frame.
    from internvl_driving_pruners.map_method import qcts as qcts_fn
    last_scores = direct.load_scores(tmp_path, 'qcts-last')
    for i, r in enumerate(rows):
        score, _, _ = qcts_fn(torch.from_numpy(export[i]), torch.from_numpy(refs_last[r['feature_key']]))
        assert np.allclose(last_scores[i], score.numpy())
    from internvl_sum24.data import sum_layers
    assert np.array_equal(direct.load_scores(tmp_path, 'sum24-last'), sum_layers(export))
    # Sum24-mean is the per-layer sum of the Eq. 1 distributions; QCTS is one of those layers.
    layers = teacher.layer_distributions(tiny, rows, [cache[r['feature_index']] for r in rows]).numpy()
    dist, raw = teacher.layer_distributions(tiny, rows, [cache[r['feature_index']] for r in rows], with_raw=True)
    assert np.array_equal(dist.numpy(), layers)  # the raw record does not change the Eq. 1 distributions
    assert np.allclose(dist.numpy(), (raw / raw.sum(-1, keepdim=True)).numpy(), atol=1e-6)
    assert (raw.sum(-1) <= 1 + 1e-5).all() and (raw.sum(-1) < 1 - 1e-3).any()  # raw mass, not renormalised
    qcts, total, best, total_raw = direct.teacher_scores(tmp_path, rows)
    assert np.allclose(total, layers.sum(1), atol=1e-5)
    # Sum24-meanraw: per-layer sum of the question-averaged attention without renormalisation.
    assert np.allclose(total_raw, raw.numpy().sum(1), atol=1e-5)
    assert np.array_equal(direct.load_scores(tmp_path, 'sum24-meanraw'), total_raw)
    assert all(np.allclose(qcts[i], layers[i, best[i]], atol=1e-6) for i in range(len(rows)))
    monkeypatch.setattr(engine, 'EOS', 63)
    for c in configs:
        plan = bench.build_plan(c, tiny, torch.device('cpu'), root=tmp_path)
        out = []
        for start in range(0, len(rows), 2):
            batch = rows[start:start + 2]
            result, _ = bench.run_batch(tiny, Tok(), batch, [torch.from_numpy(feats[r['feature_index']]) for r in batch],
                                        plan, max_new_tokens=2)
            out += [dict(rec, eval_id=r['eval_id']) for rec, r in zip(result, batch)]
        assert all(sum(rec['kept_per_view']['0']) == c['total_tokens'] for rec in out)
        atomic_json(tmp_path / 'configs' / c['name'] / 'config.json', c)
        atomic_jsonl(tmp_path / 'configs' / c['name'] / 'predictions.jsonl', out)
    report = direct.check(tmp_path, [c['name'] for c in configs])
    assert len(report) == 14 and all(r['selection_matches_scores'] for r in report)
    diversity = [r for r in report if r['k0'] is not None]
    assert [r['k0'] for r in diversity] == [76, 76, 38, 38]
    assert all(r['rows_different_from_topk'] >= 1 and 0 < r['mean_overlap_with_topk'] < 1 for r in diversity)


def test_prepare_direct_writes_refs_spec_and_allows_added_configs(tmp_path, monkeypatch):
    import sys
    import types
    from internvl_benchmark.store import atomic_json, atomic_jsonl, read_json, read_jsonl
    from internvl_driving_pruners import data, runtime
    rows, _ = rows_and_features(3)
    rows[2]['feature_key'] = rows[0]['feature_key']  # two questions on one frame -> 2 reference rows
    for r in rows:
        r['camera_paths'] = [r['feature_key']]

    def fake_prepare(output, *, configs, **kw):
        root = tmp_path / 'run'
        atomic_jsonl(root / 'inputs.jsonl', rows)
        atomic_json(root / 'execution.json', dict(model_dir='m', cache_receipt=dict(index={})))
        atomic_json(root / 'requested.json', dict(configs=[c['name'] for c in runtime.validate_configs(configs, 8)]))
        return root, dict(fingerprint='f')
    monkeypatch.setattr(runtime, 'prepare_benchmark', fake_prepare)
    monkeypatch.setattr(data, 'tokenize', lambda rs, model_dir, index, **k: [dict(r, tokenized=True) for r in rs])
    root, _ = runtime.prepare_direct(tmp_path, sum24_queries=('mean',))
    refs = read_jsonl(root / 'ref.jsonl')
    assert len(refs) == 2 and all(r['question'] == 'What is shown in these images?' and r['tokenized'] for r in refs)
    assert read_json(root / 'direct.json')['sources'] == ['qcts-mean', 'sum24-mean']
    # Default K0 = round(0.75 * K), as the team's 48/64.
    assert {n for n in read_json(root / 'direct.json')['names'] if '_k0-' in n} == {
        'direct_qcts-mean_t0153_k0-0115', 'direct_qcts-mean_t0076_k0-0057'}
    # Adding Sum24 'last' later needs the export; mocked here.
    fake = types.SimpleNamespace(
        find_export=lambda p: tmp_path / 'export', align_rows=lambda a, b: None, artifact_matches=lambda a, m: a,
        open_export=lambda p: types.SimpleNamespace(metadata=dict(measurement=dict(cache='c')),
                                                    manifest=dict(fingerprint='E1'), samples=list(range(99))))
    monkeypatch.setitem(sys.modules, 'internvl_topk_benchmark.data', fake)
    monkeypatch.setattr('internvl_analysis.cache.cache_identity', lambda receipt: 'c')
    monkeypatch.setattr(runtime, 'resolve_model', lambda root, **k: dict(identity={}, files={}))
    runtime.prepare_direct(tmp_path, sum24_queries=('last',))
    spec = read_json(root / 'direct.json')
    assert spec['sources'] == ['qcts-mean', 'sum24-last', 'sum24-mean'] and spec['export'] == 'E1'
    assert len(spec['names']) == 8
    fake.open_export = lambda p: types.SimpleNamespace(metadata=dict(measurement=dict(cache='c')),
                                                       manifest=dict(fingerprint='E2'), samples=list(range(99)))
    with pytest.raises(ValueError, match='different prompt-attention export'):
        runtime.prepare_direct(tmp_path, sum24_queries=('last',))
    # Per-version selection: only RUN_CONFIGS are requested, all stay registered.
    fake.open_export = lambda p: types.SimpleNamespace(metadata=dict(measurement=dict(cache='c')),
                                                       manifest=dict(fingerprint='E1'), samples=list(range(99)))
    runtime.prepare_direct(tmp_path, sum24_queries=('last',), run_configs=['direct_sum24-last_t0076'])
    assert read_json(root / 'requested.json')['configs'] == ['direct_sum24-last_t0076']
    assert len(runtime.direct_status(root)) == 8 and not any(done for _, done in runtime.direct_status(root))
    runtime.prepare_direct(tmp_path, sum24_queries=('last',), run_configs=[])
    assert read_json(root / 'requested.json')['configs'] == []
    with pytest.raises(ValueError, match='Unknown RUN_CONFIGS'):
        runtime.prepare_direct(tmp_path, sum24_queries=('last',), run_configs=['direct_nope'])


def test_restore_previous_copies_a_run_once_without_worker_records(tmp_path):
    from internvl_driving_pruners.runtime import restore_previous
    prev = tmp_path / 'input' / 'full'
    (prev / 'configs' / 'a').mkdir(parents=True)
    (prev / 'run.json').write_text('{}')
    (prev / 'configs' / 'a' / 'predictions.jsonl').write_text('x')
    (prev / 'worker0.json').write_text('{}')
    (prev / 'status0.json').write_text('{}')
    (prev / 'results.zip').write_text('z')
    out = tmp_path / 'working' / 'full'
    assert restore_previous(prev, out)
    assert (out / 'configs' / 'a' / 'predictions.jsonl').read_text() == 'x'
    assert not (out / 'worker0.json').exists() and not (out / 'status0.json').exists()
    assert not (out / 'results.zip').exists()
    assert not restore_previous(prev, out)  # an existing run is never overwritten
    with pytest.raises(ValueError, match='run.json'):
        restore_previous(tmp_path / 'input', tmp_path / 'other')


def test_reporting_uses_drivevqa_eval_on_the_full_split(tmp_path):
    """Pipeline rows (with extra fields) are accepted by drivevqa_eval and give its PTB metrics and ACC."""
    pytest.importorskip('pycocoevalcap')
    import shutil
    if shutil.which('java') is None:
        pytest.skip('Java needed by the PTB tokenizer')
    from drivevqa_eval.score import load_key
    from internvl_benchmark.store import atomic_json, atomic_jsonl, digest
    from internvl_driving_pruners import reporting, runtime
    key = load_key()
    preds = [dict(sample_id=k['sample_id'], eval_id=k['eval_id'], question=k['question'], reference=k['reference'],
                  prediction=k['reference'], generated_ids=[1], generated_length=1, stop_reason='eos', avg_retention=0.1,
                  kept_per_view={'0': [25] * 6}, kept_ids={'0': []}) for k in key]
    runtime._init_run(tmp_path, dict(stage='benchmark', count=len(key), batch_size=8, code=runtime.code_identity()),
                      {'inputs.jsonl': [dict(eval_id=k['eval_id']) for k in key[:1]]})
    folder = tmp_path / 'configs' / 'perfect'
    atomic_json(folder / 'config.json', dict(method='full', name='perfect'))
    atomic_jsonl(folder / 'predictions.jsonl', preds)
    atomic_json(folder / 'batches' / '000000.json', dict(seconds=1.0, selection_seconds=0.0))
    atomic_json(folder / 'complete.json', dict(predictions_sha256=digest(folder / 'predictions.jsonl')))
    atomic_json(tmp_path / 'requested.json', dict(configs=['perfect']))
    row = reporting.score_benchmark(tmp_path)[0]
    assert row['scored'] and row['ACC-overall'] == 1.0 and row['BLEU-4'] > 0.99 and row['CIDEr'] > 5


class _FakeAttention:
    pass


class _FakeAdapter:
    """Only what fuse_and_compact touches: input embeddings and model.layers[*].attention."""

    def __init__(self, layers=3, hidden=4):
        self.embed = torch.nn.Embedding(64, hidden)
        self.model = type('M', (), {})()
        self.model.layers = [type('L', (), {'attention': _FakeAttention()})() for _ in range(layers)]

    def get_input_embeddings(self):
        return self.embed


def _fake_rows(lengths, visual=2, hidden=4):
    rows = [dict(input_ids=[1] * n, image_positions=list(range(1, 1 + visual))) for n in lengths]
    return rows, [torch.zeros(visual, hidden) for _ in rows]


def test_fuse_rope_bound_covers_requested_generation():
    from internvl_benchmark.adapter import fuse_and_compact
    adapter = _FakeAdapter()
    rows, feats = _fake_rows([10, 13])
    fuse_and_compact(adapter, rows, feats, device='cpu')
    assert {layer.attention._rope_seq_len for layer in adapter.model.layers} == {13 + 512}  # default unchanged
    fuse_and_compact(adapter, rows, feats, device='cpu', rope_extra=1024)
    assert {layer.attention._rope_seq_len for layer in adapter.model.layers} == {13 + 1024}
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            fuse_and_compact(adapter, rows, feats, device='cpu', rope_extra=bad)


def test_run_batch_passes_max_new_tokens_to_rope_bound(monkeypatch):
    import internvl_benchmark.adapter as adapter_mod
    from internvl_driving_pruners import bench, engine
    seen = {}
    monkeypatch.setattr(adapter_mod, 'fuse_and_compact', lambda *a, **k: seen.update(k) or {})
    monkeypatch.setattr(engine, 'generate', lambda *a, **k: ([[2]], dict(kept={}, visual_alive=[[PER * VIEWS]], selection_seconds=0.0)))
    monkeypatch.setattr(engine, 'records', lambda tok, gen: [dict(prediction='x')])
    rows = [dict(image_positions=list(range(PER * VIEWS)))]
    bench.run_batch(None, None, rows, [None], {}, max_new_tokens=1024)
    assert seen['rope_extra'] == 1024
    bench.run_batch(None, None, rows, [None], {})
    assert seen['rope_extra'] == 512


def test_pruned_decode_past_512_tokens(tiny):
    """Regression (TPE trial 3 on Kaggle): with layers >= 1 pruned, decode positions past prompt+512 indexed
    outside the RoPE slice (CUDA: device-side assert; CPU: IndexError). generate()'s eos default is the real
    id 92542, outside the tiny vocabulary, so the row runs all 600 steps."""
    from internvl_driving_pruners import bench
    from internvl_driving_pruners.prune2drive import make_plan
    rows, feats = rows_and_features(1)
    result, _ = bench.run_batch(tiny, Tok(), rows, feats, make_plan(1, [8] * VIEWS), max_new_tokens=600)
    assert result[0]['generated_length'] == 600 and result[0]['stop_reason'] == 'length'
