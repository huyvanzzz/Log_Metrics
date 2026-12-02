import ast
import json
from pathlib import Path


def test_combined_notebook_settings_flow():
    from scripts.build_combined_topk_notebook import make_notebook
    nb = make_notebook()
    cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    for cell in cells:
        ast.parse(cell)
    assert len(cells) == 10
    assert 'EXPERIMENT_CONFIG' in cells[0]
    assert 'SETTINGS = load_settings(EXPERIMENT_CONFIG)' in cells[0]
    assert cells[0].index('sync_source(SOURCE_REPOSITORY') < cells[0].index('SETTINGS = load_settings')
    assert 'settings=SETTINGS' in cells[0]
    assert "SETTINGS['top_k']" in cells[0]
    for index in (2, 8, 9):
        assert 'settings=SETTINGS' in cells[index]
    assert 'LAYER_IDS =' not in '\n'.join(cells)
    assert 'ATTENTION_INPUT' not in '\n'.join(cells)
    assert 'BATCH_SIZE = 64' in cells[1]
    assert 'worker_assignment' in cells[0]


def test_combined_notebook_generated_file_matches():
    from scripts.build_combined_topk_notebook import make_notebook
    path = Path('notebooks/kaggle_smolvlm_combined_attention_topk_benchmark.ipynb')
    assert json.loads(path.read_text(encoding='utf-8')) == make_notebook()

def test_combined_archive_includes_run_logs_and_selection_config(tmp_path):
    import json
    import zipfile
    from test_combined_topk_benchmark import _complete_fixture
    from smolvlm_combined_topk.benchmark import score_results, bundle_results
    from smolvlm_topk_benchmark.scoring import METRICS
    from smolvlm_attention.sample_store import atomic_json
    bench, export = _complete_fixture(tmp_path)
    identity = dict(pycocoevalcap_version='1.2', java_version='test', meteor_jar_sha256='jar',
        scorer_sources={'x': {'sha256': 'x'}}, tokenization='direct', meteor_sanitization='minimal')
    def scorer(output, **kwargs):
        value = dict(scoring_identity=identity, metrics={m: .5 for m in METRICS},
                     diagnostics={'empty_prediction_count': 0}) if kwargs else identity
        atomic_json(output, value)
        return value
    score_results(bench, scorer_command=scorer)
    logs = tmp_path/'logs'
    logs.mkdir(exist_ok=True)
    (logs/'attention_gpu_0.log').write_text('done')
    (logs/'benchmark_gpu_0.status.json').write_text('{}')
    (logs/'attention_gpu_0.pid.json').write_text('{}')
    (logs/'launch.lock').write_text('')
    (tmp_path/'metric_setup_preflight.json').write_text('{}')
    archive = bundle_results(bench, export)
    with zipfile.ZipFile(archive) as zipped:
        names = set(zipped.namelist())
        assert 'combined_run.json' in names
        assert 'logs/attention_gpu_0.log' in names
        assert 'logs/benchmark_gpu_0.status.json' in names
        assert 'metric_setup_preflight.json' in names
        assert 'benchmark/configs/layer_10/selection.json' in names
        assert 'benchmark/configs/layer_10/selection.npy' in names
        assert 'benchmark/configs/layer_10/prompt_positions.npy' in names
        assert not any(n.endswith('.pid.json') or n.endswith('.lock') for n in names)
        manifest = json.loads(zipped.read('bundle_manifest.json'))
        assert 'logs/attention_gpu_0.log' in manifest['sha256']
