import ast
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def test_compact_notebook_matches_builder_and_parses():
    from scripts.build_internvl_compact_notebook import make_notebook
    saved=json.loads((ROOT/'notebooks/kaggle_internvl_compact_causal_localization.ipynb').read_text())
    assert saved==make_notebook()
    codes=[''.join(c['source']) for c in saved['cells'] if c['cell_type']=='code']
    for cell in codes:ast.parse(cell)
    allcode='\n'.join(codes)
    assert "CAUSAL_TOP_K = 64" in allcode and 'BATCH_SIZE = 8' in allcode
    assert 'PROMPT_ATTENTION_INPUT' not in allcode
    assert 'RUN_BENCHMARK' not in allcode and 'launch_stage' not in allcode
    assert allcode.index('stop_workers(RUN_CONFIG)')<allcode.index('plot_results(RUN_CONFIG')
    assert allcode.count("wait_task(RUN_CONFIG, 'causal_")==3
    assert "'internvl_compact_checks'" in codes[0]
    assert all(not c.get('outputs') for c in saved['cells'])

def test_compact_notebook_report_skips_all_worker_actions():
    from scripts.build_internvl_compact_notebook import make_notebook
    cells=[''.join(c['source']) for c in make_notebook()['cells'] if c['cell_type']=='code']
    calls=[]
    env=dict(MODE='report',RUN_TASKS=['causal_sum24','localization_16'],RUN_CONFIG='saved',
        start_workers=lambda *a:calls.append('start'),wait_ready=lambda *a:calls.append('ready'),
        run_task=lambda *a:calls.append('run'),wait_task=lambda *a:calls.append('wait'),
        stop_workers=lambda *a:calls.append('stop'),finalize_task=lambda *a:calls.append('finalize'),
        plot_task=lambda *a:calls.append('plot'))
    for code in cells[3:12]:exec(code,env)
    assert calls==['finalize','plot','finalize','plot']

