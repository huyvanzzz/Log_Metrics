import ast
import json
import os
from pathlib import Path
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_sum24_notebook_is_reproducible_and_parseable():
    from scripts.build_internvl_sum24_notebook import make_notebook
    notebook = make_notebook()
    assert notebook == json.loads((ROOT/'notebooks/kaggle_internvl_sum24_checks.ipynb').read_text(encoding='utf-8'))
    codes = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
    assert len(codes) == 16
    for cell in codes:
        ast.parse(''.join(cell['source']))
        assert cell['outputs'] == [] and cell['execution_count'] is None
    sources = [''.join(cell['source']) for cell in codes]
    assert "'internvl_sum24'" in sources[0]
    assert "'internvl_topk_benchmark'" in sources[0]
    assert 'internvl_sum24/requirements.txt' in sources[0]
    assert 'CUDA_PACKAGES' in sources[0] and 'openjdk-17-jre-headless' in sources[0]
    assert 'TOP_K = 64' in sources[1]
    assert 'CAUSAL_TOP_K = 64' in sources[1]
    assert 'causal_top_k=CAUSAL_TOP_K' in sources[3]
    assert 'RUN_BENCHMARK = True' in sources[1]
    assert 'RUN_CAUSAL = False' in sources[1]
    assert 'RUN_LOCALIZATION = False' in sources[1]
    assert 'internvl_sum24_mean_query_outputs' in sources[1]
    assert 'prepare_prompt(PROMPT_ATTENTION_INPUT' in sources[2]
    combined = '\n'.join(sources)
    assert combined.index("report_benchmark(RUN_CONFIG)") < combined.index("prepare_stage('probing'")
    assert 'ADAPTER_REPO' in combined
    assert 'launch_workers' in combined and 'wait_workers' in combined


@pytest.mark.parametrize('flags, expected', [
    ((True, True, True), ('benchmark', 'causal', 'localization')),
    ((True, False, False), ('benchmark',)),
    ((False, True, False), ('causal',)),
    ((False, False, True), ('localization',)),
])
@pytest.mark.parametrize('mode', ['auto', 'report'])
def test_notebook_task_flags_and_order(monkeypatch, tmp_path, flags, expected, mode):
    from scripts.build_internvl_sum24_notebook import make_notebook
    calls = []
    prepared_kwargs = []
    stages = types.ModuleType('internvl_sum24.stages')
    stages.resolve_mode = lambda output, requested, tasks, **kwargs: mode
    def prepare(stage, output, **kwargs):
        calls.append(('prepare', stage, kwargs.get('tasks')))
        prepared_kwargs.append(kwargs)
        return output/'run.json'
    stages.prepare_stage = prepare
    stages.launch_stage = lambda path, stage, **kw: calls.append(('launch', stage, kw.get('tasks')))
    stages.wait_stage = lambda path, stage: calls.append(('wait', stage))
    reporting = types.ModuleType('internvl_sum24.stage_reporting')
    reporting.finalize_stage = lambda path, stage, **kw: calls.append(('finalize', stage, kw.get('tasks')))
    def report(path):
        calls.append(('score', 'benchmark'))
        return {'results': []}
    reporting.report_benchmark = report
    reporting.plot_stage = lambda path, stage, **kw: calls.append(('plot', stage))
    reporting.bundle_results = lambda path, tasks: calls.append(('zip', tasks)) or tmp_path/'result.zip'
    data = types.ModuleType('internvl_sum24.data')
    data.prepare_prompt = lambda *a, **kw: calls.append(('reduce',))
    pandas = types.ModuleType('pandas'); pandas.DataFrame = lambda value: value
    displaymod = types.ModuleType('IPython.display')
    displaymod.FileLink = str; displaymod.display = lambda *args: None
    for name, module in [('internvl_sum24.stages', stages),
                         ('internvl_sum24.stage_reporting', reporting),
                         ('internvl_sum24.data', data), ('pandas', pandas),
                         ('IPython.display', displaymod)]:
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv('HF_TOKEN', 'test-token-not-printed')
    namespace = {'Path': Path, 'os': os, 'SOURCE_IDENTITY': {}, 'display': lambda *args: None}
    cells = [c for c in make_notebook()['cells'] if c['cell_type'] == 'code']
    for index, cell in enumerate(cells[1:], 1):
        source = ''.join(cell['source'])
        if index == 1:
            source = source.replace('TOP_K = 64', 'TOP_K = 17').replace('CAUSAL_TOP_K = 17', 'CAUSAL_TOP_K = 9')
            source = source.replace("PROMPT_QUERY_MODE = 'mean_nonvisual'", "PROMPT_QUERY_MODE = 'last'")
            for name, flag in zip(('RUN_BENCHMARK','RUN_CAUSAL','RUN_LOCALIZATION'), flags):
                source = source.replace(name+' = True', name+' = '+str(flag)).replace(name+' = False', name+' = '+str(flag))
            source = source.replace("Path('/kaggle/working/internvl_sum24_mean_query_outputs')", 'Path('+repr(str(tmp_path))+')')
        exec(compile(source, f'cell{index+1}', 'exec'), namespace)
    assert namespace['TASKS'] == expected
    assert ('zip', expected) in calls
    if mode == 'report':
        assert not any(c[0] in ('prepare','launch','wait','reduce') for c in calls)
    else:
        assert calls[0] == ('reduce',)
        assert all(kwargs['top_k'] == 17 and kwargs['causal_top_k'] == 9 for kwargs in prepared_kwargs)
        prepared = [c for c in calls if c[0] == 'prepare']
        assert [c[1] for c in prepared] == (['benchmark'] if flags[0] else []) + (['probing'] if any(flags[1:]) else [])
        if flags[0] and any(flags[1:]):
            assert calls.index(('score','benchmark')) < next(i for i,c in enumerate(calls) if c[:2] == ('prepare','probing'))
    assert ('plot','causal') in calls if flags[1] else ('plot','causal') not in calls
    assert ('plot','localization') in calls if flags[2] else ('plot','localization') not in calls
