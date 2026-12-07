from pathlib import Path
import os
import sys
import types
from scripts.build_internvl_sum24_notebook import make_notebook


def codes():
    return [''.join(c['source']) for c in make_notebook()['cells'] if c['cell_type']=='code']


def test_mean_query_notebook_defaults_benchmark_only():
    config=codes()[1]
    assert "PROMPT_QUERY_MODE = 'mean_nonvisual'" in config
    assert 'RUN_BENCHMARK = True' in config
    assert 'RUN_CAUSAL = False' in config
    assert 'RUN_LOCALIZATION = False' in config
    assert 'internvl_sum24_mean_query_outputs' in config
    assert 'internvl_prompt_mean' in codes()[0]


def test_mean_query_cell_calls_measurement_in_order(monkeypatch,tmp_path):
    calls=[]
    runtime=types.ModuleType('internvl_prompt_mean.runtime')
    for name in ('prepare_prompt','launch_workers','wait_workers','finalize_prompt'):
        def invoke(*args,_name=name,**kwargs):
            calls.append((_name,args,kwargs))
            return tmp_path/'measurement.json' if _name=='prepare_prompt' else tmp_path/'prompt'
        setattr(runtime,name,invoke)
    runtime.execution_paths=lambda path:dict(merged_model_input='merged',projected_cache_input='cache',prepared_input='prepared')
    monkeypatch.setitem(sys.modules,'internvl_prompt_mean.runtime',runtime)
    env=dict(os=os,MODE='measure',RUN_MODE='auto',PROMPT_QUERY_MODE='mean_nonvisual',OUTPUT=tmp_path,
             ADAPTER_REPO='a/b',ADAPTER_REVISION='main',MERGED_MODEL_INPUT='',PROJECTED_CACHE_INPUT='cache',
             BASE_INPUT='',PREPARED_INPUT='',BATCH_SIZE=8,SOURCE_IDENTITY={})
    exec(codes()[2],env)
    assert [r[0] for r in calls]==['prepare_prompt','launch_workers','wait_workers','finalize_prompt']
    assert calls[0][2]['mode']=='auto'
    assert calls[0][2]['batch_size']==8
    calls.clear();env['MODE']='report';exec(codes()[2],env)
    assert not calls


def test_last_query_mode_keeps_original_cpu_reduction(monkeypatch,tmp_path):
    calls=[]
    module=types.ModuleType('internvl_sum24.data')
    module.prepare_prompt=lambda *args,**kwargs:calls.append((args,kwargs))
    monkeypatch.setitem(sys.modules,'internvl_sum24.data',module)
    exec(codes()[2],dict(os=os,MODE='measure',RUN_MODE='auto',PROMPT_QUERY_MODE='last',
                        OUTPUT=tmp_path,PROMPT_ATTENTION_INPUT='export'))
    assert calls[0][0]==('export',tmp_path/'prompt')


def test_mean_mode_rejects_probing_before_stage_resolution(monkeypatch,tmp_path):
    import pytest
    source=codes()[1].replace('RUN_CAUSAL = False','RUN_CAUSAL = True')
    with pytest.raises(ValueError,match='benchmark only'):
        exec(source,dict(Path=Path))


def test_mean_config_has_adapter_or_merged_inputs():
    source=codes()[1]
    assert "ADAPTER_REPO = ''" in source
    assert "ADAPTER_REVISION = ''" in source
    assert "MERGED_MODEL_INPUT = ''" in source
    assert "PROMPT_ATTENTION_INPUT = ''" in source


def test_mean_mode_skips_prompt_figures():
    calls=[]
    namespace=dict(PROMPT_QUERY_MODE='mean_nonvisual',RUN_CONFIG='run',
                   plot_stage=lambda *args:calls.append(args))
    exec(codes()[14],namespace)
    assert not calls
    namespace['PROMPT_QUERY_MODE']='last'
    exec(codes()[14],namespace)
    assert calls==[('run','prompt')]
