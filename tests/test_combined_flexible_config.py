import pytest
from smolvlm_combined_topk import config

@pytest.mark.parametrize('k',[1,16,32,384])
def test_settings_and_schedule(k):
    value=config.validate_settings({'top_k':k,'layer_indices':[9,10,11,15,16,17,21,22,23,27]})
    run={'settings':value,'identity':{'layer_ids':value['layer_indices']}}
    assert config.run_k(run)==k
    assert config.run_layers(run)==tuple(value['layer_indices'])
    assert config.worker_configs(0,run)==('layer_09','layer_10','layer_11','layer_15','layer_16')
    assert config.worker_configs(1,run)==('layer_17','layer_21','layer_22','layer_23','layer_27')

@pytest.mark.parametrize('k',[True,1.0,0,-1,385])
def test_invalid_k(k):
    with pytest.raises(ValueError):config.validate_settings({'top_k':k,'layer_indices':[22]})

@pytest.mark.parametrize('layers',[[],[2,2],[True],[1.0],[-1],[30]])
def test_invalid_layers(layers):
    with pytest.raises(ValueError):config.validate_settings({'top_k':16,'layer_indices':layers})

def test_one_layer():
    run={'settings':config.validate_settings({'top_k':16,'layer_indices':[22]})}
    assert config.active_workers(run)==(0,)
    assert config.worker_configs(1,run)==()

def test_run_settings_disagreement():
    value=config.validate_settings({'top_k':16,'layer_indices':[22]})
    with pytest.raises(ValueError):config.run_settings({'settings':value,'identity':{'settings':dict(value,top_k=32)}})
