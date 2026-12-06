"""Exercise the GPU-to-CPU boundary without requiring a local CUDA device."""
import pytest
import torch


def test_batch_single_parity_moves_observed_logits_to_cpu_once():
    from internvl_topk_benchmark.preflight import batch_single_parity
    values=torch.tensor([[[1.,2.,3.]],[[3.,2.,1.]]])
    transfers=[]
    class DeviceLogits:
        def detach(self):return self
        def float(self):return self
        def cpu(self):transfers.append('cpu');return values
        def __getitem__(self,key):raise RuntimeError('Mixed GPU/CPU comparison before device normalization')
    singles={7:values[0:1].clone(),21:values[1:2].clone()}
    result=batch_single_parity(DeviceLogits(),singles,[7,21])
    assert transfers==['cpu']
    assert set(result)=={'batch_single_7','batch_single_21'}
    assert all(r['max_absolute_error']==0 for r in result.values())
    singles[21]=torch.zeros_like(singles[21])
    with pytest.raises(ValueError,match='parity'):batch_single_parity(DeviceLogits(),singles,[7,21])


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Actual CUDA device not available locally')
def test_actual_cuda_batch_against_cpu_singletons():
    from internvl_topk_benchmark.preflight import batch_single_parity
    values=torch.tensor([[[1.,2.,3.]],[[3.,2.,1.]]])
    result=batch_single_parity(values.cuda(),{0:values[0:1],1:values[1:2]},[0,1])
    assert all(r['max_absolute_error']==0 for r in result.values())
