import numpy as np
import pytest
import torch
from internvl_lora.data import epoch_order,collate,make_loader

def test_epoch_order_replay():
    a=epoch_order(30,0)
    assert sorted(a)==list(range(30))
    assert a==epoch_order(30,0)
    assert a!=epoch_order(30,1)

def test_collate_right_padding_and_cpu():
    rows=[dict(sample_id=str(i),input_ids=np.arange(3+i),labels=np.arange(3+i),image_positions=np.arange(1536),projected=np.zeros((6,256,2048),dtype=np.float16)) for i in range(2)]
    batch=collate(rows)
    assert batch['input_ids'][0,-1]==2 and batch['labels'][0,-1]==-100
    assert batch['attention_mask'].tolist()==[[1,1,1,0],[1,1,1,1]]
    assert batch['projected'].shape==(2,6,256,2048)
    assert batch['projected'].dtype==torch.float16 and batch['projected'].device.type=='cpu'

def test_committed_cursor_order_independent_of_prefetch():
    loader=make_loader(list(range(30)),{},2,epoch=1,start=7,workers=0)
    assert list(loader.sampler)==epoch_order(30,1)[7:]
    assert loader.pin_memory
    with pytest.raises(ValueError):make_loader([],{},2,start=1)


def test_sampler_matches_seedable_torch_policy():
    for epoch in (0,1,12):
        generator=torch.Generator().manual_seed(42+epoch)
        expected=torch.randperm(103,generator=generator).tolist()
        assert epoch_order(103,epoch)==expected
        try:
            from accelerate.data_loader import SeedableRandomSampler
        except ImportError:
            continue
        sampler=SeedableRandomSampler(list(range(103)),data_seed=42)
        sampler.set_epoch(epoch)
        assert list(sampler)==expected

def test_worker_uses_spawn_with_bounded_prefetch():
    loader=make_loader([1,2],{},1)
    assert loader.multiprocessing_context.get_start_method()=='spawn'
    assert loader.persistent_workers and loader.prefetch_factor==2


def test_iterator_does_not_consume_training_rng():
    torch.manual_seed(1234)
    saved=torch.get_rng_state().clone()
    expected=torch.nn.functional.dropout(torch.ones(50),p=.05,training=True)
    torch.set_rng_state(saved)
    loader=make_loader([1,2],{},1,workers=0,epoch=1,start=1)
    iterator=iter(loader)
    assert torch.equal(torch.get_rng_state(),saved)
    actual=torch.nn.functional.dropout(torch.ones(50),p=.05,training=True)
    assert torch.equal(actual,expected)
    del iterator


def test_preflight_uses_two_short_distinct_lengths_and_right_padding(monkeypatch):
    from internvl_lora.data import preflight_batch
    import internvl_lora.cache
    monkeypatch.setattr(internvl_lora.cache,'open_cache',lambda _:np.zeros((4,6,1,3),dtype=np.float16))
    dataset=[dict(sample_id=str(i),input_ids=np.ones(n,dtype=np.int64),labels=np.array([-100]*(n-1)+[7]),
        image_positions=np.arange(6),feature_index=i) for i,n in enumerate([20,8,10,8])]
    batch=preflight_batch(dataset,{})
    assert batch['sample_ids']==['1','2']  # Keep native eager probe small, while genuinely testing padding.
    assert batch['attention_mask'].sum(-1).tolist()==[8,10]
    assert batch['attention_mask'][0,-2:].tolist()==[0,0]
    with pytest.raises(ValueError,match='different'):
        preflight_batch([dataset[1],dataset[3]],{})
