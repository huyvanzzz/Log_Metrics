import json

import pytest
import torch

from drivelmm_o1 import sources
from drivelmm_o1.model import load_model
from drivelmm_o1.remote.configuration_internvl_chat import InternVLChatConfig
from drivelmm_o1.remote.modeling_internvl_chat import InternVLChatModel
from tests.conftest import tiny_config


def test_real_checkpoint_layout_matches_the_model_class(meta_dir):
    """The full 8B model built on the meta device (no memory) has exactly the tensor names of the published index."""
    config = InternVLChatConfig.from_pretrained(str(meta_dir))
    from accelerate import init_empty_weights
    with init_empty_weights():
        model = InternVLChatModel(config, use_flash_attn=False)
    expected = set(json.loads((meta_dir / 'model.safetensors.index.json').read_text(encoding='utf-8'))['weight_map'])
    actual = set(model.state_dict())
    assert expected - actual == set(), sorted(expected - actual)[:5]
    assert actual - expected == set(), sorted(actual - expected)[:5]
    assert sum(p.numel() for p in model.parameters()) == 8_113_114_112
    assert model.language_model.config.attn_implementation == 'eager'
    shards = sources.vision_shards(meta_dir)
    assert shards == ['model-00001-of-00004.safetensors', 'model-00004-of-00004.safetensors']


def test_saved_lora_model_reloads_with_identical_outputs(tmp_path, tiny_checkpoint):
    torch.manual_seed(1)
    original = InternVLChatModel(tiny_config(), use_flash_attn=False).eval()
    for name, parameter in original.named_parameters():
        if 'lora_B' in name:
            torch.nn.init.normal_(parameter, std=0.05)
    original.save_pretrained(tmp_path / 'm', max_shard_size='1MB')
    for name in sources.META_FILES:
        source = tiny_checkpoint / name
        if source.exists() and name not in ('config.json', 'model.safetensors.index.json'):
            (tmp_path / 'm' / name).write_bytes(source.read_bytes())
    loaded = load_model(tmp_path / 'm', device='cpu', dtype=torch.float32, merge=False)
    ids = torch.randint(3, 1000, (1, 12))
    reference = original.language_model(input_ids=ids, use_cache=False).logits
    assert torch.allclose(loaded.language_model(input_ids=ids, use_cache=False).logits, reference, atol=1e-4)
    # the adapters are really unmerged and really used
    names = [n for n, _ in loaded.named_parameters()]
    assert any('lora_A.default.weight' in n for n in names) and any('base_layer.weight' in n for n in names)


def test_incomplete_checkpoint_is_an_error(tmp_path, tiny_checkpoint):
    import shutil
    shutil.copytree(tiny_checkpoint, tmp_path / 'broken')
    index = json.loads((tmp_path / 'broken' / 'model.safetensors.index.json').read_text())
    victim = next(k for k in index['weight_map'] if k.startswith('mlp1.'))
    shard = index['weight_map'].pop(victim)
    (tmp_path / 'broken' / 'model.safetensors.index.json').write_text(json.dumps(index))
    with pytest.raises(Exception):
        load_model(tmp_path / 'broken', device='cpu', dtype=torch.float32, merge=False)
