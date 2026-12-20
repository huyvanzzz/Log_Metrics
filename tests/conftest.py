"""Shared fixtures: real tokenizer files (small, downloaded once) and a tiny random InternVL checkpoint with the real layout
(vendored remote code, LoRA wrapped, shards + index), so loading/attention/cache/resume run on CPU in seconds."""
import json
import os
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest
import torch

from drivelmm_o1 import sources
from drivelmm_o1.data import CAMERAS
from drivelmm_o1.remote.configuration_internvl_chat import InternVLChatConfig
from drivelmm_o1.remote.modeling_internvl_chat import InternVLChatModel

ROOT = Path(__file__).resolve().parents[1]
META_DIR = Path(os.environ.get('DRIVELMM_O1_META_DIR', ROOT / '.cache' / 'ckpt_meta'))


@pytest.fixture(scope='session')
def meta_dir():
    if not (META_DIR / 'tokenizer.model').exists() or not (META_DIR / 'model.safetensors.index.json').exists():
        try:
            sources.download_meta(META_DIR)
        except Exception as error:  # offline
            pytest.skip(f'checkpoint metadata unavailable: {error}')
    return META_DIR


@pytest.fixture(scope='session')
def tokenizer(meta_dir):
    from drivelmm_o1.model import load_tokenizer
    return load_tokenizer(meta_dir)


TINY = dict(
    vision=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, image_size=56, patch_size=14,
                qkv_bias=True, qk_normalization=False, use_flash_attn=False, drop_path_rate=0.0,
                initializer_factor=1.0, hidden_act='gelu', layer_norm_eps=1e-6, attention_dropout=0.0, dropout=0.0),
    llm=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
             vocab_size=92553, max_position_embeddings=4096, rms_norm_eps=1e-5, bias=False, rope_theta=1000000,
             rope_scaling={'type': 'dynamic', 'factor': 2.0}, pad_token_id=2, bos_token_id=1, eos_token_id=2,
             hidden_act='silu', architectures=['InternLM2ForCausalLM'], tie_word_embeddings=False, torch_dtype='float32'),
)


def tiny_config(lora=4):
    config = InternVLChatConfig(vision_config=dict(TINY['vision']), llm_config=dict(TINY['llm']), use_backbone_lora=0, use_llm_lora=lora,
                                select_layer=-1, force_image_size=56, downsample_ratio=0.5, template='internvl2_5',
                                dynamic_image_size=True, use_thumbnail=True, ps_version='v2', min_dynamic_patch=1, max_dynamic_patch=6)
    return config


@pytest.fixture(scope='session')
def tiny_checkpoint(tmp_path_factory, meta_dir):
    """Random tiny model saved in the real layout. num_image_token = 4 per view (2x2 after the pixel shuffle)."""
    torch.manual_seed(0)
    directory = tmp_path_factory.mktemp('tiny_ckpt')
    model = InternVLChatModel(tiny_config(), use_flash_attn=False)
    for name, parameter in model.named_parameters():  # peft zero-inits lora_B: make the adapters matter
        if 'lora_B' in name:
            torch.nn.init.normal_(parameter, std=0.05)
    model.save_pretrained(directory, max_shard_size='1MB')
    for name in sources.META_FILES:
        if name in ('config.json', 'model.safetensors.index.json'):
            continue
        shutil.copy(meta_dir / name, directory / name)
    return directory


@pytest.fixture(scope='session')
def tiny_model(tiny_checkpoint):
    """The model exactly as the CLI builds it: LoRA merged once after loading (with the before/after logits probe)."""
    from drivelmm_o1.attention import Capture
    from drivelmm_o1.model import load_model
    capture = Capture(num_layers=3, image_tokens=24)
    probe = torch.randint(3, 1000, (1, 16), generator=torch.Generator().manual_seed(0))
    model = load_model(tiny_checkpoint, device='cpu', dtype=torch.float32, capture=capture, probe_ids=probe)
    return model, capture


@pytest.fixture(scope='session')
def tiny_unmerged(tiny_checkpoint):
    """Same checkpoint with the adapters kept (reference for the merge tests)."""
    from drivelmm_o1.model import load_model
    return load_model(tiny_checkpoint, device='cpu', dtype=torch.float32, merge=False)


def make_samples(root, count=4, frames=2, seed=0):
    """Samples shaped like data.load_samples() output, with real (tiny) jpg files below `root`."""
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(count):
        frame = f'scene_frame{i % frames}'
        images = [f'samples/{cam}/{frame}__{cam}.jpg' for cam in CAMERAS]
        for rel in images:
            path = Path(root) / rel
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rng.integers(0, 255, (60, 90, 3), dtype=np.uint8)).save(path, quality=90)
        qtype = (2, 1, 3, 6)[i % 4]
        samples.append(dict(id=f'{frame}_{qtype}_{i}', images=images, question=f'What is object {i}? ' + 'near the ego car ' * (i * 3) + 'Choose from A) car B) bus',
                            answer='A) car', final_answer='A) car' if qtype in (2, 3) else 'a car ahead', qtype=qtype,
                            is_mcq=qtype in (2, 3), frame=frame))
    for i, sample in enumerate(samples):  # ids must end in _<qtype>
        sample['id'] = f'{sample["frame"]}_{i}_{sample["qtype"]}'
    return samples


@pytest.fixture(autouse=True)
def _no_grad():
    with torch.no_grad():
        yield


@pytest.fixture(autouse=True)
def judge_results_in_tmp(tmp_path, monkeypatch):
    """Judge tests never write into the repo's real results/ folder."""
    from drivelmm_o1 import judge
    monkeypatch.setattr(judge, 'DEFAULT_RESULTS', tmp_path / 'judge_results')
