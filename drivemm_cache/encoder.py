"""DriveMM `encode_images` (fine-tuned SigLIP minus its last layer, then mm_projector), built from the official classes.

The official loader builds the tower from google/siglip-so400m-patch14-384, deletes the last encoder layer, replaces the
head with Identity, and then overwrites every remaining parameter with the DriveMM checkpoint. Here the tower is built
from the same default SigLipVisionConfig (identical to Google's vision_config), cut the same way, and every parameter
is loaded strictly from the DriveMM shard, so no Google weights are needed and the module values are the same.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import vendored

TOWER_PREFIX = 'model.vision_tower.vision_tower.'
PROJECTOR_PREFIX = 'model.mm_projector.'


def split_state(tensors):
    """Checkpoint tensors -> (tower state dict, projector state dict). Any other key is an error."""
    tower, projector = {}, {}
    for key, value in tensors.items():
        if key.startswith(TOWER_PREFIX):
            tower[key[len(TOWER_PREFIX):]] = value
        elif key.startswith(PROJECTOR_PREFIX):
            projector[key[len(PROJECTOR_PREFIX):]] = value
        else:
            raise ValueError(f'Unexpected checkpoint tensor: {key}')
    return tower, projector


def read_vision_tensors(index_file, shard_file):
    """All vision-tower and projector tensors named by the index, read from the one shard that holds them."""
    from safetensors import safe_open
    weight_map = json.loads(Path(index_file).read_text(encoding='utf-8'))['weight_map']
    wanted = {k: f for k, f in weight_map.items() if k.startswith((TOWER_PREFIX, PROJECTOR_PREFIX))}
    shards = set(wanted.values())
    if shards != {Path(shard_file).name}:
        raise ValueError(f'Vision/projector tensors are not all in {Path(shard_file).name}: {sorted(shards)}')
    with safe_open(str(shard_file), framework='pt') as handle:
        present = set(handle.keys())
        missing = sorted(set(wanted) - present)
        if missing:
            raise ValueError(f'Shard lacks {len(missing)} indexed tensors, e.g. {missing[:3]}')
        return {k: handle.get_tensor(k) for k in sorted(wanted)}


class VisionEncoder:
    """Official SigLipImageProcessor + SigLipVisionTower.forward + mm_projector, in eval mode on one device."""

    def __init__(self, config, tensors, device='cuda', dtype=None, vision_config=None):
        import torch
        from torch import nn
        siglip, builder = vendored.load()
        self.dtype = dtype or torch.float16
        self.device = torch.device(device)
        # delay_load with a config lacking the tunable-parts flags keeps the tower unloaded (no Google download).
        tower = siglip.SigLipVisionTower(config['mm_vision_tower'], SimpleNamespace(), delay_load=True)
        # Same steps as SigLipVisionTower.load_model, minus from_pretrained (every parameter is loaded below).
        tower.vision_tower = siglip.SigLipVisionModel(vision_config or siglip.SigLipVisionConfig())
        del tower.vision_tower.vision_model.encoder.layers[-1:]
        tower.vision_tower.vision_model.head = nn.Identity()
        tower.vision_tower.requires_grad_(False)
        tower.is_loaded = True
        projector = builder.build_vision_projector(SimpleNamespace(**config))
        tower_state, projector_state = split_state(tensors)
        tower.vision_tower.load_state_dict(tower_state, strict=True)
        projector.load_state_dict(projector_state, strict=True)
        self.tower = tower.to(device=self.device, dtype=self.dtype).eval()
        self.projector = projector.to(device=self.device, dtype=self.dtype).eval()
        self.image_processor = tower.image_processor
        self.config = config

    @classmethod
    def from_files(cls, files, device='cuda'):
        config = json.loads(Path(files['config.json']).read_text(encoding='utf-8'))
        from .sources import VISION_SHARD
        tensors = read_vision_tensors(files['model.safetensors.index.json'], files[VISION_SHARD])
        return cls(config, tensors, device=device)

    def preprocess(self, images):
        """`process_images` for image_aspect_ratio='square': the processor's own preprocess on the list of PIL images."""
        return self.image_processor.preprocess(images, return_tensors='pt')['pixel_values']

    def encode(self, pixel_values):
        """`encode_images`: tower (hidden_states[-1] of the cut tower) then projector; one forward for the whole batch."""
        import torch
        with torch.inference_mode():
            pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)
            return self.projector(self.tower(pixel_values))

    def encode_frame(self, images):
        """Six PIL images of one frame (CAMERAS order) -> fp16 array [6, 729, hidden]; one forward of 6, as DriveMM does."""
        features = self.encode(self.preprocess(images))
        array = features.cpu().numpy()
        if not np.isfinite(array).all():
            raise FloatingPointError('Non-finite feature value (fp16 overflow or bad input)')
        # Computed in fp16 on GPU (stored as is); a float32 test encoder is rounded here, once.
        return array.astype(np.float16, copy=False)
