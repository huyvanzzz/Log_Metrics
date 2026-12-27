"""Locate the question and the four visual spans without changing the baseline prompt."""
from dataclasses import dataclass

import torch

from drivemm_baseline.prompt import IMAGE_TOKEN_INDEX
from maplm_drivemm.__main__ import input_ids
from maplm_drivemm.prompt_study import PREFIX

from . import PATCHES, VIEWS


@dataclass(frozen=True)
class Prompt:
    ids: list[int]
    question: list[int]  # indices before multimodal expansion


def tokenize(text, tokenizer, preprocess):
    ids = input_ids(text, VIEWS, tokenizer, preprocess)
    # Use offsets in the actual suffix, including line breaks merged with punctuation.
    # Inserting marker tokens could change the official Llama tokenization.
    suffix = text.rsplit('<image>', 1)[1]
    if not text.startswith(PREFIX):
        raise ValueError('MVPruner expects the P1 four-image prefix')
    start = len(PREFIX.rsplit('<image>', 1)[1])
    end = len(suffix)
    encoded = tokenizer(suffix, add_special_tokens=False, return_offsets_mapping=True)
    offset = len(ids) - ids[::-1].index(IMAGE_TOKEN_INDEX)
    if ids[offset:offset + len(encoded.input_ids)] != encoded.input_ids:
        raise ValueError('Question tokens do not match the official DriveMM prompt')
    question = [offset + i for i, (left, right) in enumerate(encoded.offset_mapping)
                if right > start and left < end and right > left]
    if not question:
        raise ValueError('Missing question and choices')
    return Prompt(ids, question)


@dataclass
class State:
    hidden: torch.Tensor
    valid: torch.Tensor
    pos: torch.Tensor
    image: torch.Tensor
    question: torch.Tensor

    def compact(self, keep_patches):
        # -1 denotes non-patches, including the image_newline of each view.
        keep = self.valid & ((self.image < 0) | keep_patches)
        counts = keep.sum(1)
        width = int(counts.max())
        valid = torch.arange(width, device=keep.device)[None] >= width - counts[:, None]
        ix = torch.zeros_like(valid, dtype=torch.long)
        ix[valid] = keep.nonzero()[:, 1]
        hidden = self.hidden.gather(1, ix[..., None].expand(-1, -1, self.hidden.size(-1)))
        return State(hidden.masked_fill(~valid[..., None], 0), valid,
                     self.pos.gather(1, ix).masked_fill(~valid, 0),
                     self.image.gather(1, ix).masked_fill(~valid, -1),
                     self.question.gather(1, ix) & valid)


def rows(mask):
    lengths = mask.sum(1)
    valid = torch.arange(int(lengths.max()), device=mask.device)[None] < lengths[:, None]
    ix = torch.zeros_like(valid, dtype=torch.long)
    ix[valid] = mask.nonzero()[:, 1]
    return ix, valid


def layout(prompts, hidden, valid, patches=PATCHES):
    """Map the unpadded ids onto the official left-padded embedding sequence."""
    device = hidden.device
    image = torch.full(valid.shape, -1, dtype=torch.long)
    question = torch.zeros_like(image, dtype=torch.bool)
    for i, prompt in enumerate(prompts):
        markers = [j for j, token in enumerate(prompt.ids) if token == IMAGE_TOKEN_INDEX]
        pad = valid.size(1) - len(prompt.ids) - VIEWS * patches
        if len(markers) != VIEWS or pad < 0 or min(prompt.question) <= markers[-1] or max(prompt.question) >= len(prompt.ids):
            raise ValueError('Expected four image slots followed by the MAPLM question')
        for view, marker in enumerate(markers):
            start = pad + marker + view * patches
            image[i, start:start + patches] = torch.arange(view * patches, (view + 1) * patches)
        question[i, torch.tensor(prompt.question) + pad + VIEWS * patches] = True
        if not (valid[i, pad:].all() and not valid[i, :pad].any()):
            raise ValueError('Unexpected DriveMM left padding, patch count or truncation')
    positions = (valid.long().cumsum(1) - 1).clamp_min(0)
    return State(hidden, valid.bool(), positions, image.to(device), question.to(device))


def fuse(model, prompts, features):
    """Use the same official multimodal preparation as DriveMM.generate on projected images."""
    width = max(len(row.ids) for row in prompts)
    ids = torch.full((len(prompts), width), 128004, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(prompts):
        ids[i, -len(row.ids):] = torch.tensor(row.ids)
        mask[i, -len(row.ids):] = 1
    images = list(features.unbind(0)) * len(prompts)
    _, _, valid, _, hidden, _ = model.prepare_inputs_labels_for_multimodal(
        ids.to(features.device), None, mask.to(features.device), None, None, images,
        modalities=['image'] * len(prompts), image_sizes=None)
    return layout(prompts, hidden, valid, features.size(1))
