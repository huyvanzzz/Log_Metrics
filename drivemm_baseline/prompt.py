"""The prompt the MVPruner / Prune2Drive inference scripts build for DriveLM, as token ids, without the two marker tokens.

Their scripts do `multi_prompt + "<image>" + question[8:] + "<image>"` (the question in their JSON starts with the 8
characters "<image>\\n"), tokenize it with the official `preprocess_llama3`, and strip the last two image tokens inside
`prepare_inputs_labels_for_multimodal` (they only mark where the question starts and ends, for their pruning). The
questions of our `test.jsonl` are plain text, so nothing is cut: `multi_prompt + "<image>" + question + "<image>"`.
The model then receives exactly the six image slots and the same tokens as in those scripts.
"""
import importlib.util
from pathlib import Path
import types

from .sources import OFFICIAL_COMMIT, OFFICIAL_TRAIN_SHA256

IMAGE_TOKEN_INDEX = -200
IGNORE_INDEX = -100
MULTI_PROMPT = (
    '1: <image> 2: <image> 3: <image> 4: <image> 5: <image> 6: <image>. '
    'These six images are the front view, front left view, front right view, '
    'back view, back left view and back right view of the ego vehicle.'
)


def official_train_path():
    spec = importlib.util.find_spec('llava')  # top-level lookup only; the heavy package is not imported
    if spec is None or not spec.submodule_search_locations:
        raise ImportError(f'Install the official DriveMM package (RoboTron-Drive @ {OFFICIAL_COMMIT}) first')
    path = Path(list(spec.submodule_search_locations)[0]) / 'train' / 'train.py'
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def load_preprocess_llama3():
    """`preprocess_llama3` of the official llava/train/train.py (that module imports deepspeed, so only the function runs).

    The function deep-copies the tokenizer on every call; here the copy is the tokenizer itself, which already has the
    `<image>` token (see `prepare_tokenizer`), so adding it again is a no-op and the result is unchanged.
    """
    import torch
    import transformers
    from typing import Dict
    path = official_train_path()
    data = path.read_bytes().replace(b'\r\n', b'\n')
    import hashlib
    if hashlib.sha256(data).hexdigest() != OFFICIAL_TRAIN_SHA256:
        raise ValueError(f'{path} is not llava/train/train.py of RoboTron-Drive @ {OFFICIAL_COMMIT}')
    source = data.decode('utf-8')
    start = source.index('def preprocess_llama3(')
    end = source.find('\ndef ', start + 10)
    namespace = dict(torch=torch, transformers=transformers, Dict=Dict, IGNORE_INDEX=IGNORE_INDEX,
                     IMAGE_TOKEN_INDEX=IMAGE_TOKEN_INDEX, copy=types.SimpleNamespace(deepcopy=lambda value: value))
    exec(compile(source[start:end if end > 0 else None], str(path), 'exec'), namespace)
    return namespace['preprocess_llama3']


def prepare_tokenizer(model_dir):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=False)
    tokenizer.add_tokens(['<image>'], special_tokens=True)
    return tokenizer


def strip_markers(ids):
    """Remove the last two image tokens (the question markers), as `find_special_indices` does."""
    positions = [i for i, token in enumerate(ids) if token == IMAGE_TOKEN_INDEX]
    if len(positions) != 8:
        raise ValueError(f'Expected 8 image tokens before stripping, found {len(positions)}')
    drop = set(positions[-2:])
    return [token for i, token in enumerate(ids) if i not in drop]


def build_input_ids(question, tokenizer, preprocess, *, with_span=False):
    text = MULTI_PROMPT + '<image>' + question + '<image>'
    sources = [[{'from': 'human', 'value': text}, {'from': 'gpt', 'value': ''}]]
    ids = preprocess(sources, tokenizer, has_image=True)['input_ids'][:, :-1][0].tolist()
    if with_span:
        start, end = [i for i, token in enumerate(ids) if token == IMAGE_TOKEN_INDEX][-2:]
        if end <= start + 1:
            raise ValueError('Empty question between image markers')
    ids = strip_markers(ids)
    if sum(token == IMAGE_TOKEN_INDEX for token in ids) != 6:
        raise ValueError('Prompt does not contain exactly six image tokens')
    # After removing the two markers, the first question token takes the first marker's index.
    return (ids, [start, end - 1]) if with_span else ids
