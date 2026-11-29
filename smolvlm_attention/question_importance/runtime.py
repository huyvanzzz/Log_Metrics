"""Prepare native prompts and evaluate teacher-forced answer tokens."""

from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from smolvlm_attention.posprune_ablation.image_features import build_frames, encode_frame, frame_plan
from smolvlm_inference.cache import digest
from smolvlm_inference.model import load_model
from smolvlm_inference.text import CachedBatchCollator, chat_messages


@dataclass
class Example:
    ids: torch.Tensor
    embeddings: torch.Tensor
    question: torch.Tensor
    visual: torch.Tensor
    prompt_length: int
    answer_start: int | None
    tokens: list
    features: torch.Tensor


def question_prompt(processor, collator, question):
    """Find the exact question span without modifying its native tokenization."""
    def render(text):
        messages = chat_messages(text, prompt_camera_order=collator.prompt_camera_order)
        return collator._expand(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    prefix, suffix = render('\x00').split('\x00')
    return prefix + question + suffix, len(prefix), len(prefix) + len(question)


class Runtime:
    def __init__(self, checkpoint, feature_dir, *, device='cuda', image_root=None):
        self.device = torch.device(device)
        checkpoint_sha = digest(checkpoint)
        self.model = load_model(checkpoint, device=self.device)
        self.text = self.model.native.model.text_model
        self.processor = self.model.processor
        self.tokenizer = self.processor.tokenizer
        if self.model.visual_token_len != 384:
            raise ValueError('Expected 384 native visual tokens.')
        self.image_root = Path(image_root).resolve() if image_root else None
        self.identity = dict(checkpoint_sha256=checkpoint_sha, revision=self.model.model_revision,
                             visual_tokens=self.model.visual_token_len, camera_order=self.model.prompt_camera_order)
        namespace = 'pinned-hf' if self.image_root is None else self.image_root.as_posix()
        self.execution = dict(device=self.device.type, torch=str(torch.__version__), images=namespace)
        self.feature_dir = Path(feature_dir) / checkpoint_sha / sha256(namespace.encode()).hexdigest()[:16]
        self.feature_dir.mkdir(parents=True, exist_ok=True)
        self.collator = CachedBatchCollator(
            self.processor, image_seq_len=self.model.geometry['visual_tokens_per_view'],
            max_length=self.text.config.max_position_embeddings, max_new_tokens=0,
            prompt_camera_order=self.model.prompt_camera_order)

    def features(self, row):
        (key, paths), = frame_plan([row])
        file = self.feature_dir / f'{key}.npy'
        if not file.exists():
            with TemporaryDirectory(dir=self.feature_dir) as temporary:
                output = Path(temporary) / file.name
                if self.image_root is None:
                    build_frames(self.model, [(key, paths)], temporary)
                else:
                    with ExitStack() as stack:
                        images = [stack.enter_context(stack.enter_context(Image.open(self.image_root / path)).convert('RGB'))
                                  for path in paths]
                        np.save(output, encode_frame(self.model, images), allow_pickle=False)
                output.replace(file)
        return torch.from_numpy(np.load(file, allow_pickle=False))[None].to(self.device, dtype=torch.float32)

    @torch.no_grad()
    def prepare(self, row, *, with_answer):
        question = row['question']
        prompt, start, stop = question_prompt(self.processor, self.collator, question)
        prompt_ids = self.tokenizer(prompt, add_special_tokens=True)['input_ids']
        answer = row['answer'].strip() if with_answer else ''
        if with_answer and not answer:
            raise ValueError('Teacher forcing requires a nonempty ground-truth answer.')
        content = prompt + ' ' + answer if with_answer else prompt
        encoded = self.tokenizer(content, add_special_tokens=True, return_offsets_mapping=True)
        ids = encoded['input_ids']
        offsets = encoded['offset_mapping']
        question_positions = [i for i, (a, b) in enumerate(offsets) if a < stop and b > start and b > a]
        if (not question_positions or any(offsets[i][0] < start or offsets[i][1] > stop for i in question_positions)
                or ids[:len(prompt_ids)] != prompt_ids or max(question_positions) >= len(prompt_ids)):
            raise ValueError('Question or assistant boundary does not align with native prompt tokens.')
        answer_start = None
        if with_answer:
            start_char = len(prompt) + 1
            targets = [i for i, (a, b) in enumerate(offsets) if b > start_char and b > a]
            if not targets or targets != list(range(targets[0], len(ids))) or targets[0] < len(prompt_ids):
                raise ValueError('Answer boundary does not align with the native assistant turn.')
            answer_start = targets[0]
        reserved = set(self.tokenizer.all_special_ids)
        if any(ids[i] in reserved for i in question_positions) or (
                with_answer and any(token in reserved for token in ids[answer_start:])):
            raise ValueError('Question and answer must not inject prompt control tokens.')
        tokens = [dict(position=i, id=ids[i], text=question[offsets[i][0]-start:offsets[i][1]-start])
                  for i in question_positions]
        ids = torch.tensor([ids], device=self.device)
        self.model._context(ids)
        visual = (ids[0] == self.model.native.config.image_token_id).nonzero(as_tuple=True)[0]
        if len(visual) != self.model.visual_token_len:
            raise ValueError('Incorrect number of visual positions.')
        features = self.features(row)
        embeddings = self.model.native.model.inputs_merger(
            input_ids=ids, inputs_embeds=self.model.native.get_input_embeddings()(ids),
            image_hidden_states=self.model._project(features, 1))
        return Example(ids, embeddings, ids.new_tensor(question_positions), visual, len(prompt_ids),
                       answer_start, tokens, features)

    def hidden(self, embeddings, key_mask=None):
        # Always supply original positions. A masked key must never shift later positions.
        positions = torch.arange(embeddings.shape[1], device=embeddings.device)[None]
        return self.text(inputs_embeds=embeddings, attention_mask=key_mask, position_ids=positions,
                         use_cache=False, output_attentions=False, output_hidden_states=False).last_hidden_state

    def loss(self, example, embeddings=None, key_mask=None):
        start = example.answer_start
        if start is None:
            raise ValueError('Answer loss requires a teacher-forced example.')
        embeddings = example.embeddings if embeddings is None else embeddings
        hidden = self.hidden(embeddings, key_mask)
        logits = self.model.native.get_output_embeddings()(hidden[:, start-1:-1]).float()
        targets = example.ids[0, start:].expand(len(embeddings), -1)
        losses = F.cross_entropy(logits.transpose(1, 2), targets, reduction='none')
        return losses.mean(dim=-1)
