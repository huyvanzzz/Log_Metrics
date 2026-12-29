"""Latency of HAWK 153 and PruneSID-Dyn 153 on the DriveLMM-o1 efficiency benchmark (run through drivelmm_o1_select.efficiency).

Both choose their tokens before layer 0, inside the prefill timer; `Sel. (ms)` runs from the start of the choice to the start of layer 0.
  HAWK    : the code of the quality run (hawk.py) on the hidden states entering layer 0. All on the GPU. Not timed: the 32 head weights.
  PruneSID: mean similarity, PCA and cosine matrix on the GPU; budget of the image, suppression inside the groups and quotas on the CPU, as
            in the released code. Not timed: the scale of the budgets (one constant for the split) and the random start of the PCA (it
            depends on the number of groups only, and is the one of the quality run). The projected features are put on the GPU in `stage`.
The event pair of the timer includes the time the GPU waits for the CPU; `check_clock` confirms it on the machine of the run.
The chosen tokens are copied to the host after the prefill timer has been read and saved as <output>/<config>/tokens.jsonl.
"""
import collections
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from drivelmm_o1_efficiency import adapters
from drivelmm_o1_prune.engine import _gather, _positions

from . import hawk, prunesid
from .config import VISUAL, method_config
from .efficiency import TimedSelectionSession

SCALE, CAPACITY = 229.47906996031352, 166      # prunesid_dyn_153_stats.json of the quality run: `scale`, `tokens_max`
HAWK_WEIGHTS = Path(__file__).with_name('data') / 'hawk_weights_8b_all_layers.json'


def start_matrix(tokens, count, seed):
    """The random start torch.pca_lowrank draws on the CPU after manual_seed(seed)."""
    return torch.randn(tokens, count, generator=torch.Generator().manual_seed(seed))


def components(features, start):
    """`prunesid.components` (|V| of torch.pca_lowrank, 2 iterations) with a given start, on the device of `features`."""
    a = torch.sigmoid(features).T
    a = a - a.mean(0, keepdim=True)
    wide = a.shape[0] < a.shape[1]
    if wide:
        a = a.T
    q = torch.linalg.qr(a @ start).Q
    for _ in range(2):
        q = torch.linalg.qr(a.T @ q).Q
        q = torch.linalg.qr(a @ q).Q
    u, _, vh = torch.linalg.svd(q.T @ a, full_matrices=False)
    return (q @ u if wide else vh.T).abs()


def ranked(strength, kept):
    """Positions of a group: the kept ones in their order, then the others by strength (the order of `prunesid.select_frame`)."""
    order = np.argsort(-strength, kind='stable')
    left = np.ones(len(strength), dtype=bool)
    left[kept] = False
    return np.concatenate([np.asarray(kept, dtype=order.dtype), order[left[order]]])


def check_clock(clock, busy_ms=25.0, least_ms=20.0):
    """The time between two marks must include CPU work during which the GPU is idle."""
    for _ in range(2):                                                    # the first round only warms up
        start, end = clock.event(), clock.event()
        start.record()
        until = time.perf_counter() + busy_ms / 1000
        while time.perf_counter() < until:
            pass
        end.record()
        clock.synchronize()
        measured = start.elapsed_time(end)
    if measured < least_ms:
        raise RuntimeError(f'the timer misses CPU work: {measured:.2f} ms measured for {busy_ms} ms')
    return measured


class _ChoosingSession(TimedSelectionSession):
    """The choice is made when the prefill asks for the given tokens. `_choose()` -> ids [kept] on the device of the model."""

    def __init__(self, model, method, *, output_dir=None, **kw):
        self._chosen, self._cpu_ms = {}, None
        self._file = Path(output_dir) / method['name'] / 'tokens.jsonl' if output_dir is not None else None
        super().__init__(model, method, row_of=collections.defaultdict(int), **kw)

    def _given(self):
        self._begin_event = self._mark()
        return self._choose()[None]

    def selection_ms(self):
        value = super().selection_ms()
        record = dict(selected=self.stages['0'][0].tolist())
        if self._cpu_ms is not None:
            record['cpu_ms'] = self._cpu_ms
        self._chosen[self._rows[0]['sample_id']] = record
        return value

    def close(self):
        if self._file is not None and self._chosen:
            self._file.parent.mkdir(parents=True, exist_ok=True)
            self._file.write_text(''.join(json.dumps(dict(sample_id=k, **v)) + '\n' for k, v in self._chosen.items()), encoding='utf-8')
            self._chosen = {}
        super().close()


class HawkSession(_ChoosingSession):
    def __init__(self, model, method, *, weights, **kw):
        self.weights = weights
        super().__init__(model, method, **kw)

    def _choose(self):
        state, layer = self._source, self.model.model.layers[0]
        question = self._rows[0]['question_positions']
        text = state['hidden'][0, question[0] - 1:question[-1] + 1]                     # with the line break after </img>
        visual = _gather(state['hidden'], _positions(state['image'] >= 0))[0]
        scores = self.weights @ hawk.head_scores(hawk.project(layer, text)[0], hawk.project(layer, visual)[1])
        return scores.topk(self.method['keep']).indices.sort().values


class PruneSidSession(_ChoosingSession):
    def __init__(self, model, method, *, scale, capacity, **kw):
        super().__init__(model, dict(method, keep=capacity), **kw)                      # the buffers hold the largest budget
        device = model.get_input_embeddings().weight.device
        rows = min(self.total, model.config.hidden_size)
        self.scale, self.starts = scale, {q: start_matrix(rows, q, method['seed']).to(device) for q in range(4, max(capacity // 4, 4) + 1)}

    def stage(self, row, projected):
        prepared = super().stage(row, projected)
        return dict(prepared, features=projected[0].to(prepared['state']['hidden'].device))

    def prefill_staged(self, prepared):
        self._features = prepared['features']
        return super().prefill_staged(prepared)

    def _choose(self):
        x = self._features.float()
        similarity = prunesid.similarity_mean(x)
        budget = round(self.scale * (1 - similarity))
        self.schedule = {0: budget}
        strength, group = components(x, self.starts[max(budget // 4, 4)]).max(1)
        unit = F.normalize(x, dim=-1)
        cosine, strength, group = (unit @ unit.T).cpu().numpy(), strength.cpu().numpy(), group.cpu().numpy()
        started = time.perf_counter()
        threshold = max(budget / (len(x) / 18), 1) * similarity
        order, members, survivors = [], [], []
        for g in range(max(budget // 4, 4)):
            ids = np.flatnonzero(group == g)
            kept = prunesid.suppress(cosine[np.ix_(ids, ids)], strength[ids], threshold)
            order.append(ids[ranked(strength[ids], kept)])
            members.append(len(ids))
            survivors.append(len(kept))
        counts = prunesid.quotas(torch.tensor(members), torch.tensor(survivors), budget).tolist()
        chosen = np.sort(np.concatenate([ids[:count] for ids, count in zip(order, counts)]))
        self._cpu_ms = 1000 * (time.perf_counter() - started)
        return torch.from_numpy(chosen).to(x.device)


class HawkAdapter(adapters.MethodAdapter):
    def __init__(self, method, *, weights=HAWK_WEIGHTS, visual_tokens=VISUAL, output_dir=None):
        self.name, self.method, self.weights, self.visual_tokens, self.output_dir = method['name'], method, weights, visual_tokens, output_dir

    def build_session(self, model, *, max_prompt_length, max_new_tokens, clock):
        weights = hawk.load_weights(self.weights, model.config.num_attention_heads).to(model.get_input_embeddings().weight.device)
        return HawkSession(model, self.method, weights=weights, max_prompt_length=max_prompt_length, max_new_tokens=max_new_tokens, clock=clock,
                           visual_tokens=self.visual_tokens, output_dir=self.output_dir)


class PruneSidAdapter(adapters.MethodAdapter):
    def __init__(self, method, *, scale=SCALE, capacity=CAPACITY, visual_tokens=VISUAL, output_dir=None):
        self.name, self.method, self.scale, self.capacity = method['name'], method, scale, capacity
        self.visual_tokens, self.output_dir = visual_tokens, output_dir

    def build_session(self, model, *, max_prompt_length, max_new_tokens, clock):
        return PruneSidSession(model, self.method, scale=self.scale, capacity=self.capacity, max_prompt_length=max_prompt_length,
                               max_new_tokens=max_new_tokens, clock=clock, visual_tokens=self.visual_tokens, output_dir=self.output_dir)


def register_adapters(output_dir=None):
    for adapter in (HawkAdapter(method_config('hawk_all_153'), output_dir=output_dir),
                    PruneSidAdapter(method_config('prunesid_dyn_153'), output_dir=output_dir)):
        if adapter.name not in adapters.available():
            adapters.register(adapter)
