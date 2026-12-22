"""One session for base, MVPruner and FastV on the native InternLM2 blocks.

``PruningSession`` (internvl_online_pruning, used read-only) owns the physical masks, per-layer KV views and
original RoPE positions, and only accepts the ``mvpruner``/``v2drop`` kinds. This subclass keeps all of that and
replaces the prefill loop so that
  * ``base`` runs every layer with every visual token,
  * ``mvpruner`` selects with DRA+CCTS before the first stage and with IRA+ITS from the attention of the layer
    before the second stage (``question_attention`` over the question tokens),
  * ``fastv`` selects the top-k visual tokens by the last prompt token's attention at ``attention_layer``.
"""
import torch
from transformers import GenerationConfig
from internvl_online_pruning.engine import PruningSession, _bias, _compact, _gather, _positions, _queries
from . import config
from .config import FAMILIES, method_config
from .selection import fastv_indices, stage1_indices, stage2_indices


def validate_method(method):
    family, stages = method.get('family'), method.get('stages')
    if family not in FAMILIES:
        raise ValueError(f'Unknown family {family!r}; expected one of {FAMILIES}')
    if not isinstance(stages, list) or [s['before'] for s in stages] != sorted({s['before'] for s in stages}):
        raise ValueError('Stages need strictly increasing layer indices')
    layer = method.get('attention_layer')
    if family == 'base':
        if stages or layer is not None:
            raise ValueError('base has no stages and no attention layer')
    elif family == 'mvpruner':
        if len(stages) != 2 or stages[0]['before'] != 0 or layer != stages[1]['before'] - 1:
            raise ValueError('mvpruner needs stages at layer 0 and layer b with attention_layer b-1')
    elif len(stages) != 1 or stages[0]['before'] < 1 or layer != stages[0]['before'] - 1:
        raise ValueError('fastv needs one stage at layer b >= 1 with attention_layer b-1')


class BaselinePruningSession(PruningSession):
    def __init__(self, model, method, *, batch_capacity, max_prompt_length, max_new_tokens=512):
        if isinstance(method, str):
            method = method_config(method)
        validate_method(method)
        # The parent keys its KV capacities on the stage schedule and its mode on ``name``.
        super().__init__(model, dict(method, name=method['family']), batch_capacity=batch_capacity,
                         max_prompt_length=max_prompt_length, max_new_tokens=max_new_tokens)
        self.method, self.family = method, method['family']
        self._last_query = None

    def _input(self, rows, projected):
        state, fused = super()._input(rows, projected)
        if self.family == 'fastv':
            self._last_query = self._last_query_mask(rows, state)
        return state, fused

    @staticmethod
    def _last_query_mask(rows, state):
        """True only at the last prompt token of every row (left padding is accounted for)."""
        valid, image = state['valid'], state['image']
        b, t = valid.shape
        mask = torch.zeros_like(valid)
        for i, row in enumerate(rows):
            if 'query_position' not in row:
                raise ValueError('FastV needs query_position in every row')
            length, query = len(row['input_ids']), row['query_position']
            if type(query) is not int or query != length - 1:
                raise ValueError(f'Invalid last-query position {query!r}; expected {length - 1}')
            position = query + t - length
            if not 0 <= position < t or not bool(valid[i, position]) or int(image[i, position]) >= 0:
                raise ValueError('Invalid last-query position: padded or visual token')
            mask[i, position] = True
        if not bool((mask.sum(1) == 1).all()):
            raise ValueError('Exactly one last-query token per row is required')
        return mask

    def _last_query_for(self, state):
        """The prompt-width mask, zero-extended over generated tokens when recomputing uncached."""
        mask, width = self._last_query, state['valid'].shape[1]
        if mask.shape[1] > width:
            raise ValueError('Last-query mask is wider than the sequence')
        return torch.cat((mask, mask.new_zeros(mask.shape[0], width - mask.shape[1])), 1)

    def _run_prefill(self, state, *, use_cache, frozen_stages=None, disable_pruning=False, record=True):
        stages, counts, past, biases = {}, [], [], {}
        schedule = {} if disable_pruning else self.schedule
        ranked = bool(schedule) and self.family in ('mvpruner', 'fastv')
        self._attention_layer = self.method['attention_layer'] if ranked else -1
        self._bad_logits = torch.zeros((), dtype=torch.bool, device=state['hidden'].device)
        first, count = (min(schedule) if schedule else None), self.total
        try:
            for i, layer in enumerate(self.model.model.layers):
                if i in schedule:
                    keep = schedule[i]
                    if frozen_stages is not None:
                        selected = frozen_stages[str(i)].to(state['hidden'].device)
                    else:
                        visual = _positions(state['image'] >= 0)
                        if self.family == 'mvpruner' and i == first:
                            question, valid, _ = _queries(state['question'])
                            selected, _, _ = stage1_indices(_gather(state['hidden'], visual),
                                                            _gather(state['hidden'], question), valid, keep=keep)
                        else:
                            original = _gather(state['image'], visual)
                            if self.family == 'mvpruner':
                                local, _, _ = stage2_indices(self._ranking, _gather(state['camera'], visual), keep=keep)
                            else:
                                local = fastv_indices(self._ranking, keep)
                            selected = original.gather(1, local)
                    stages[str(i)] = selected
                    state, count = _compact(state, selected, self.total), keep
                counts.append(count)
                if count not in biases:
                    biases[count] = _bias(state['valid'], state['hidden'].dtype)
                    if use_cache:
                        b, t = state['valid'].shape
                        mask = state['hidden'].new_zeros((self.batch_capacity, 1, 1, ((self.cache.capacities[i] + 7) // 8) * 8))
                        mask[:b, 0, 0, :t].masked_fill_(~state['valid'], torch.finfo(mask.dtype).min)
                        self._groups[count] = dict(bias=mask, prefix=t, batch=b)
                capture = ranked and frozen_stages is None
                seen = state
                if capture and self.family == 'fastv' and i == self._attention_layer:
                    seen = dict(state, question=self._last_query_for(state))
                self._context = dict(state=seen, capture=capture)
                output = layer(state['hidden'], attention_mask=biases[count], position_ids=state['pos'],
                               use_cache=use_cache)
                state = dict(state, hidden=output[0])
                if use_cache:
                    past.append(self.cache.adopt(i, output[-1]))
            logits = self._head(state['hidden'])
        finally:
            self._context = None
        if record:
            self.stages, self.layer_counts = stages, counts
        return logits, tuple(past)

    @torch.inference_mode()
    def attention_diagnostics(self):
        """(chunked, full-matrix) attention pairs from the selection layer of the last single-row probe."""
        if self.family not in ('mvpruner', 'fastv'):
            return []
        if self._probe is None:
            raise ValueError('Run a single-row short probe first')
        self._pairs, self._oracle = [], True
        try:
            self.prefill(*self._probe)
        finally:
            self._oracle = False
        return self._pairs


@torch.inference_mode()
def generate_batch(model, tokenizer, rows, projected, method, *, session=None, max_new_tokens=512, force_steps=False):
    """Greedy natural-EOS generation. Records carry the scoring fields and the selected token IDs, never a quota."""
    own = session is None
    if isinstance(method, str):
        method = method_config(method)
    if own:
        session = BaselinePruningSession(model, method, batch_capacity=len(rows),
                                         max_prompt_length=max(len(r['input_ids']) for r in rows),
                                         max_new_tokens=max_new_tokens)
    if max_new_tokens > session.max_new_tokens:
        raise ValueError('Generation exceeds KV capacity')
    state, fused = session._input(rows, projected)
    session._source, session.original_lengths = state, fused['original_lengths']
    session.prompt_width, session._disable_pruning = fused['input_ids'].shape[1], False
    if len(rows) == 1:
        session._probe = (rows, projected)
    policy = dict(config.GENERATION, max_new_tokens=max_new_tokens)
    if force_steps:
        policy['min_new_tokens'] = max_new_tokens
    try:
        result = model.generate(input_ids=fused['input_ids'], inputs_embeds=fused['inputs_embeds'],
                                attention_mask=fused['attention_mask'],
                                generation_config=GenerationConfig(**policy))[:, session.prompt_width:].cpu().tolist()
        if bool(session._bad_logits):
            raise ValueError('Nonfinite generation logits')
        stages = {key: value.cpu().tolist() for key, value in session.stages.items()}
        per_camera, records = session.total // 6, []
        for row, ids in enumerate(result):
            stopped = policy['eos_token_id'] in ids
            if stopped:
                ids = ids[:ids.index(policy['eos_token_id']) + 1]
            info = [dict(before=int(key), keep=len(value[row]), indices=value[row],
                         camera_counts=[sum(v // per_camera == c for v in value[row]) for c in range(6)])
                    for key, value in stages.items()]
            records.append(dict(prediction=tokenizer.decode(ids, skip_special_tokens=True), generated_ids=ids,
                                generated_length=len(ids), stop_reason='eos' if stopped else 'length', stages=info))
        return records
    finally:
        session._context = session._source = None
        if own:
            session.close()
