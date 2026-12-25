"""Timed Prune2Drive session and its adapter for internvl_efficiency.

Layer 0 runs on every token; before layer CUT_LAYER, T-FPS picks the tokens of every camera from the hidden states
entering that layer and the rest are removed. Kept tokens keep their order and RoPE positions; decoding uses the full
KV cache of layer 0 and the pruned one of the later layers. KV cache, attention, compaction, masks and decoding are
those of TimedBaselineSession (read-only parent).
"""
import torch

from internvl_efficiency import adapters
from internvl_online_pruning.engine import LayerBuffers, _bias, _compact, _gather, _positions

from .config import CUT_LAYER, KEEP, NAME, view_counts
from .tfps import select_views


class Prune2DriveSession(adapters.TimedBaselineSession):
    def __init__(self, model, *, max_prompt_length, max_new_tokens, clock):
        super().__init__(model, 'base', max_prompt_length=max_prompt_length, max_new_tokens=max_new_tokens,
                         clock=clock)
        self.method, self.family = dict(name=NAME, family='tfps'), 'tfps'
        self.schedule, self.views = {CUT_LAYER: KEEP}, view_counts()
        count, capacities = self.total, []
        for i in range(len(self.model.model.layers)):
            count = self.schedule.get(i, count)
            capacities.append(max_prompt_length - self.total + count + max_new_tokens - 1)
        self.cache = LayerBuffers(self.batch_capacity, capacities)

    def _run_prefill(self, state, *, use_cache, frozen_stages=None, disable_pruning=False, record=True):
        """Parent prefill loop with T-FPS + compaction (one event pair around both) before layer CUT_LAYER.
        `frozen_stages` and `use_cache=False` serve the uncached recomputation of PruningSession.recompute."""
        stages, counts, past, biases = {}, [], [], {}
        schedule = {} if disable_pruning else self.schedule
        self._attention_layer = -1
        self._bad_logits = torch.zeros((), dtype=torch.bool, device=state['hidden'].device)
        count = self.total
        try:
            for i, layer in enumerate(self.model.model.layers):
                if i in schedule:
                    if frozen_stages is not None:
                        selected = frozen_stages[str(i)].to(state['hidden'].device)
                        state = _compact(state, selected, self.total)
                    else:
                        begin = self._mark()
                        positions = _positions(state['image'] >= 0)
                        local = select_views(_gather(state['hidden'], positions), self.views)
                        selected = _gather(state['image'], positions).gather(1, local)
                        state = _compact(state, selected, self.total)
                        self._intervals.append((begin, self._mark()))
                    stages[str(i)], count = selected, schedule[i]
                counts.append(count)
                if count not in biases:
                    biases[count] = _bias(state['valid'], state['hidden'].dtype)
                    if use_cache:
                        b, t = state['valid'].shape
                        mask = state['hidden'].new_zeros((self.batch_capacity, 1, 1, ((self.cache.capacities[i] + 7) // 8) * 8))
                        mask[:b, 0, 0, :t].masked_fill_(~state['valid'], torch.finfo(mask.dtype).min)
                        self._groups[count] = dict(bias=mask, prefix=t, batch=b)
                self._context = dict(state=state, capture=False)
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


class Prune2DriveAdapter(adapters.MethodAdapter):
    name = NAME

    def build_session(self, model, *, max_prompt_length, max_new_tokens, clock):
        return Prune2DriveSession(model, max_prompt_length=max_prompt_length, max_new_tokens=max_new_tokens,
                                  clock=clock)


def register_adapters():
    """Add the configuration to the harness (not at import: importing this package must change nothing)."""
    if NAME not in adapters.available():
        adapters.register(Prune2DriveAdapter())
