"""`drivelmm_o1_prune.engine.PruningSession` with the token choice of the 'scores' and 'tfps' families.

The KV cache, compaction, masks, decoding and generation are the base class's. Its prefill already accepts a fixed
selection per cut layer (`frozen_stages`); this class only supplies it:
  scores: the ids in every row's `selected` (method `dynamic`: up to `keep` of them, a different number per row);
  tfps  : T-FPS on the hidden states entering the cut layer, taken by a forward hook on the layer before it.
Every row also needs `row` (its index in the split) for the seeded T-FPS start.
"""
import torch

from drivelmm_o1_prune.engine import LayerBuffers, PruningSession, _gather, _positions

from .tfps import select_views


class _Tfps:
    """frozen_stages for T-FPS: computed when the prefill reaches the cut layer."""

    def __init__(self, session, state):
        self.session, self.state = session, state

    def __getitem__(self, layer):
        session = self.session
        if session._hidden is None:
            raise RuntimeError('the layer before the cut was not run')
        visual = _gather(session._hidden, _positions(self.state['image'] >= 0))
        return select_views(visual, [r['row'] for r in session._rows], session.method['views'], session.method.get('seed', 0))


class SelectionSession(PruningSession):
    def __init__(self, model, method, **kwargs):
        self._hook, self._hidden, self._rows = None, None, None
        family, before, keep = method['family'], method['before'], method['keep']
        layers = len(model.model.layers)
        if family not in ('scores', 'tfps') or not (0 <= before < layers) or (family == 'tfps' and before < 1):
            raise ValueError(f'invalid selection method {method}')
        if family == 'tfps' and sum(method['views']) != keep:
            raise ValueError('the per-view counts must sum to keep')
        super().__init__(model, dict(name=method['name'], family='base', stages=[], attention_layer=None), **kwargs)
        try:
            if not self.num_views <= keep <= self.total:
                raise ValueError('keep must lie between num_views and the number of visual tokens')
            self.method, self.family, self.schedule = method, family, {before: keep}
            count, capacities = self.total, []
            for i in range(layers):
                count = self.schedule.get(i, count)
                capacities.append(self.max_prompt_length - self.total + count + self.max_new_tokens - 1)
            self.cache = LayerBuffers(self.batch_capacity, capacities)
            if family == 'tfps':
                self._hook = model.model.layers[before - 1].register_forward_hook(self._remember)
        except BaseException:
            self.close()
            raise

    def _remember(self, module, inputs, output):
        self._hidden = output[0]

    def close(self):
        if self._hook is not None:
            self._hook.remove()
            self._hook = None
        self._hidden = None
        super().close()

    def _input(self, rows, projected):
        self._rows = rows
        return super()._input(rows, projected)

    def _given(self):
        keep, dynamic = self.method['keep'], self.method.get('dynamic', False)
        given = []
        for row in self._rows:
            ids = list(row.get('selected') or [])
            if not (0 < len(ids) <= keep if dynamic else len(ids) == keep) or len(set(ids)) != len(ids) or not 0 <= min(ids) <= max(ids) < self.total:
                raise ValueError(f'row {row.get("row")}: the selection must be {"at most " if dynamic else ""}{keep} distinct visual ids')
            given.append(ids + ids[:1] * (keep - len(ids)))              # a repeated id keeps nothing more: the row just stays shorter
        return torch.tensor(given, dtype=torch.long)

    def _run_prefill(self, state, *, use_cache, frozen_stages=None, disable_pruning=False, record=True):
        if frozen_stages is None and not disable_pruning:
            before = str(self.method['before'])
            frozen_stages = {before: self._given()} if self.family == 'scores' else _Tfps(self, state)
        self._hidden = None
        try:
            return super()._run_prefill(state, use_cache=use_cache, frozen_stages=frozen_stages, disable_pruning=disable_pruning, record=record)
        finally:
            self._hidden = None
