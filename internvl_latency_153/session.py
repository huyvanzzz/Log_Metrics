"""Timed sessions of the two new configurations and their adapters for internvl_efficiency."""
from internvl_efficiency import adapters
from internvl_online_pruning.engine import LayerBuffers
from internvl_prune2drive import session as prune2drive
from internvl_prune2drive.config import CUT_LAYER, view_counts

from .config import KEEP_93, MVPRUNER, PRUNE2DRIVE_93


class Prune2Drive93Session(prune2drive.Prune2DriveSession):
    """Prune2DriveSession with 93 tokens after layer 0; only the budget and the KV capacities differ."""

    def __init__(self, model, *, max_prompt_length, max_new_tokens, clock):
        super().__init__(model, max_prompt_length=max_prompt_length, max_new_tokens=max_new_tokens, clock=clock)
        self.method = dict(self.method, name=PRUNE2DRIVE_93)
        self.schedule, self.views = {CUT_LAYER: KEEP_93}, view_counts(KEEP_93)
        text = max_prompt_length - self.total + max_new_tokens - 1
        self.cache = LayerBuffers(self.batch_capacity, [text + (self.total if i < CUT_LAYER else KEEP_93)
                                                        for i in range(len(self.model.model.layers))])


class Prune2Drive93Adapter(adapters.MethodAdapter):
    name = PRUNE2DRIVE_93

    def build_session(self, model, *, max_prompt_length, max_new_tokens, clock):
        return Prune2Drive93Session(model, max_prompt_length=max_prompt_length, max_new_tokens=max_new_tokens,
                                    clock=clock)


class MVPrunerL16Adapter(adapters.MethodAdapter):
    name = MVPRUNER['name']

    def build_session(self, model, *, max_prompt_length, max_new_tokens, clock):
        return adapters.TimedBaselineSession(model, MVPRUNER, max_prompt_length=max_prompt_length,
                                             max_new_tokens=max_new_tokens, clock=clock)


def register_adapters():
    """Add the three configurations to the harness, in the order of config.NAMES."""
    prune2drive.register_adapters()
    for adapter in (Prune2Drive93Adapter(), MVPrunerL16Adapter()):
        if adapter.name not in adapters.available():
            adapters.register(adapter)
