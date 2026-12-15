"""The existing router with seven sigmoid outputs: the predicted degradation at K = 8 ... 512."""
from torch import nn
from internvl_router.config import ARCH
from internvl_router.model import Router, parameter_count  # noqa: F401  (re-exported)
from .config import OUTPUTS


class CurveRouter(Router):
    def __init__(self, *, cells, max_question, arch=ARCH):
        super().__init__(cells=cells, max_question=max_question, arch=arch)
        self.head[-1] = nn.Linear(arch['bottleneck'], OUTPUTS)
