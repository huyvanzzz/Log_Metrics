"""NNI TPE with one prescribed observation inside the trial budget."""
from nni.algorithms.hpo.tpe_tuner import TpeTuner

from . import INITIAL_TRIAL


class WarmStartTuner(TpeTuner):
    """Feed trial zero through NNI's import API so it learns the exact initial point."""

    def __init__(self, optimize_mode='maximize', seed=None):
        super().__init__(optimize_mode=optimize_mode, seed=seed)
        self.first_id = None

    def generate_parameters(self, parameter_id, **kwargs):
        if self.first_id is None:
            self.first_id = parameter_id
            return {f'view_{i}': weight for i, weight in enumerate(INITIAL_TRIAL, start=1)}
        return super().generate_parameters(parameter_id, **kwargs)

    def receive_trial_result(self, parameter_id, parameters, value, **kwargs):
        if parameter_id == self.first_id:
            self.import_data([{'parameter': parameters, 'value': value}])
        else:
            super().receive_trial_result(parameter_id, parameters, value, **kwargs)
