"""SGPrune (Subspace-Guided Pruning) adaptation for InternVL2.5-2B on DriveLM.

Works on the post-projector ``projected.npy`` cache ``(6, 256, 2048)`` (the original method uses
pre-projector tokens for the PCA and Algorithm 2). K is the total budget over the six cameras.
"""
from .runtime import prepare_run, run_benchmark, run_calibration, run_online_selection

__all__ = ['prepare_run', 'run_calibration', 'run_online_selection', 'run_benchmark']
