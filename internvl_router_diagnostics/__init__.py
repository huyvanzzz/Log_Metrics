"""Diagnostic experiments 1-5 for InternVL Layer-17 Generation NLL router."""

BUDGET = 64
EPOCHS = 10
K_VALUES = (8, 16, 32, 64, 128, 256, 512)
PERTURBATIONS = (('V0', 0.0), ('V1', 0.05), ('V2', 0.10), ('V3', 0.20))
BASELINE_ROUTERS = ('E0', 'E1')
RESIDUAL_VARIANTS = ('R0', 'R1', 'R2')
