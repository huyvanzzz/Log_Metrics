"""Torch-free constants for continuous image-only adaptive budget baselines."""

SCHEMA = 'internvl-adaptive-budget-v1'
SIGNAL_SCHEMA = 'internvl-adaptive-budget-signal-v1'
METHODS = ('e_adaprune', 'prunesid_sim')
RANK = {'e_adaprune': 0, 'prunesid_sim': 1}
LAYER = 17
VISUAL_TOKENS = 1536
TEST_COUNT = 16817
K_MIN = 8
K_MAX = 512
TARGET_MEAN_K = 64.0
BISECTION_ITERS = 80
EPS = 1e-12
