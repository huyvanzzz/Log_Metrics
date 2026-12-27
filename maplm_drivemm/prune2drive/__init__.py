"""Prune2Drive (T-FPS + NNI TPE) adaptation for DriveMM on four-view MAPLM v1.5."""
from dataclasses import dataclass

NUM_VIEWS = 4
PATCHES_PER_VIEW = 729  # 27 x 27 SigLIP-SO400M patches
TOTAL_VISUAL_TOKENS = NUM_VIEWS * PATCHES_PER_VIEW
TEST_K = 1
FASTV_K = 3  # Prune before decoder layer index 3 (after layers 0, 1, 2)
ALPHA = 0.5
RETENTION_RATIO = 0.1  # 90% nominal pruning ratio
NOMINAL_PRUNING_RATIO = 0.9
PENALTY_WEIGHT = 0.05
REWARD_WEIGHT = 1.0
DEFAULT_VIEW_IMPORTANCE = (0.25, 0.25, 0.25, 0.25)
SEARCH_SPACE_BOUNDS = (0.01, 1.0)
INITIAL_TRIAL = (0.9,) * NUM_VIEWS
NUM_TRIALS = 100
TRIAL_CONCURRENCY = 1
OPT_SAMPLES = 500
OPT_SAMPLES_PER_TASK = 125
RANDOM_SEED = 42
DBSCAN_EPS = 0.25
DBSCAN_MIN_SAMPLES = 1
ENTROPY_GRID = 3  # 3x3 spatial patches of 9x9 tokens each
TASK_ORDER = ('LAN', 'SCN', 'QLT', 'INT')


@dataclass(frozen=True)
class Prune2DriveConfig:
    """Frozen experimental configuration for Prune2Drive on MAPLM."""
    num_views: int = NUM_VIEWS
    patches_per_view: int = PATCHES_PER_VIEW
    fastv_k: int = FASTV_K
    alpha: float = ALPHA
    retention_ratio: float = RETENTION_RATIO
    reward_weight: float = REWARD_WEIGHT
    penalty_weight: float = PENALTY_WEIGHT
    default_view_importance: tuple[float, ...] = DEFAULT_VIEW_IMPORTANCE
    search_low: float = SEARCH_SPACE_BOUNDS[0]
    search_high: float = SEARCH_SPACE_BOUNDS[1]
    num_trials: int = NUM_TRIALS
    trial_concurrency: int = TRIAL_CONCURRENCY
    opt_samples: int = OPT_SAMPLES
    random_seed: int = RANDOM_SEED
    dbscan_eps: float = DBSCAN_EPS
