"""Torch-free constants and validation for the dynamic token-budget router."""
import math

SCHEMA = 'internvl-router-v1'

# Budgets the router chooses between. Class index j <-> K_VALUES[j].
K_VALUES = (8, 16, 32, 64, 128, 256, 512)
NUM_CLASSES = len(K_VALUES)
NUM_THRESHOLDS = NUM_CLASSES - 1

LOSSES = ('corn', 'bce')
# One loss per GPU, as requested: CORN on GPU0, ordinal BCE on GPU1.
RANK = {'corn': 0, 'bce': 1}
DECODE_COMPARE = {'corn': 'gt', 'bce': 'ge'}

VISUAL_TOKENS = 1536
TOKENS_PER_CAMERA = 256
GRID = 16
CAMERAS = 6
TEST_COUNT = 16817

# router/router_nll.json: the targets table measured on the pinned LoRA model.
# sha256 of router/router_nll.json with line endings normalised to LF (identical for the Windows CRLF file and the git blob)
ROUTER_NLL_SHA256 = 'a02febe4026f9e5cc67c2b6af4b3efffdd579c3315e40d8eddc8319073d8ab45'
ROUTER_NLL_COUNT = 34138
CAMERA_KEYS = (('Front', 'CAM_FRONT'), ('Front-Left', 'CAM_FRONT_LEFT'), ('Front-Right', 'CAM_FRONT_RIGHT'),
               ('Back', 'CAM_BACK'), ('Back-Left', 'CAM_BACK_LEFT'), ('Back-Right', 'CAM_BACK_RIGHT'))
EMBEDDING_KEY = 'language_model.model.tok_embeddings.weight'
EMBEDDING_SHAPE = (92553, 2048)

# Verified InternVL2_5-2B llm_config (InternLM2).
LLM = dict(hidden=2048, layers=24, heads=16, kv_heads=8, head_dim=128, intermediate=8192, vocab=92553)

# Router architecture (mmVB-like: 2 layers, 4 heads, 256-d, 64-d bottleneck head).
ARCH = dict(d_in=2048, d_model=256, heads=4, ffn=512, layers=2, bottleneck=64, dropout=0.1)

# Training recipe copied from the SmolVLM MLP-predictor setup, with 5 epochs.
RECIPE = dict(epochs=5, batch_size=64, lr=1e-4, weight_decay=0.05, gamma=0.9, clip=1.0, seed=42,
              precision='fp32', tf32=False)

# chunk_frames=8 gives held-out frames a nearest-train time gap (median ~13 s) close to the official test's 12.9 s.
SPLIT = dict(fractions=(0.8, 0.1, 0.1), chunk_frames=8, embargo=0, seed=0)
SPLIT_NAMES = ('train', 'val', 'test')

DEFAULTS = dict(tau=0.95, pool=2, decode_threshold=0.5, bench_batch=8)


def validate_tau(tau):
    if not isinstance(tau, (int, float)) or isinstance(tau, bool) or not 0 < tau < 1:
        raise ValueError('TAU must be a number in (0, 1)')
    return float(tau)


def validate_pool(pool):
    if type(pool) is not int or pool < 1 or GRID % pool:
        raise ValueError('POOL must be a positive integer dividing 16')
    return pool


def validate_threshold(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 < value < 1:
        raise ValueError('DECODE_THRESHOLD must be in (0, 1)')
    return float(value)


def validate_recipe(recipe):
    expected = set(RECIPE)
    if set(recipe) != expected:
        raise ValueError('Training recipe keys differ from the supported set')
    for key in ('epochs', 'batch_size', 'seed'):
        if type(recipe[key]) is not int or recipe[key] < (0 if key == 'seed' else 1):
            raise ValueError(f'{key} must be an integer')
    for key in ('lr', 'weight_decay', 'gamma', 'clip'):
        if not isinstance(recipe[key], (int, float)) or isinstance(recipe[key], bool) or not math.isfinite(recipe[key]) or recipe[key] < 0:
            raise ValueError(f'{key} must be a finite non-negative number')
    if recipe['lr'] <= 0 or recipe['gamma'] <= 0 or recipe['clip'] <= 0:
        raise ValueError('lr, gamma and clip must be positive')
    if recipe['precision'] != 'fp32' or recipe['tf32'] is not False:
        raise ValueError('The router is trained in strict FP32 with TF32 disabled')
    return dict(recipe)


def validate_bench_batch(value):
    if type(value) is not int or value < 1:
        raise ValueError('BENCH_BATCH must be a positive integer')
    return value


def cells_per_camera(pool):
    return (GRID // validate_pool(pool)) ** 2
