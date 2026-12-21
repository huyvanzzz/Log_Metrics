"""Torch-free constants for the SGPrune adaptation on InternVL2.5-2B + DriveLM.

Feature space (differs from the original paper): this adaptation works on the
**post-projector** cache ``projected.npy`` of shape ``(6, 256, 2048)``. The original
SGPrune collects PCA tokens and runs Algorithm 2 on the **pre-projector** ViT
tokens. Eq. 1 of the paper already uses the projected embeddings ``z``, so it is
native here. Everything remains Pre-LLM (before decoder block 0).

Further deliberate differences from the paper (locked by the user): decoder layer 17
of 24 with 12 of 16 heads (paper: layer 15, 16 of 32 heads on an 8B model); 5,000
calibration pairs covering every train frame first (paper: 2,000 pairs, every 9th);
K = 64 is the TOTAL over the six cameras (paper budgets are per image: 64/image
equals K = 384 in total).
"""

SCHEMA = 'internvl-sgprune-v1'

LAYER = 17
NUM_LAYERS = 24
TOP_HEADS = 12
NUM_HEADS = 16
NUM_KV_HEADS = 8
HEAD_DIM = 128

CAMERAS = 6
TOKENS_PER_CAM = 256
VISUAL_TOKENS = CAMERAS * TOKENS_PER_CAM
HIDDEN = 2048
IMG_CONTEXT_ID = 92546

CALIB_PAIRS = 5000
CALIB_PAIRS_MAX = 10000
TOP_M = 50
SUBSPACE_DIM = 64
SEED = 42

K = 64
BETA = 2.0
EPS = 1e-6
PI_FLOOR = 1e-6

BATCH_SIZE = 8
TEST_COUNT = 16817
TEST_FRAMES = 189
TRAIN_COUNT = 341381
TRAIN_FRAMES = 3673
ALL_SPLITS_SCHEMA = 'internvl-lora-all-splits-v1'
ALL_SPLITS_SHAPE = [4072, 6, 256, 2048]

ADAPTER_REPO = 'huyvanzzz/internvl2_5-2b-drivelm-lora-ep1'
ADAPTER_REVISION = 'main'
PROJECTED_CACHE_INPUT = '/kaggle/input/datasets/huynguyn12123/internvl-cache-connector'
