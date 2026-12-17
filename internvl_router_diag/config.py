"""Constants of the diagnostics. Torch-free."""
from internvl_router_reg.config import LOSSES, TARGET_MEAN_K  # noqa: F401  (re-exported)

SCHEMA = 'internvl-router-diag-v1'
POOL = 2
SEED = 0

# What the run2 preparation produced (internvl_router_reg run2, POOL=2). The diagnostics are only meaningful on exactly this data,
# so a freshly prepared OUTPUT must reproduce these content identities. `dataset.npz` is reported but not required: the zip container
# may differ byte for byte while the arrays are the same, and the logit gate (model.py) checks the arrays and the weights together.
RUN2_META = dict(
    schema='internvl-router-v1', tau=0.95, pool=2, cells=64, max_question=119, rows=34138, test_rows=16817, frames=3862, router_frames=3673,
    qtypes=['behavior', 'perception', 'planning', 'prediction'],
    router_nll_sha256='f42fe1da02971f0d5ddd873c39914ca200c8a8721a35a56b27f0ed869cf14d0a',
    split_identity='80675199aa2da30fdb38b4d50b22b60d76ce6a5c79e590b46859aa9da1735616',
    embedding_source_sha256='49680be0724be5de426c8113842bfcb0775157c35a3cccd7abaaac439d536eee',
    pooled_identity='f5ca5e96ffefb2f98b0fdf0c266337f1752acd363261010ad643f483d95cc69b',
    train_file_sha256='ce83a4b7ff83d122a48c264a893cd21126b6e30c738ea8e0efc0ad76f27858d2')
RUN2_FILES = dict(
    required={'embedding.npy': '08b47e8e06cd13d2264538275d66e876b025c8b9f5f8b3799a4f9df25619a099',
              'vocab.npy': 'a68cffa4ca0613be08f53ef451c7e5118183ff48743eb96bcc697d50b86666ed'},
    reported={'dataset.npz': '18d49b98877cdab92b4b35a8c9affca72f56fc4453921bf1ca67416aca3aa181'})
RUN2_SPLIT_SIZES = (27313, 3412, 3413)       # train / val / test rows of the labelled table
RUN2_TEST_FRAMES = 318

CHECKPOINT_EPOCH = 5
PARAMETERS = 2178311
GATE_ATOL = 1e-5                              # logits recomputed here vs the run2 offline_test.npz
EVAL_BATCH = 128                              # the batch size of run2's offline evaluation (same batching = same rounding)

# Measurements. Every number is a design call of this package, written down so a result can be reproduced.
EMAP_QUESTIONS = 1000                         # diverse test rows, each question is paired with every test frame
EMAP_FRAME_CHUNK = 106                        # frames per forward in the question x frame grid (318 = 3 x 106)
GROUP_PREFIX_TOKENS = 8                       # a question's group for the diverse selection = (question type, first 8 tokens)
PERCEPTUAL_SEEDS = 5
IG_ROWS = 500
IG_STEPS = 32                                 # midpoint Riemann sum of the path integral
IG_ROW_BATCH = 4                              # rows per backward pass; each row is expanded to IG_STEPS interpolated inputs
ATTENTION_ROWS = 1000
ATTENTION_BATCH = 16
PAIR_MIN_GROUP = 2

VARIANTS = ('base', 'image_permuted', 'question_permuted', 'image_mean')


def validate_counts(**values):
    for name, value in values.items():
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    return values
