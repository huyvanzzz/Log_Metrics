"""Constants of the labelled-row attention export. Torch-free."""
from internvl_analysis.config import POLICY as ANALYSIS_POLICY

SCHEMA = 'internvl-router-attn-v1'
LAYER = 17                        # index 0..23 of the decoder layers (the ranking the labels were measured with)
VISUAL_TOKENS = 1536
IMAGE_TOKEN_ID = 92546
LABEL_COUNT = 34138
TEST_COUNT = 16817
SHARDS = 2

# The test export's measurement policy, taken from the analysis package so that the two cannot drift apart.
BATCH_SIZE = ANALYSIS_POLICY['batch_size']
MEASUREMENT = {k: ANALYSIS_POLICY[k] for k in ('query', 'forward', 'attention', 'mean_order', 'image_renormalization', 'precision', 'query_chunk')}

# The check against the official-test export (rows measured twice: by the export, and here with the code that measures the labelled
# rows). Both thresholds are provisional design calls: the numbers are always reported, and `verify_report` accepts other thresholds.
VERIFY_COUNT = 256
VERIFY_TOP_K = 64
MIN_TOP_K_OVERLAP = 0.99          # mean over rows of |top-64(here) ∩ top-64(export)| / 64
MAX_RELATIVE_L1 = 0.05            # mean over rows of sum|here - export| / sum(export)

STAGES = ('verify', 'export')


def validate_counts(verify_count, batch_size):
    for name, value in (('verify_count', verify_count), ('batch_size', batch_size)):
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    return verify_count, batch_size
