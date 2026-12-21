"""Pinned sources and locked decisions for DriveLM official-protocol scoring of the 90/5/5 test split."""
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
VENDOR_DIR = PACKAGE_DIR / 'vendor' / 'drivelm'
DATA_DIR = PACKAGE_DIR / 'data'

# OpenDriveLab/DriveLM challenge/ at this commit (Apache-2.0). evaluation.py and convert_data.py are
# byte-identical copies; gpt_eval.py differs only in the api_key line (read from OPENAI_API_KEY).
DRIVELM_COMMIT = '1de72a74b257e5373400fa68239e99bd5d20580a'
VENDOR_SHA256 = {
    'evaluation.py': '9ae51084bdbbf9e50e574e242ce68af12df21a332cd6d54de5e846caec34cc58',
    'gpt_eval.py': '34a4dd137a37e416db122c1e2c37a78cee69ebeafe679a296e276b424b66c5da',
    'convert_data.py': 'c6f6986edc34942684805c2b0690b2946dd9b4f3042d23cb99103e2fec213d80',
    'LICENSE': 'c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4',
}
UPSTREAM_GPT_EVAL_SHA256 = '861be5e8bb0f06ff33de2335ce4c5e655ac62a89033a272e936ab3ac0814b207'
LANGUAGE_EVALUATION_COMMIT = '8e9e03feb7f5e605f20fc0c8dba0e24532a26216'  # bckim92/language-evaluation (MIT)

# DriveLM nuScenes v1.1 (HF OpenDriveLab/DriveLM @ ae973fbd4e8d4684af4ab234d504bd6c5e946868).
TRAIN_JSON_SHA256 = 'ecd3c13e9beb27295bcf6182ea35fff7c1d6a9ba58d40e48fb38d713094759fd'
VAL_JSON_SHA256 = 'b4d4be9e8cf6e6db691973b2711c0b58a752e08aeb3f505f2f89bcaf40be9cd8'

# Test split (same pins as internvl_benchmark.config).
PREPARED_ID = 'huyvanzzz/prepared_data'
PREPARED_REVISION = 'd2a6914f681dbb9148c4ac11e6fa92452010506e'
PREPARED_SHA256 = '0459b3120bcacd35044613ae89c653d01671344ae5bff28e701bd160cfc5c112'
TEST_COUNT = 16817
FRAME_COUNT = 189

CATEGORIES = ('perception', 'prediction', 'planning', 'behavior')
MC_SUFFIX = ' Please select the correct answer from the following options:'
# convert_data.loop_test uses unseeded `random`; we seed it once before converting (our choice).
MC_SEED = 42
# Templates present in official val but excluded by user decision (2026-12-21): each occurs in 1/799
# val frames, yet precedes "important objects" in 150/189 of our frames and would become the
# graph-building first question; official val builds the graph from "important objects" in 797/799.
EXCLUDED_TEMPLATES = (
    ('perception', 'What are objects to the front right of the ego car?'),
    ('perception', 'What are objects to the back right of the ego car?'),
)
FIRST_QUESTION_PREFIX = 'What are the important objects in the current scene?'
# Expected selection after exclusions, keyed "category/tag".
EXPECTED_COUNTS = {
    'perception/2': 189, 'perception/0': 354, 'prediction/0': 1503,
    'prediction/3': 189, 'planning/1': 2458, 'behavior/0': 189,
}
EXPECTED_TOTAL = 4882
EXPECTED_MC = 543
PILOT_LIMIT = 50

# Adapter used for multiple-choice generation: latest 'main' (resolved to a commit and recorded in the summary).
ADAPTER_REPO = 'huyvanzzz/internvl2_5-2b-drivelm-lora-ep1'
ADAPTER_REVISION = 'main'
