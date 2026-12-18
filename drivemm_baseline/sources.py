"""Pinned inputs of the baseline run; the model/test-data pins are the ones drivemm_cache already verified."""
from drivemm_cache.sources import (MODEL_ID, MODEL_REVISION, OFFICIAL_COMMIT, OFFICIAL_REPOSITORY, TEST_FRAMES,
                                   TEST_QUESTIONS, read_frames, resolve_prepared, sha256)
from internvl_benchmark.config import PREPARED_ID, PREPARED_REVISION, PREPARED_SHA256

SCHEMA = 'drivemm-baseline-v1'
# Everything of the checkpoint that is needed to answer questions from cached image features.
MODEL_PATTERNS = ['config.json', 'generation_config.json', 'model.safetensors.index.json', 'model-*.safetensors',
                  'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json']
# llava/train/train.py of OFFICIAL_COMMIT (LF line endings): `preprocess_llama3` is taken from the installed copy.
OFFICIAL_TRAIN_SHA256 = '9c6249d01c44cac7b4154f0a099e6f9f97e1813c06b81d90ca7fc8d66bda5ba7'
# Same as the official demo and the MVPruner/Prune2Drive inference scripts: greedy, 1024 new tokens.
GENERATION = dict(do_sample=False, temperature=0, max_new_tokens=1024)
EOS_IDS = (128001, 128008, 128009)  # generation_config.json of the checkpoint
# The 6 cached feature maps of a frame are in drivemm_cache.runtime.PIPELINE['camera_order']; shape [6, 729, 4096] fp16.
