# Paste after training in kaggle_router_layer17_token_inputs_e3_e8.ipynb.
# Run this instead of the original official cells to generate only these 3 variants.
import gc
import shutil
import subprocess
from pathlib import Path
import pandas as pd
import torch
from IPython.display import display, FileLink
from internvl_benchmark.store import read_json, digest
from internvl_router_crb.data import prepare_test
from internvl_router_token_inputs import VARIANTS as TOKEN_VARIANTS
from internvl_router_token_inputs.prepare import official_selection
from internvl_router_supervision.official import route, score
from internvl_router_crb.benchmark import plan
from internvl_router_crb.parallel import parallel_generate
from drivevqa_eval.score import load_key, scoring_identity
from internvl_topk_benchmark.config import GENERATION

GEN_VARIANTS = ('E4_pool96', 'E6_top32', 'E8_top9')
if torch.cuda.device_count() < 2:
    raise RuntimeError('Select Kaggle T4 x2')
for name in GEN_VARIANTS:
    checkpoint = OUTPUT_ROOT / 'models' / name / 'best.pt'
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Missing trained checkpoint: {checkpoint}')
    job = read_json(checkpoint.parent / 'job.json')
    if job['config']['compression'] != name or job['spec'].get('loss') != 'mse':
        raise ValueError(f'Wrong checkpoint variant/loss: {name}')

# Verify the same pinned official scorer and natural generation protocol.
if shutil.which('java') is None:
    subprocess.run(['apt-get', 'update', '-qq'], check=True)
    subprocess.run(['apt-get', 'install', '-y', '-qq', 'openjdk-17-jre-headless'], check=True)
key = load_key()
assert len(key) == 16817 and sum(bool(r['acc_type']) for r in key) == 7525
del key
assert all(GENERATION[k] == v for k, v in dict(
    do_sample=False, num_beams=1, max_new_tokens=512, eos_token_id=92542).items())
print('Scorer:', scoring_identity()['pycocoevalcap_version'])

OFFICIAL = OUTPUT_ROOT / 'official'
OFFICIAL.mkdir(parents=True, exist_ok=True)
expected_dataset = read_json(TRAIN / 'supervision_identity.json')
reader = prepare_test(
    TEST, OUTPUT_ROOT, PROJECTED_CACHE_INPUT, PROMPT_ATTENTION_INPUT,
    BASE_INPUT, PREPARED_INPUT,
    str(TRAIN / 'merged') if (TRAIN / 'merged').exists() else '')
official_selection(TEST, PROJECTED_CACHE_INPUT, reader, STAGE)

results = []
summary_path = OUTPUT_ROOT / 'official_selected_96_32_9.csv'
for name in GEN_VARIANTS:
    checkpoint = OUTPUT_ROOT / 'models' / name / 'best.pt'
    classes = route(
        TEST, checkpoint.parent, OFFICIAL / name, 'mse', TARGET_MEAN_K,
        expected_dataset, method='T0', expected_variant=name)
    plan(TEST, OFFICIAL, reader, name, classes, BENCH_BATCH, digest(checkpoint))
    print(name, read_json(OFFICIAL / name / 'lambda.json'), flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    parallel_generate(TEST, OFFICIAL, SOURCE, max_gpus=2, name=name)
    scored = score(TEST, OFFICIAL, name, checkpoint)
    results.append(dict(
        variant=name, router_input_tokens=TOKEN_VARIANTS[name][1], loss='mse',
        mean_k=scored['mean_k'], total_tflops=scored['total_tflops'],
        ACC=scored['acc']['overall']['acc'], **scored['metrics_display']))
    summary = pd.DataFrame(results)
    summary.to_csv(summary_path, index=False)
    display(summary)

display(FileLink(str(summary_path)))
