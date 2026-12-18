"""Build a test-only Kaggle notebook and a small, verified input archive."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / 'docs/router-result'
PACKAGE = RESULT / 'layer17_best_four.zip'
OUTPUT = ROOT / 'notebooks/kaggle_router_layer17_test_four.ipynb'

INTRO = """
# Layer 17 · Official test of Soft BCE routers trained on GT and generation

Enable **Internet + GPU**. Add the supplied `layer17_best_four.zip` as a Kaggle dataset (unpacked
or intact), [projected cache](https://www.kaggle.com/datasets/huynguyn12123/internvl-cache-connector)
and [prompt attention](https://www.kaggle.com/datasets/huynguyn12123/attention-internvl).
No training tables or training jobs are required.

Run All loads only the two Soft BCE checkpoints, computes seven outputs on all 16,817 official questions,
checks predictions against the saved run and selects tokens using layer 17. GT and generation run
sequentially on GPU 0 with the same greedy benchmark and mean K target of 64.
The final CSV compares generation quality, token usage and prefill cost. Cost excludes attention export,
ViT, connector and autoregressive decoding.

To spread work across sessions, set SOURCES to ('gt',) or ('generation',). Save Kaggle outputs.
For a later session attach the previous output and set RESUME_ROOT to the unpacked
`official_layer17_soft_bce` or original `official_layer17` directory. Keep the same batch size and software versions. Rerun the benchmark
cell to reconnect in the same session. Only persisted batches can be recovered.
"""

CONFIG = """
from pathlib import Path
import gc, shutil, zipfile
import numpy as np
import pandas as pd
from IPython.display import display, FileLink

CHECKPOINT_INPUT = ''   # unpacked folder containing gt/ and generation/, or the supplied ZIP
PROJECTED_CACHE_INPUT = ''
PROMPT_ATTENTION_INPUT = ''
BASE_INPUT = ''
MERGED_MODEL_INPUT = ''
PREPARED_INPUT = ''
RESUME_ROOT = ''        # previous output folder with gt/ or generation/
SOURCES = ('gt', 'generation')
BENCH_BATCH = 8
TARGET_MEAN_K = 64
WORK = Path('/kaggle/tmp/official_layer17')
WORK.mkdir(parents=True, exist_ok=True)
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
if not SOURCES or len(set(SOURCES)) != len(SOURCES) or not set(SOURCES) <= {'gt','generation'}:
    raise ValueError('Choose gt and/or generation, once each')
if not os.environ.get('HF_TOKEN'):
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret('HF_TOKEN')
        if token:
            os.environ['HF_TOKEN'] = token
    except Exception:
        pass
"""

PACKAGE_CODE = """
EXPECTED = __EXPECTED__

def checkpoint_folder(explicit, mounts, scratch):
    if explicit:
        path = Path(explicit)
    else:
        options = [p.parent for p in mounts.rglob('layer17_best_four.json')]
        if not options:
            options = list(mounts.rglob('layer17_best_four.zip'))
        if len(options) != 1:
            raise ValueError(f'Found {len(options)} checkpoint packages. Set CHECKPOINT_INPUT.')
        path = options[0]
    if path.is_file():
        with zipfile.ZipFile(path) as archive:
            for rel in EXPECTED:
                target = scratch / rel
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes(archive.read(rel))
        path = scratch
    for rel, sha in EXPECTED.items():
        if hashlib.sha256((path / rel).read_bytes()).hexdigest() != sha:
            raise ValueError(f'File differs from the supplied training output: {rel}')
    return path

CKPT = checkpoint_folder(CHECKPOINT_INPUT, Path('/kaggle/input'), WORK / 'checkpoints')
print('Verified', len(EXPECTED), 'files in', CKPT)
import torch
from internvl_benchmark.store import atomic_json, atomic_jsonl, read_json, digest, identity
from internvl_router_reg.config import RANK
from internvl_router.config import K_VALUES, TEST_COUNT, validate_bench_batch
from internvl_router_reg.model import CurveRouter
from internvl_router.training import DeviceData, precision, predict_logits
from internvl_router_reg.losses import predict_numpy
from internvl_router_reg.policy import cost_matrix, calibrate_lambda
from internvl_router_reg.state import execution_identity, read_reg_run
from internvl_router_reg import runtime as regression, reporting
# The pinned launcher and scorer each import their own loss list.
# The separate worker maps rank 0 to soft_bce in the original config.
LOSSES = ('soft_bce',)
if RANK['soft_bce'] != 0:
    raise RuntimeError('Expected Soft BCE on rank 0')
regression.LOSSES = reporting.LOSSES = LOSSES
from internvl_router.stage import ensure_idle
if not torch.cuda.is_available():
    raise RuntimeError('Enable GPU')
validate_bench_batch(BENCH_BATCH)
for name in SOURCES:
    ensure_idle(OUTPUT_ROOT / name)
    saved = read_json(CKPT / name / 'reg_run.json')
    if saved['execution']['benchmark']['sources'] != execution_identity('benchmark')['sources']:
        raise ValueError('Benchmark source differs from the training revision')
if shutil.which('java') is None:
    subprocess.run(['apt-get', 'update', '-qq'], check=True)
    subprocess.run(['apt-get', 'install', '-y', '-qq', 'openjdk-17-jre-headless'], check=True)
from internvl_benchmark.scoring import metric_preflight
metric_preflight()
"""

PREPARE = """
# One shared, test-only dataset. Preserve the original row order and embedding IDs.
from internvl_topk_benchmark.data import find_export
from internvl_topk_benchmark.runtime import _model_for_export
from internvl_analysis.inputs import prepare_test_inputs
from internvl_analysis.cache import cache_identity
from internvl_benchmark.cache import CacheReader
from internvl_router import prepare as prep
from internvl_router.data import pack_ragged, save_dataset
from internvl_router.layer17_prompt import Layer17Reader, prepare_prompt
from internvl_router.pooled import build_pooled, verify_pooled
from internvl_router.selection import build_selection

prepare_prompt(str(find_export(PROMPT_ATTENTION_INPUT)), WORK / 'prompt')
reader = Layer17Reader(WORK / 'prompt')
cache, note = prep._checked_caches(WORK, PROJECTED_CACHE_INPUT, '', reader.metadata['measurement'], True)
for name in SOURCES:
    origin = read_json(CKPT / name / 'run.json')['source']
    if origin['cache'] != cache_identity(cache) or origin['prompt'] != reader.manifest['fingerprint']:
        raise ValueError('Mount the exact projected cache and attention export used for training')
artifact, artifacts = _model_for_export(reader, WORK, MERGED_MODEL_INPUT, BASE_INPUT, PREPARED_INPUT)
rows = prepare_test_inputs(artifacts, cache)
prep.align_export_rows(rows, reader.samples, same_cache=note['mounted'] == note['export'])
if len(rows) != TEST_COUNT or len({r['eval_id'] for r in rows}) != TEST_COUNT:
    raise ValueError('Expected 16,817 unique official test IDs')
atomic_jsonl(WORK / 'inputs.jsonl', rows)
inputs_sha = digest(WORK / 'inputs.jsonl')
for name in SOURCES:
    if inputs_sha != read_json(CKPT / name / 'run.json')['files']['inputs.jsonl']:
        raise ValueError('Tokenized test rows differ from the saved training run')
info = prep.test_question_rows(rows, artifact['path'])
embedding, vocab, _ = prep.extract_embedding(artifact['path'], {t for _, ids in info.values() for t in ids})
offsets, tokens = pack_ragged([info[r['question']][1] for r in rows])
local = np.searchsorted(vocab, tokens).astype(np.int32)
np.testing.assert_array_equal(vocab[local], tokens)
keys = list(dict.fromkeys(r['feature_key'] for r in rows))
index = {key: i for i, key in enumerate(keys)}
arrays = dict(test_q_offsets=offsets, test_q_tokens=local,
              test_frame_row=np.array([index[r['feature_key']] for r in rows], dtype=np.int32),
              test_prompt_length=np.array([info[r['question']][0] for r in rows], dtype=np.int32))
build_pooled(WORK / 'features', CacheReader(cache), [cache['index'][k] for k in keys], keys, 2)
verify_pooled(WORK / 'features', expected_pool=2)
print(len(keys), 'frames /', len(rows), 'official questions')
"""

INFER = """
# Compute predictions from weights. Saved logits/K serve only as checks.
def infer(name, loss, data, costs):
    src = CKPT / name
    saved = read_json(src / 'reg_run.json')
    folder = src / 'train' / loss
    checkpoint = torch.load(folder / 'checkpoints/best.pt', map_location='cpu', weights_only=True)
    if checkpoint['fingerprint'] != saved['identities']['train'][loss] or checkpoint['loss'] != loss:
        raise ValueError(f'Wrong checkpoint for {name}/{loss}')
    state = checkpoint['model']
    model = CurveRouter(cells=saved['policy']['cells'], max_question=state['position.weight'].shape[0])
    model.load_state_dict(state, strict=True)
    model.eval().to(data.device)
    logits = predict_logits(model, lambda ids: data.batch(ids, 'test'), np.arange(TEST_COUNT), batch_size=128)
    old = np.load(folder / 'official_logits.npy', allow_pickle=False)
    if logits.shape != (TEST_COUNT, 7) or not np.isfinite(logits).all():
        raise ValueError('Invalid router predictions')
    np.testing.assert_allclose(logits, old, rtol=1e-4, atol=1e-4, err_msg=f'{name}/{loss} logits differ')
    fit = calibrate_lambda(predict_numpy(logits), costs, TARGET_MEAN_K)
    classes = fit['classes']
    ks = np.asarray(K_VALUES)[classes]
    original = np.load(src / f'k_{loss}.npy', allow_pickle=False)
    mismatch = int(np.count_nonzero(ks != original))
    if mismatch:
        raise ValueError(f'{name}/{loss}: {mismatch} decisions differ from the saved test run. Check GPU and library versions.')
    stats = dict(lam=fit['lam'], mean_k=fit['mean_k'], target_mean_k=TARGET_MEAN_K,
                 rows=len(ks), epoch=checkpoint['epoch'], mismatch=mismatch,
                 max_logit_error=float(np.abs(logits-old).max()), reached=fit['reached'],
                 histogram=np.bincount(classes, minlength=7).tolist())
    out = OUTPUT_ROOT / name / 'train' / loss
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'official_logits.npy', logits)
    np.save(out / 'official_classes.npy', classes.astype(np.int8))
    atomic_json(out / 'lambda.json', stats)
    print(name, loss, stats)
    return classes

def route_all():
    precision()
    data = DeviceData(dict(arrays=arrays, embedding=embedding), WORK / 'features/pooled.npy', 'cuda:0')
    costs = cost_matrix(arrays['test_prompt_length'])
    return {name: {loss: infer(name, loss, data, costs) for loss in LOSSES} for name in SOURCES}

decisions = route_all()
gc.collect()
torch.cuda.empty_cache()
"""

STAGE = """
# Record fresh inference and software identities while retaining checkpoint provenance.
def stage_run(name):
    root = OUTPUT_ROOT / name
    ensure_idle(root)
    base = read_json(CKPT / name / 'run.json')
    run = read_json(CKPT / name / 'reg_run.json')
    training_id = run.pop('fingerprint')
    run['training_run'] = training_id
    run['policy']['bench_batch'] = BENCH_BATCH
    run['policy']['losses'] = list(LOSSES)
    run['identities']['benchmark'] = {loss: run['identities']['benchmark'][loss] for loss in LOSSES}
    run['execution']['benchmark'] = execution_identity('benchmark')
    for loss in LOSSES:
        run['identities']['benchmark'][loss] = identity(dict(
            original=run['identities']['benchmark'][loss], batch=BENCH_BATCH,
            checkpoint=EXPECTED[f'{name}/train/{loss}/checkpoints/best.pt'],
            execution=run['execution']['benchmark'], classes=decisions[name][loss].tolist()))
    run['fingerprint'] = identity(run)
    if (root / 'reg_run.json').exists() and read_json(root / 'reg_run.json') != run:
        raise ValueError('Existing output has a different benchmark identity. Choose a fresh output folder.')
    if not (root / 'inputs.jsonl').exists():
        shutil.copyfile(WORK / 'inputs.jsonl', root / 'inputs.jsonl')
    atomic_json(root / 'run.json', base)
    atomic_json(root / 'reg_run.json', run)
    atomic_json(root / 'execution.json', dict(model_dir=str(artifact['path']), cache_receipt=cache))
    save_dataset(root / 'prepared', arrays, embedding, vocab, dict(cells=64, test_rows=TEST_COUNT))
    read_reg_run(root, check_execution=True, stage='benchmark')
    build_selection(root, reader, decisions[name], loss_names=LOSSES, fingerprint=run['fingerprint'])
    if RESUME_ROOT:
        previous = Path(RESUME_ROOT) / name
        prior = previous / 'benchmark' / 'soft_bce'
        if prior.is_dir():
            saved = read_reg_run(previous)
            if saved['identities']['benchmark']['soft_bce'] != run['identities']['benchmark']['soft_bce']:
                raise ValueError(f'Incompatible saved benchmark for {name}')
            for file in prior.rglob('*'):
                dest = root / file.relative_to(previous)
                if file.is_file() and file.suffix in ('.json', '.jsonl') and not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(file, dest)
    return root / 'reg_run.json'

legacy = OUTPUT_ROOT.parent / 'official_layer17'
if not RESUME_ROOT and any((legacy/n/'benchmark/soft_bce').is_dir() for n in SOURCES):
    RESUME_ROOT = str(legacy)
if RESUME_ROOT and not any((Path(RESUME_ROOT)/n/'benchmark/soft_bce').is_dir() for n in SOURCES):
    raise ValueError('Set RESUME_ROOT to the previous output folder containing Soft BCE batches')
runs = {name: stage_run(name) for name in SOURCES}
"""

BENCH = """
# Every completed batch is journaled. Rerun this cell after an interruption.
def run_test(name, path):
    print(name, regression.launch_benchmark(path))
    regression.wait_benchmark(path)
    scores = regression.benchmark_report(path, per_k=False)
    if {r['configuration'] for r in scores} != set(LOSSES):
        raise ValueError('Missing configuration')
    for row in scores:
        folder = path.parent / 'benchmark' / row['configuration']
        if read_json(folder / 'complete.json')['count'] != TEST_COUNT:
            raise ValueError('Missing test predictions')
    return [dict(r, source=name, questions=TEST_COUNT) for r in scores]

results = []
for name, path in runs.items():
    results.extend(run_test(name, path))
    columns = ['source','configuration','questions','mean_k','BLEU-1','BLEU-2','BLEU-3','BLEU-4',
               'METEOR','ROUGE-L','CIDEr','total_tflops','ratio_to_base']
    comparison = pd.DataFrame(results)[columns]
    comparison.to_csv(OUTPUT_ROOT / 'official_comparison.csv', index=False)
    display(comparison)
    display(FileLink(str(OUTPUT_ROOT / 'official_comparison.csv')))
"""

EXPORT = """
# Compact final archive. For partial batch resume save the original Kaggle output tree.
target = OUTPUT_ROOT.parent / 'layer17_soft_bce_results.zip'
with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    archive.write(OUTPUT_ROOT / 'official_comparison.csv', 'official_comparison.csv')
    for name in SOURCES:
        root = OUTPUT_ROOT / name
        for rel in ('report/*', 'benchmark/*/predictions.jsonl', 'benchmark/*/complete.json',
                    'benchmark/*/timing.json', 'train/*/lambda.json', 'selection/k_*.npy',
                    'reg_run.json', 'run.json'):
            for file in root.glob(rel):
                if file.is_file():
                    archive.write(file, file.relative_to(OUTPUT_ROOT))
display(FileLink(str(target)))
"""


def build():
    nb = json.loads((ROOT / 'notebooks/kaggle_router_layer17_train_four.ipynb').read_text(encoding='utf8'))
    setup = ''.join(nb['cells'][1]['source']).replace('/kaggle/working/routers_layer17', '/kaggle/working/official_layer17_soft_bce')
    expected = {}
    with zipfile.ZipFile(PACKAGE, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for source in ('gt', 'generation'):
            files = ['run.json', 'reg_run.json']
            for loss in ('soft_bce', 'mse'):
                files.extend([f'train/{loss}/checkpoints/best.pt', f'train/{loss}/official_logits.npy', f'k_{loss}.npy'])
            for file in files:
                rel = f'{source}/{file}'
                content = (RESULT / rel).read_bytes()
                expected[rel] = hashlib.sha256(content).hexdigest()
                archive.writestr(rel, content)
        archive.writestr('layer17_best_four.json', json.dumps(expected, indent=2))
    expected = {key: sha for key, sha in expected.items() if '/mse/' not in key and not key.endswith('/k_mse.npy')}
    nb['cells'] = []
    for i, code in enumerate((INTRO, setup, CONFIG, PACKAGE_CODE.replace('__EXPECTED__', repr(expected)),
                              PREPARE, INFER, STAGE, BENCH, EXPORT)):
        code = code.strip() + '\n'
        cell = dict(cell_type='markdown' if not i else 'code', id=f'test-four-{i}', metadata={},
                    source=code.splitlines(keepends=True))
        if i:
            compile(code, cell['id'], 'exec')
            cell.update(execution_count=None, outputs=[])
        nb['cells'].append(cell)
    OUTPUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf8')


if __name__ == '__main__':
    build()
