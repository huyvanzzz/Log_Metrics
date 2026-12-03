"""Build the three standalone Kaggle notebooks from the shared Python pipeline."""

import argparse
import json
import subprocess

from build_posprune_notebook import PREDICTOR_SOURCE, ROOT, cell, source_bundle


PACKAGE = 'smolvlm_attention/question_importance'

SETUP = '''
from base64 import b64decode
from io import BytesIO
from pathlib import Path
import os
import shutil
import subprocess
import sys
import zipfile

os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'
source = Path('/kaggle/working/question-importance-source')
source.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(BytesIO(b64decode(SOURCE_B64))) as bundle:
    bundle.extractall(source)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--only-binary=tokenizers',
                '-r', str(source / 'smolvlm_attention/question_importance/requirements.txt')], check=True)
sys.path.insert(0, str(source))
'''

RUNTIME = '''
import torch
import transformers
from huggingface_hub import hf_hub_download
from IPython.display import FileLink, Image, display
from smolvlm_attention.config import MODELS, PREPARED_REPO, PREPARED_REVISION
from smolvlm_attention.question_importance.data import open_artifact
from smolvlm_attention.question_importance.runtime import Runtime

work = Path(WORK_DIR)
work.mkdir(parents=True, exist_ok=True)

def make_runtime():
    if transformers.__version__ != '4.46.3':
        raise RuntimeError('Restart the kernel after dependency installation and run all cells.')
    if DEVICE.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('Enable a GPU accelerator in notebook settings.')
    base = MODELS['base']
    checkpoint = CHECKPOINT or hf_hub_download(
        repo_id=base['repo'], revision=base['revision'], filename='finetune_best.pt', token=False)
    return Runtime(checkpoint, work / 'features', device=DEVICE, image_root=IMAGE_ROOT)

def prepared_test():
    folder = work / 'prepared'
    hf_hub_download(repo_id=PREPARED_REPO, repo_type='dataset', revision=PREPARED_REVISION,
                    filename='test.jsonl', local_dir=folder, token=False)
    return folder

def export(directory):
    archive = shutil.make_archive(str(directory), 'zip', directory)
    display(FileLink(str(Path(archive).relative_to(Path.cwd())) if Path(archive).is_relative_to(Path.cwd()) else archive))
'''

CONFIG = '''
WORK_DIR = '/kaggle/working/question-importance'
DEVICE = 'cuda'
CHECKPOINT = None  # None downloads the pinned fine-tuned checkpoint.
IMAGE_ROOT = None  # None fetches pinned images. A local root must contain nuscenes/samples.
'''

REFERENCE = dict(
    filename='01_drivelm_question_ablation_reference.ipynb',
    title='01 · DriveLM question-token ablation reference',
    overview='''Choose SAMPLE_SIZE in the first code cell. Use a Kaggle GPU with Internet enabled, or supply a local checkpoint and image root. Each question retains all 384 visual tokens. The notebook scores the ground-truth answer with teacher forcing before and after removing each question token.

The default mechanisms are attention key masking and zero embedding. The output folder records the sampled questions, their exact token positions, baseline losses, ablated losses, and signed loss changes. Re-run with the same settings and output name to resume completed questions. Attach the completed ZIP or folder to notebook 02.''',
    config='''
SAMPLE_SIZE = None  # Choose the number of questions.
SEED = 42
STRATIFIED = True
ABLATIONS = ['key_mask', 'zero_embedding']
ABLATION_BATCH_SIZE = 4
OUTPUT_NAME = 'reference'
''',
    guard='''
if SAMPLE_SIZE is None:
    raise ValueError('Set SAMPLE_SIZE in the configuration cell before running the reference.')
''',
    run='''
from smolvlm_attention.question_importance.reference import build_reference

runtime = make_runtime()
output = work / OUTPUT_NAME
rows = build_reference(runtime, prepared_test(), output, sample_size=SAMPLE_SIZE, seed=SEED,
                       stratified=STRATIFIED, mechanisms=ABLATIONS, batch_size=ABLATION_BATCH_SIZE)
print(f'Completed {len(rows):,} questions at {output}')
export(output)
''')

EVALUATION = dict(
    filename='02_drivelm_question_importance_evaluation.ipynb',
    title='02 · Evaluate three question-importance families',
    overview='''Attach the completed reference from notebook 01 with Add Input. The notebook can find the extracted folder or the ZIP in Kaggle inputs. The reference fixes the question cohort. Compare Visual Relevance, Textual Importance and Gradient-based Importance. Each method is configured by name, scorer and optional parameters.

The primary metric is mean per-question Spearman. The notebook also reports Kendall tau-b, bootstrap confidence intervals, and Overlap and NDCG at Top-10%, Top-20%, and Top-50%. All methods use common valid positions by default. Plots show layer-by-layer agreement, method agreement, positional bias and token scores. The best observed layer in a plot is exploratory. Choose the prompt-only method and its layer before running notebook 03.''',
    config='''
REFERENCE_INPUT = None  # Auto-detect, or set an extracted folder, dataset root or ZIP.
OUTPUT_NAME = 'evaluation'
METHODS = [
    dict(name='vr-dot', scorer='visual_relevance'),
    dict(name='vr-cos', scorer='visual_relevance', params=dict(cosine=True, temperature=1.0)),
    dict(name='ti-incoming', scorer='ti_incoming'),
    dict(name='ti-final', scorer='ti_final'),
    dict(name='gradient-norm', scorer='gradient_norm'),
    dict(name='gradient-input', scorer='gradient_input'),
    dict(name='gradient-input-abs', scorer='gradient_input', params=dict(absolute=True)),
    dict(name='integrated-gradients', scorer='integrated_gradients', params=dict(steps=16)),
]
LAYERS = None  # None uses every decoder layer. Indices are one-based.
TOP_PERCENTAGES = [10, 20, 50]
SHARED_SUPPORT = True
BOOTSTRAP = 2000
SEED = 42
VISUALIZATION_EXAMPLES = 10
''',
    guard='',
    run='''
from smolvlm_attention.question_importance.evaluation import run_evaluation

runtime = make_runtime()
reference = open_artifact(REFERENCE_INPUT, 'reference', work=work)
print(f'Reference input: {reference}')
output = work / OUTPUT_NAME
summary = run_evaluation(runtime, reference, output, methods=METHODS, layers=LAYERS,
                         top_percentages=TOP_PERCENTAGES, shared_support=SHARED_SUPPORT,
                         bootstrap=BOOTSTRAP, seed=SEED, visualization_examples=VISUALIZATION_EXAMPLES)
primary = 'key_mask' if any(entry['reference'] == 'key_mask' for entry in summary) else summary[0]['reference']
best = sorted((entry for entry in summary if entry['reference'] == primary and entry['spearman'] is not None),
              key=lambda entry: entry['spearman'], reverse=True)
for entry in best[:10]:
    print(f"{entry['method']}  layer={entry['layer']}  Spearman={entry['spearman']:.4f}  "
          f"ground_truth_required={entry['ground_truth_required']}")
for path in sorted(output.glob('*.png')):
    display(Image(filename=str(path)))
export(output)
''')

DOWNSTREAM = dict(
    filename='03_drivelm_question_rater_downstream.ipynb',
    title='03 · Downstream visual pruning with TI-Final and the after2 MLP',
    overview='''Attach the Kaggle Model **z332k5/attention-mlp**, **Other / default / version 1**. Enable a Kaggle GPU and Internet, then use Save & Run All. The notebook downloads the pinned SmolVLM checkpoint and DriveLM data. By default it samples 8,408 questions, rounded down from 50% of the full 16,817-question test split. Sampling is stratified by question type, and every test question is eligible.

Four settings prune after decoder block 3. The main variants use the frozen after2 MLP to keep 16 or 32 visual tokens. The queries are the shortest ranked prefix reaching 84% of the TI-Final layer-20 attention mass over question tokens, plus the final prompt token. The MLP averages the visual probabilities across these queries with equal weight. The two 32-token baselines use the same MLP with only the final prompt token, or uniform random sampling without replacement.

The main variants require a separate unpruned prefill to compute TI-Final scores. The timing report includes that cost under scoring_ms and generation_plus_scoring_ms. All variants use the same questions, visual features, and greedy decoding options.

The final cell adds BLEU-4, METEOR, ROUGE-L, CIDEr, Overall, and Yes/No accuracy using the same scorer as the PosPrune notebooks. Set REPORT_INPUT to an existing Notebook 03 output folder or ZIP to score saved predictions without loading the models or running inference.''',
    config='''
OUTPUT_NAME = 'downstream_ti_final_mlp'
REPORT_INPUT = None  # Set to an existing Notebook 03 output folder or ZIP for scoring only.
PREDICTOR_CHECKPOINT = ''  # Optional path to a validated after2 checkpoint or ZIP.
PREDICTOR_MEMBER = 'checkpoints1/predictor_best.pt'
PREDICTOR_SHA256 = '80b3be94ed4659c08123df290c49c330e77e1ff657f962153f62cdbfcfbc324f'
SAMPLE_FRACTION = 0.5  # Fraction of the full DriveLM test split.
SAMPLE_SIZE = None  # Optional integer override for a pilot.
SEED = 43
RANDOM_SEED = 44
SCORING_LAYER = 20  # One-based TI-Final layer selected using notebook 02.
RATER_MASS_CUTOFF = 0.84
VISUAL_KEEP_COUNTS = [16, 32]
BASELINE_KEEP = 32
MAX_NEW_TOKENS = 128
''',
    guard='',
    run='''
from smolvlm_attention.posprune_ablation.predictor_input import resolve_mounted_predictor, resolve_predictor_input
from smolvlm_attention.question_importance.downstream import run_downstream

output = work / OUTPUT_NAME
if REPORT_INPUT is None:
    predictor = (resolve_predictor_input(work / 'predictor_input', checkpoint=PREDICTOR_CHECKPOINT)
                 if PREDICTOR_CHECKPOINT else resolve_mounted_predictor(
                     Path('/kaggle/input'), PREDICTOR_MEMBER, PREDICTOR_SHA256))
    print(f'After2 predictor: {predictor}')
    run_downstream(make_runtime(), prepared_test(), output, predictor_checkpoint=predictor,
                   sample_size=SAMPLE_SIZE, sample_fraction=SAMPLE_FRACTION, seed=SEED,
                   random_seed=RANDOM_SEED, keep_counts=VISUAL_KEEP_COUNTS,
                   baseline_keep=BASELINE_KEEP, scoring_layer=SCORING_LAYER, rater_cutoff=RATER_MASS_CUTOFF,
                   max_new_tokens=MAX_NEW_TOKENS)
''',
    report='''
from smolvlm_attention.question_importance.downstream_report import score_downstream

if shutil.which('java') is None:
    raise RuntimeError('Java is required for PTB tokenization and METEOR.')
subprocess.run([sys.executable, '-m', 'pip', 'install', 'pycocoevalcap==1.2'], check=True)
report_source = REPORT_INPUT or output
report_output = work / f'{OUTPUT_NAME}_report' if REPORT_INPUT else output
score_downstream(report_source, report_output)
print((report_output / 'summary.csv').read_text(encoding='utf-8'))
export(report_output)
''')


LEARNED = dict(
    filename='04_drivelm_learned_text_raters.ipynb',
    title='04 · Learn Top-4 text raters',
    overview='''Attach the Kaggle Model **z332k5/attention-mlp**, **Other / default / version 1**, enable GPU and Internet, and run all cells.

Train a text rater from positive key-masking loss deltas on DriveLM train. Use validation loss to select the checkpoint and read Top-4 reference coverage in training.json. On test, compare Top-4 learned raters with a final-query-only MLP baseline at both visual budgets (16 and 32). The final prompt query is appended to the selected text tokens. Selection runs inside decoder block 3's pruning hook. Its time is included in generation latency.

Set RATER_CHECKPOINT to a saved text_rater.pt to skip training. Set SAMPLE_SIZE to a smaller integer for a test pilot. The full test run uses the same 50% sampling settings as Notebook 03. The final cell computes the existing PosPrune caption metrics.''',
    config='''
TRAIN_SIZE = 600
VAL_SIZE = 150
TRAIN_SEED = 42
ABLATION_BATCH = 8
TRAIN_BATCH = 32
EPOCHS = 12
HIDDEN_DIM = 128
RATER_CHECKPOINT = None
TRAIN_OUTPUT_NAME = 'text_rater_training'
OUTPUT_NAME = 'downstream_learned_text_raters'
REPORT_INPUT = None  # Optionally score a completed evaluation folder or ZIP.
PREDICTOR_CHECKPOINT = ''
PREDICTOR_MEMBER = 'checkpoints1/predictor_best.pt'
PREDICTOR_SHA256 = '80b3be94ed4659c08123df290c49c330e77e1ff657f962153f62cdbfcfbc324f'
TEXT_KEEP_COUNTS = (4,)
VISUAL_KEEP_COUNTS = (16, 32)
SAMPLE_FRACTION = 0.5
SAMPLE_SIZE = None
TEST_SEED = 43
MAX_NEW_TOKENS = 128
''',
    guard='',
    run='''
from smolvlm_attention.posprune_ablation.predictor_input import resolve_mounted_predictor, resolve_predictor_input
from smolvlm_attention.question_importance.learned_raters import evaluate_text_rater, train_text_rater

output = work / OUTPUT_NAME
if REPORT_INPUT is None:
    predictor = (resolve_predictor_input(work / 'predictor_input', checkpoint=PREDICTOR_CHECKPOINT)
                 if PREDICTOR_CHECKPOINT else resolve_mounted_predictor(
                     Path('/kaggle/input'), PREDICTOR_MEMBER, PREDICTOR_SHA256))
    runtime = make_runtime()
    prepared = prepared_test()
    checkpoint = RATER_CHECKPOINT
    if checkpoint is None:
        for filename in ('train.jsonl', 'val.jsonl'):
            hf_hub_download(repo_id=PREPARED_REPO, repo_type='dataset', revision=PREPARED_REVISION,
                            filename=filename, local_dir=prepared, token=False)
        checkpoint = train_text_rater(runtime, prepared, work / TRAIN_OUTPUT_NAME, train_size=TRAIN_SIZE,
                                      val_size=VAL_SIZE, seed=TRAIN_SEED, ablation_batch=ABLATION_BATCH,
                                      batch_size=TRAIN_BATCH, epochs=EPOCHS, hidden=HIDDEN_DIM)
        print(f'Save this checkpoint for later runs: {checkpoint}')
    evaluate_text_rater(runtime, prepared, output, predictor_checkpoint=predictor, rater_checkpoint=checkpoint,
                        sample_fraction=SAMPLE_FRACTION, sample_size=SAMPLE_SIZE, seed=TEST_SEED,
                        budgets=TEXT_KEEP_COUNTS, visual_counts=VISUAL_KEEP_COUNTS,
                        max_new_tokens=MAX_NEW_TOKENS)
''',
    report=DOWNSTREAM['report'])


def main(downstream_only=False, learned_only=False):
    package = ROOT / PACKAGE
    sources = {f'{PACKAGE}/{path.name}': path.read_bytes().replace(b'\r\n', b'\n')
               for path in package.iterdir() if path.suffix in ('.py', '.txt')}
    specs = (LEARNED,) if learned_only else (DOWNSTREAM,) if downstream_only else (REFERENCE, EVALUATION, DOWNSTREAM, LEARNED)
    for spec in specs:
        files = dict(sources)
        if spec in (DOWNSTREAM, LEARNED):
            for package_name in ('smolvlm_map_predictor', 'smolvlm_map_predictor_after2'):
                for filename in ('__init__.py', 'model.py'):
                    member = f'{package_name}/{filename}'
                    files[member] = subprocess.check_output(
                        ['git', '-c', f'safe.directory={ROOT.as_posix()}', 'show', f'{PREDICTOR_SOURCE}:{member}'], cwd=ROOT)
        bundle = source_bundle(files)
        cells = [
            cell('markdown', f"# {spec['title']}\n\n{spec['overview']}"),
            cell('code', CONFIG + spec['config'] + spec['guard']),
            cell('code', f'SOURCE_B64 = {bundle!r}\n' + SETUP, tags=['hide-input']),
            cell('code', RUNTIME),
            cell('code', spec['run']),
        ]
        if 'report' in spec:
            cells.append(cell('code', spec['report']))
        notebook = dict(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python',
                                                             'name': 'python3'}, 'accelerator': 'GPU'},
                        nbformat=4, nbformat_minor=4)
        path = ROOT / 'notebooks' / spec['filename']
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--downstream-only', action='store_true')
    mode.add_argument('--learned-only', action='store_true')
    args = parser.parse_args()
    main(args.downstream_only, args.learned_only)
