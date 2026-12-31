# Paste after training / the 96-32-9 generation cell in the E3-E8 notebook.
# One extra MSE training job if needed; router sees no visual tokens, VLM still sees images.
import ast, gc, inspect, shutil, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from IPython.display import display, FileLink
from internvl_benchmark.store import atomic_json, read_json, digest
from internvl_router_reg.model import CurveRouter
from internvl_router_crb.training import Inputs as TextInputs
from internvl_router_crb.data import MAX_Q, prepare_test
from internvl_router_reg.policy import calibrate_lambda, cost_matrix
from internvl_router_crb.benchmark import plan
from internvl_router_crb.parallel import parallel_generate
from drivevqa_eval.score import load_key, scoring_identity
from internvl_topk_benchmark.config import GENERATION
import internvl_router_supervision.experiment as _exp
import internvl_router_supervision.official as _official_helpers

TXT_NAME = 'TXT_no_visual'
TXT_FOLDER = OUTPUT_ROOT / 'models' / TXT_NAME
TXT_FOLDER.mkdir(parents=True, exist_ok=True)
if torch.cuda.device_count() < 2:
    raise RuntimeError('Select Kaggle T4 x2')
if shutil.which('java') is None:
    subprocess.run(['apt-get', 'update', '-qq'], check=True)
    subprocess.run(['apt-get', 'install', '-y', '-qq', 'openjdk-17-jre-headless'], check=True)
key = load_key()
assert len(key) == 16817 and sum(bool(r['acc_type']) for r in key) == 7525
del key
assert all(GENERATION[k] == v for k, v in dict(
    do_sample=False, num_beams=1, max_new_tokens=512, eos_token_id=92542).items())
print('Scorer:', scoring_identity()['pycocoevalcap_version'])

class _NoVisualRouter(CurveRouter):
    def __init__(self, max_question=MAX_Q):
        super().__init__(cells=16, max_question=max_question)
        for module in (self.visual_norm, self.visual_proj, self.camera, self.cell):
            module.requires_grad_(False)

    def forward(self, visual, question, mask):
        # No visual prefix and no zero-image substitute: only CLS + question tokens.
        q = self.question_proj(self.question_norm(question.float()))
        q = q + self.position.weight[:question.shape[1]] + self.kind.weight[2]
        cls = (self.cls + self.kind.weight[0]).expand(len(q), -1, -1)
        x = torch.cat((cls, q), 1)
        valid = torch.cat((torch.ones_like(mask[:, :1]), mask.bool()), 1)
        for block in self.blocks:
            x = block(x, valid)
        return self.head(x[:, 0])

def _text_factory(mode, max_question):
    if mode != 'E0':
        raise ValueError('This extra trainer is text-only')
    return _NoVisualRouter(max_question)

# Clone the existing trainer into a private namespace; do not alter E3-E8 modules.
class _TextAdapter(ast.NodeTransformer):
    def visit_ImportFrom(self, node):
        if any(a.name == 'make_model' for a in node.names):
            return None
        if any(a.name == 'Inputs' for a in node.names):
            node.module = 'internvl_router_crb.training'
        if any(a.name == 'router_cost' for a in node.names):
            node.module = 'internvl_router_crb.metrics'
        return node

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == 'Inputs':
            node.args = [node.args[0], ast.Name(id='mode', ctx=ast.Load()), ast.Constant('cuda:0')]
        if isinstance(node.func, ast.Name) and node.func.id == 'router_cost':
            node.args[0] = ast.Constant('E0')
        return node

def _clone(function, scope):
    tree = _TextAdapter().visit(ast.parse(inspect.getsource(function)))
    exec(compile(ast.fix_missing_locations(tree), '<text-only-extra>', 'exec'), scope)
    return scope[function.__name__]

_scope = dict(vars(_exp), make_model=_text_factory)
_clone(_exp.evaluate, _scope)
_train_text = _clone(_exp.train_job, _scope)
_score_text = _clone(_official_helpers.score, dict(vars(_official_helpers)))

cfg = dict(
    epochs=EPOCHS, batch_size=BATCH_SIZE, eval_batch=128,
    lr=1e-4, weight_decay=.05, gamma=.9, budget=TARGET_MEAN_K,
    eval_budgets=[32, 64, 128], oracle_seconds=180, require_exact_oracle=True,
    batch_group='template_id', pairs=4, quality_input='', quality_cohort=False,
    full_correct_cohort=False, vision_shuffle=False, compression='E0',
    selection_seed=SEED, source_build=BUILD_ID,
    implementation_revision='text-only-no-visual-extra-v1',
)
job = dict(
    id='models/' + TXT_NAME, seed=SEED, mode='E0',
    spec=dict(stage=1, method='T0', loss='mse'), config=cfg,
)
job_path = TXT_FOLDER / 'job.json'
if job_path.exists() and read_json(job_path) != job:
    raise ValueError('Text-only recipe changed; use a different TXT_NAME')
atomic_json(job_path, job)
gc.collect()
torch.cuda.empty_cache()
print('Text-only MSE: train/resume from completed epochs', flush=True)
_train_text(TRAIN, OUTPUT_ROOT, job)

checkpoint = TXT_FOLDER / 'best.pt'
state = torch.load(checkpoint, map_location='cpu', weights_only=True)
expected = read_json(TRAIN / 'supervision_identity.json')
if state['identity']['job'] != job or state['identity']['dataset'] != expected:
    raise ValueError('Text-only checkpoint identity differs')

# Reuse official preparation from the preceding cell, or prepare it if necessary.
OFFICIAL = OUTPUT_ROOT / 'official'
OFFICIAL.mkdir(parents=True, exist_ok=True)
if 'reader' not in globals() or not (TEST / 'execution.json').exists():
    reader = prepare_test(
        TEST, OUTPUT_ROOT, PROJECTED_CACHE_INPUT, PROMPT_ATTENTION_INPUT,
        BASE_INPUT, PREPARED_INPUT,
        str(TRAIN / 'merged') if (TRAIN / 'merged').exists() else '',
    )

data = TextInputs(TEST, 'E0', 'cuda:0')
model = _NoVisualRouter().cuda().eval()
model.load_state_dict(state['model'], strict=True)
rows = np.arange(len(data.a['prompt_length']))
logits = _exp.predictions(model, data, rows, 128)
d_hat = 1 / (1 + np.exp(-np.clip(logits, -60, 60)))
fit = calibrate_lambda(d_hat, cost_matrix(data.a['prompt_length']), TARGET_MEAN_K)
classes = fit.pop('classes')
if not fit['reached']:
    raise ValueError(f'Text-only mean K not reached: {fit}')

folder = OFFICIAL / TXT_NAME
folder.mkdir(parents=True, exist_ok=True)
fit.update(router_input_tokens=0, best_epoch=state['epoch'], checkpoint_sha256=digest(checkpoint))
atomic_json(folder / 'lambda.json', fit)
np.savez_compressed(folder / 'router_predictions.npz', logits=logits, d_hat=d_hat, classes=classes)
plan(TEST, OFFICIAL, reader, TXT_NAME, classes, BENCH_BATCH, digest(checkpoint))
del model, data, state
gc.collect()
torch.cuda.empty_cache()
print('Text-only router allocation:', fit, flush=True)

# Existing greedy/EOS/512-token official generator, still with selected visual tokens.
parallel_generate(TEST, OFFICIAL, SOURCE, max_gpus=2, name=TXT_NAME)
result = _score_text(TEST, OFFICIAL, TXT_NAME, checkpoint)
text_row = dict(
    variant=TXT_NAME, router_input_tokens=0, loss='mse',
    mean_k=result['mean_k'], total_tflops=result['total_tflops'],
    ACC=result['acc']['overall']['acc'], **result['metrics_display'],
)
previous = OUTPUT_ROOT / 'official_selected_96_32_9.csv'
comparison = pd.read_csv(previous) if previous.exists() else pd.DataFrame()
comparison = pd.concat([comparison, pd.DataFrame([text_row])], ignore_index=True)
comparison = comparison.drop_duplicates(subset=['variant'], keep='last')
summary_path = OUTPUT_ROOT / 'official_selected_96_32_9_plus_text.csv'
comparison.to_csv(summary_path, index=False)
display(comparison)
display(FileLink(str(summary_path)))
