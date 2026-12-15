"""Generate the standalone Kaggle notebook for DriveLM validation."""

from hashlib import sha256
import ast
import json
from textwrap import dedent

from build_router_kaggle_notebooks import ROOT, SETUP


INTRO = """# DriveLM validation · Does Confidence Ratio track generation quality?

Enable **Internet + T4 ×2**. Attach
[internvl_lora_cache](https://www.kaggle.com/datasets/huynguyn12123/internvl-cache-connector)
to reuse the frozen projected features. The notebook fetches the pinned DriveLM validation split
and reads the same InternVL base + LoRA as the training pipeline. It produces new Sum24 targets
and NLL on validation.

Default: **all 19,784 scorable validation QA** (one empty reference is excluded), four oracle
thresholds (0.950, 0.980, 0.988 and 0.995),
plus the full-token baseline. All oracle variants generate from the native prompt without GT.
When a QA has the same k under several policies, its generated answer is reused. A seeded
task-stratified probe of 2,048 QA additionally generates at fixed k=64/128/256 to test association
at constant budget. Reported ROUGE-L/CIDEr changes are paired with full. A negative change is
worse. The notebook keeps the actual score for fallbacks at 512.

Use VALIDATION_LIMIT=64 and PROBE_COUNT=16 with a distinct OUTPUT for a quick real-GPU smoke.
GPU stages are resumable when the same output and configuration survive. Metrics can be
recalculated separately by setting RUN_GPU_STAGES=False and attaching a completed run via
SAVED_RUN_INPUT. Default metrics match the branch's caption protocol. Optional SPICE requires Java
and the SPICE dependencies available to the scorer. No Router training is performed.
"""

CONFIG = """
OUTPUT = Path('/kaggle/working/router_validation')
RUN_GPU_STAGES = True
SAVED_RUN_INPUT = ''  # Completed Notebook output root for CPU-only scoring
VALIDATION_INPUT = ''  # Optional exact copy of pinned multi_frame_val.json
PROJECTED_CACHE_INPUT = ''  # Auto-discover attached cache; fallback builds 210 val keyframes
IMAGE_INPUT = ''  # Optional validated local image root for fallback projection
BASE_INPUT = ''
GPU_COUNT = 'auto'
VALIDATION_LIMIT = 0  # 0 = full split; positive = reproducible task-stratified smoke subset
SEED = 42
PROBE_COUNT = 2048  # 0 disables fixed-k diagnostic
TARGET_BATCH = 8  # per GPU
NLL_CHUNK = 128
NLL_BATCH = dict(nll_ref=4, nll_8=16, nll_16=16, nll_32=16, nll_64=12,
                 nll_128=8, nll_256=8, nll_512=6)
GEN_BATCH = {8:16, 16:16, 32:16, 64:16, 128:12, 256:12, 512:8, 1536:4}
MAX_NEW_TOKENS = 512
INCLUDE_SPICE = False
"""

PREPARE = """
import shutil
if shutil.which('java') is None:
    raise RuntimeError('This runtime needs Java for METEOR; install a headless JRE then rerun.')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pycocoevalcap==1.2', 'scipy'], check=True)
from internvl_benchmark.scoring import metric_preflight
print('Metric preflight:', metric_preflight()['ok'])
rows, frames, subset_id = read_validation(VALIDATION_INPUT, limit=VALIDATION_LIMIT, seed=SEED)
print(f'Validation: {len(rows):,} QA, {len(frames):,} keyframes')
if RUN_GPU_STAGES:
    devices = gpu_devices(GPU_COUNT)
    base, base_id = get_base(BASE_INPUT)
    receipt = find_cache(PROJECTED_CACHE_INPUT, frames, base_id, local=OUTPUT / 'projected_cache')
    if receipt is None:
        receipt = build_cache(OUTPUT / 'projected_cache', frames, base, base_id, IMAGE_INPUT,
                              SCRATCH / 'validation_images', devices=devices)
    merged, model_id = prepare_llm(base, SCRATCH)
    policy = dict(subset_id=subset_id, cache_id=cache_id(receipt), model=model_id,
                  dependency_revision=SOURCE_REVISION, split='validation')
"""

MEASURE = """
if RUN_GPU_STAGES:
    targets = run_parallel('target', rows, receipt, base, merged, OUTPUT, policy, devices,
                           options=dict(batch_size=TARGET_BATCH))
    del targets
    target_dir = OUTPUT / 'target_last_sum24'
    target_sha = read_json(target_dir / 'manifest.json')['targets_sha256']
    measurement = dict(policy, targets_sha256=target_sha)
    nll_path = run_parallel('nll', rows, receipt, base, merged, OUTPUT, measurement, devices,
                            options=dict(chunk_rows=NLL_CHUNK, batch_sizes=NLL_BATCH), target_dir=target_dir)
    choices = make_choices(rows, nll_path, probe_count=PROBE_COUNT, seed=SEED)
    print(f'{sum(map(len, choices["levels"])):,} unique (QA, budget) generations')
    predictions = run_generation(rows, choices, receipt, base, merged, target_dir, OUTPUT / 'generation',
                                 dict(measurement, nll_sha256=digest(nll_path)), devices,
                                 batch_sizes=GEN_BATCH, max_new_tokens=MAX_NEW_TOKENS)
else:
    saved = Path(SAVED_RUN_INPUT or OUTPUT)
    generation = saved / 'generation'
    manifest = read_json(generation / 'manifest.json')
    if manifest['policy']['subset_id'] != subset_id:
        raise ValueError('Set the same validation scope as the saved GPU run')
    choices = read_json(generation / 'choices.json')
    predictions = generation / 'generations.jsonl'
    if (digest(predictions) != manifest['sha256']
            or identity(choices) != manifest['policy']['choices_id']):
        raise ValueError('Saved generation or oracle choices failed integrity validation')
"""

REPORT = """
from IPython.display import display
import pandas as pd
report = evaluate_generation(rows, choices, predictions, OUTPUT, include_spice=INCLUDE_SPICE)
full = report['full']
table = [dict(policy='Full', mean_k=full['mean_k'], **full['metrics'])]
for tau, result in report['thresholds'].items():
    table.append(dict(policy=tau, mean_k=result['mean_k'], fallback_count=result['fallback_count'],
                      **result['metrics']))
display(pd.DataFrame(table))

proxy = []
for label, result in report['thresholds'].items():
    for name, score in result['ratio_summary'].items():
        proxy.append(dict(scope=f'Oracle τ={label}', metric=name, spearman=score['spearman'],
                          mean_change=score['mean_change'],
                          worse_given_pass=score['worse_given_pass_rate']))
for k, result in report['fixed_probe'].items():
    for name, score in result['ratio_summary'].items():
        proxy.append(dict(scope=f'Fixed k={k} probe', metric=name, spearman=score['spearman'],
                          mean_change=score['mean_change'],
                          worse_given_pass=result['thresholds']['0.988'][name]))
display(pd.DataFrame(proxy))
print('Metric scales are raw. Fixed-probe worse_given_pass uses τ=0.988.')
print('Saved', OUTPUT / 'validation_report.json')
"""


def main():
    modules = dict()
    for name in ("router_kaggle", "router_validation"):
        modules[f"{name}.py"] = (ROOT / f"drivelm_analysis/{name}.py").read_text(encoding="utf-8")
    content_id = sha256("".join(modules.values()).encode()).hexdigest()[:16]
    implementation = f"""
        WORKER_CODE = SCRATCH / 'val-worker-{content_id}'
        WORKER_CODE.mkdir(parents=True, exist_ok=True)
        for filename, source in {modules!r}.items():
            (WORKER_CODE / filename).write_text(source, encoding='utf-8')
        for module in ('router_kaggle', 'router_validation'):
            if module in sys.modules and Path(sys.modules[module].__file__).parent != WORKER_CODE:
                raise RuntimeError('Restart the kernel before loading this embedded worker version.')
        sys.path.insert(0, str(WORKER_CODE))
        from router_kaggle import get_base, gpu_devices, find_cache, build_cache, cache_id, prepare_llm, run_parallel
        from router_validation import read_validation, make_choices, run_generation, evaluate_generation
        from internvl_benchmark.store import read_json, digest, identity
    """
    setup, sep, _ = SETUP.partition("if not torch.cuda.is_available():")
    assert sep
    setup += "print('InternVL dependency:', head)\n"
    sources = [("markdown", INTRO), *(("code", s) for s in
                [setup, CONFIG, implementation, PREPARE, MEASURE, REPORT])]
    cells = []
    for i, (kind, source) in enumerate(sources):
        source = dedent(source).strip() + "\n"
        cell = dict(cell_type=kind, id=f"val-router-{i}", metadata={}, source=source.splitlines(keepends=True))
        if kind == "code":
            ast.parse(source)
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    notebook = dict(cells=cells, nbformat=4, nbformat_minor=5,
                    metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")))
    (ROOT / "notebooks/kaggle_router_validation_confidence.ipynb").write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
