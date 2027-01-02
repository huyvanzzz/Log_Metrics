"""Standalone Kaggle T4x2 replay notebook; strictly internal test, no training."""
import base64
import hashlib
import json
import zlib
from pathlib import Path
from bootstrap import HERE,ROOT,sources

INTRO='''# Internal selected-K teacher-forcing · E4/E7 · T4 ×2

Chỉ đo trên **3.413 QA internal test**, không chạy official, không train/reselect checkpoint.
Targets: **8, 16, 32, 64, 76, 128, 153, 256, 512**. Validation predictions chỉ được dùng để calibrate λ;
không chạy VLM trên train/validation. E4 dùng raw params của E3; E7 dùng E6 từ ZIP.

Notebook đo NLL tại selected K thật, giữ nguyên frozen baseline VLM + LoRA, original RoPE và global
stable Layer17 top-K. **Tự sinh baseline full-1536 một lần/QA**, lưu nguyên `generated_ids`, bỏ terminal EOS
trừ câu rỗng. Mọi phép chấm NLL dùng cùng các chuỗi mới này, không dùng GT A hoặc nội suy nhãn.
**Đo lại nll_ref + 7 mốc cho mọi QA**, không ghép NLL cũ với đáp án mới.
Gom trùng `(QA,K)` giữa mọi target/model; đo thêm Fixed K76/K153.

## Inputs bắt buộc

1. `continuous_rd_results.zip` chứa prediction caches/selection/checkpoints của lần chạy trước.
2. Original Generation NLL train: `router_nll.json` + `manifest.json` (+ export.json nếu có), SHA `ee21f865…`.
3. All-splits projected cache đúng E1, như lần train router. Base+LoRA được tải theo pinned revision,
   hoặc cung cấp merged artifact đã kiểm tra. Không cần original generated_ids.
4. **Tùy chọn:** original `target_last_layer17/targets.npy`, `samples.jsonl`, `manifest.json`.
   Nếu thiếu, tính lại last-prompt Layer17 mean-head attention trên 3.413 QA internal, dùng chung cho mọi model.

Bật **Internet + T4×2**. Không cần original references/ranking để chạy chế độ mặc định `regenerate_internal`.
Mỗi GPU giữ một VLM và một shard công việc; cached features đọc qua CPU memmap, NLL head được chunk
để tránh tensor `[batch, sequence, 92553]`. Mặc định generation batch4 và NLL batch4 mỗi GPU.
Với ZIP seed42 hiện tại: **3.413 baseline generations + 75.202 NLL examples** (chưa tính parity probes).
Đây là số mẫu, không phải số batch; hai GPU chạy shard song song, mỗi GPU chỉ load VLM một lần.

Output: `summary.csv`, `allocation.csv`, `measurements.csv`, `pareto.png/pdf/svg`, `pareto_cvar95.png`,
`full_answers/predictions.jsonl`, fresh labels, calibration/provenance/parity reports và journals để resume.
Oracle là hindsight **K7 Lagrangian** trên nhãn mới,
không phải dense oracle hay chứng nhận global constrained optimum.
'''

CONFIG='''import os,sys,subprocess,shutil,json
from pathlib import Path
import torch
import pandas as pd
from IPython.display import display,Image,FileLink

RESULT_ZIP = ''              # auto-find continuous_rd_results.zip if blank
GENERATION_NLL = ''          # original train router_nll.json, NOT official NLL
REFERENCE_MODE = 'regenerate_internal'  # generate baseline once/QA, remeasure ALL labels
REFERENCES_INPUT = ''        # used ONLY by optional REFERENCE_MODE='original'
TARGET_INPUT = ''            # optional original ranking; if missing, recompute internal Layer17
PROJECTED_CACHE_INPUT = ''   # all-splits projected cache
BASE_INPUT = ''              # optional pinned local base model
MERGED_MODEL_INPUT = ''      # optional already merged artifact with manifest.json
RESUME_ROOT = ''             # previous selected-K output folder, unpacked
SEED = 42
TARGETS = (8,16,32,64,76,128,153,256,512)
GPU_COUNT = 2
NLL_BATCH_SIZE = 4           # per GPU; preserves original FP16 decoder / FP32 logits
GENERATION_BATCH_SIZE = 4    # per GPU; greedy full-1536 baseline, max512 new tokens
PARITY_ATOL = 0.002
PARITY_RTOL = 0.002
RUN_PREFLIGHT_ONLY = False   # fresh mode creates references/ranking first, then checks NLL batch parity
OUTPUT = Path('/kaggle/working/continuous_rd_internal_fresh_9targets')
WORK = Path('/kaggle/tmp/continuous_rd_selected_k_work')
if torch.cuda.device_count()<GPU_COUNT:
    raise RuntimeError('Select Kaggle T4 x2; GPU_COUNT may explicitly be 1 if needed')
if RESUME_ROOT and not OUTPUT.exists():
    shutil.copytree(RESUME_ROOT,OUTPUT)
OUTPUT.mkdir(parents=True,exist_ok=True)
WORK.mkdir(parents=True,exist_ok=True)
if not RESULT_ZIP:
    found=list(Path('/kaggle/input').rglob('continuous_rd_results.zip'))
    if len(found)!=1:raise ValueError(f'Set RESULT_ZIP explicitly: {found}')
    RESULT_ZIP=str(found[0])
if not GENERATION_NLL:
    from internvl_router_crb.data import discover
    GENERATION_NLL=str(discover('','router_nll.json','reference_source','full_generation'))
if not os.environ.get('HF_TOKEN'):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ['HF_TOKEN']=UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        pass
print('Internal only; frozen routers; fresh baseline references. Targets:',TARGETS)
'''

PLAN='''# Read only cached predictions. Recompute validation lambda for all nine targets.
subprocess.run([sys.executable,str(SOURCE/'run_selected_k.py'),'plan','--zip',RESULT_ZIP,
    '--nll',GENERATION_NLL,'--output',str(OUTPUT),'--seed',str(SEED),'--targets',*map(str,TARGETS)],check=True)
plan=json.loads((OUTPUT/'plan.json').read_text())
display(pd.DataFrame(plan['checkpoints']).T)
print('Internal QA:',plan['qa_count'],'Off-grid selected/Fixed jobs:',plan['unique_forward_jobs'])
if REFERENCE_MODE=='regenerate_internal':
    print('Baseline generations:',plan['fresh_baseline_generations'],'Fresh NLL examples:',plan['fresh_nll_jobs'])
    print('Old NLL values are NOT used for quality; fresh ref/K7 measured once and shared by all variants.')
'''

PREP='''subprocess.run([sys.executable,str(SOURCE/'run_selected_k.py'),'prepare','--output',str(OUTPUT),
    '--references',REFERENCES_INPUT,'--target-input',TARGET_INPUT,'--projected',PROJECTED_CACHE_INPUT,
    '--base',BASE_INPUT,'--merged',MERGED_MODEL_INPUT,'--work',str(WORK),'--gpus',str(GPU_COUNT),
    '--batch-size',str(NLL_BATCH_SIZE),'--parity-atol',str(PARITY_ATOL),'--parity-rtol',str(PARITY_RTOL),
    '--reference-mode',REFERENCE_MODE,'--generation-batch-size',str(GENERATION_BATCH_SIZE)],check=True)
spec=json.loads((OUTPUT/'execution_spec.json').read_text())
print('Unique jobs per GPU:',[len(x) for x in spec['partitions']])
from selected_k_eval.runtime import batch_jobs
print('NLL batch forwards per GPU (excluding parity):',[len(batch_jobs(p,spec['batch_size'])) for p in spec['partitions']])
if spec.get('reference_mode')=='regenerate_internal':
    import math
    print('Baseline generation batches per GPU:',[math.ceil(len({i for i,k in p})/spec['generation_batch_size']) for p in spec['partitions']])
'''

RUN='''from selected_k_eval.runtime import launch
launch(OUTPUT,preflight_only=RUN_PREFLIGHT_ONLY)
for rank in range(GPU_COUNT):
    parity=json.loads((OUTPUT/f'gpu_{rank}'/'preflight.json').read_text())
    print('GPU',rank,'parity passed:',parity['passed'])
if RUN_PREFLIGHT_ONLY:
    print('Preflight only. Set RUN_PREFLIGHT_ONLY=False and rerun this cell for the complete measurement.')
'''

REPORT='''if not RUN_PREFLIGHT_ONLY:
    subprocess.run([sys.executable,str(SOURCE/'run_selected_k.py'),'finalize','--output',str(OUTPUT)],check=True)
    summary=pd.read_csv(OUTPUT/'summary.csv')
    display(summary[['experiment','target','mean_k','mean_prefill_tflops','deg_pct','cvar95_pct','evaluation_source']])
    display(Image(filename=str(OUTPUT/'pareto.png')))
    display(Image(filename=str(OUTPUT/'pareto_cvar95.png')))
    archive=shutil.make_archive('/kaggle/working/continuous_rd_internal_fresh_9targets','zip',OUTPUT)
    display(FileLink(archive))
    display(FileLink(str(OUTPUT/'summary.csv')))
else:
    print('No Pareto emitted until all required unique (QA,K) measurements are present.')
'''


def build():
    files=sources()
    for name in ('bootstrap.py','run_selected_k.py','plot_from_zip.py'):
        files[name]=(HERE/name).read_text(encoding='utf8')
    for directory in ('rd_router','selected_k_eval','selected_tests'):
        for p in (HERE/directory).glob('*.py'):
            files[f'{directory}/{p.name}']=p.read_text(encoding='utf8')
    files['router_kaggle.py']=(ROOT/'drivelm_analysis/router_kaggle.py').read_text(encoding='utf8')
    files={n:s.replace('\r\n','\n').lstrip('\ufeff') for n,s in files.items()}
    for name,code in files.items():
        if name.endswith('.py'):compile(code,name,'exec')
    payload=json.dumps(files,sort_keys=True,ensure_ascii=False).encode()
    sha=hashlib.sha256(payload).hexdigest();encoded=base64.b64encode(zlib.compress(payload,9)).decode()
    setup=f'''import os,sys,json,hashlib,base64,zlib,subprocess,tempfile,importlib.metadata
from pathlib import Path
os.environ.update(USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
SOURCE=Path('/kaggle/tmp/selected_k_source_{sha[:12]}');SOURCE.mkdir(parents=True,exist_ok=True)
payload=zlib.decompress(base64.b64decode({encoded!r}))
assert hashlib.sha256(payload).hexdigest()=={sha!r}
for name,content in json.loads(payload).items():
    target=SOURCE/('_vendor/'+name if name.startswith(('internvl_','drivevqa_eval/')) else name)
    target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(content.encode('utf8'))
(SOURCE/'_vendor'/'bundle-v2.json').write_text('{{"revision":"cc60b773698c4d95705acb7632256f105105967a"}}')
versions={{n:importlib.metadata.version(n) for n in ('torch','torchvision')}}
with tempfile.TemporaryDirectory() as d:
    c=Path(d)/'cuda.txt';c.write_text(''.join(n+'=='+v+'\\n' for n,v in versions.items()))
    subprocess.run([sys.executable,'-m','pip','install','-c',str(c),
        '-r',str(SOURCE/'_vendor'/'internvl_router_reg'/'requirements.txt'),'pandas','scipy','matplotlib','pytest'],check=True)
assert all(importlib.metadata.version(n)==v for n,v in versions.items()),'Kaggle CUDA packages changed'
sys.path.insert(0,str(SOURCE))
from bootstrap import activate
activate()
print('Selected-K source build:',{sha!r})
'''
    checks="subprocess.run([sys.executable,'-m','pytest',str(SOURCE/'selected_tests'),'-q'],cwd=SOURCE,check=True)\n"
    content=[INTRO,setup,checks,CONFIG,'## 1 · Bind ZIP predictions to the exact internal split',PLAN,
        '## 2 · Verify cache and prepare frozen VLM; no original generated_ids required',PREP,
        '## 3 · Two GPUs: baseline generation → ranking → all NLL; resume by batch',RUN,
        '## 4 · Measured E1–E7, Fixed K and Oracle · internal Pareto',REPORT]
    cells=[]
    for i,source in enumerate(content):
        md=i==0 or source.startswith('## ')
        cell=dict(id=f'selected-k-{i}',cell_type='markdown' if md else 'code',metadata={},source=source.splitlines(keepends=True))
        if not md:compile(source,cell['id'],'exec');cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    notebook=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'),
        language_info=dict(name='python'),kaggle=dict(accelerator='nvidiaTeslaT4',isInternetEnabled=True)))
    path=HERE/'kaggle_internal_selected_k_e4_e7.ipynb'
    path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    (HERE/'selected_k_build_manifest.json').write_text(json.dumps(dict(source_sha=sha,
        files={name:hashlib.sha256(code.encode()).hexdigest() for name,code in files.items()}),indent=2)+'\n')
    print(path,path.stat().st_size,'bytes')


if __name__=='__main__':build()
