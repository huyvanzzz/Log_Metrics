"""Build a standalone notebook carrying the audited baseline, RD code and tests."""
import base64
import hashlib
import json
from pathlib import Path
import zlib
from bootstrap import HERE,sources

INTRO='''# Continuous RD Router · E1–E7 · Kaggle T4 ×2

Notebook tự chứa source đã ghim, không cần push code lên GitHub. Bật Internet và **T4 ×2**.
Hai worker train hai model độc lập; batch 64, FP32, 10 epochs và seed giữ nguyên E1.
Mặc định một seed pilot; đặt `SEEDS=(42,43,44)` cho ba seed.

Gắn các dataset đã giải nén:
1. Generation NLL **34,138 QA**, `router_nll.json` + `manifest.json` + `export.json`,
   SHA `ee21f865…93ca5a` (Layer 17 full-generation reference). **Không dùng root router_nll hoặc GT NLL.**
2. All-splits projected cache, cùng cache E1 (`internvl-cache-connector`).
3. Khi chạy official: attention Layer 17 đủ **16,817 QA** (`attention-internvl`).
4. Có thể gắn prepared CRB train folder gồm pooled.npy, pooled.json, dataset.npz, embedding.npy,
   vocab.npy, manifest.json, inputs_meta.json; notebook sẽ bind QA IDs với NLL đã xác minh.

E1/E2/E3/E5/E6 là 5 checkpoint types. E4 dùng E3, E7 dùng E6. Utility gamma được chọn
chỉ bằng validation với cùng sweep cho E5/E6; E1–E7 dùng cùng checkpoint criterion.
Calibration trên validation rồi freeze lambda sang test. Dense quality để null cho tới generation thật.
C1 interpolation chỉ là control policy, không tạo nhãn train.

Official generation mặc định tắt vì cần model, attention, thời gian GPU và Java cho evaluator.
Bật để chạy cùng pipeline greedy 512, stable global top-K, official DriveVQA scorer đã ghim.
Pilot generation chỉ để kiểm tra pipeline; không dùng để chọn gamma/variant/checkpoint.
Selected-K teacher-forcing và 6 intermediate-budget measurements chưa được tích hợp trong bản này.
'''

CONFIG='''from pathlib import Path
import os, shutil, subprocess, sys, json
import torch
import pandas as pd
from IPython.display import display, FileLink
from rd_router.scheduler import run_jobs
from rd_router import TRAIN_TYPES

GENERATION_NLL = ''
PROJECTED_CACHE_INPUT = ''
FEATURE_INPUT = ''  # prepared CRB train directory; not a raw projected cache
BASE_INPUT = ''
PROMPT_ATTENTION_INPUT = ''
PREPARED_INPUT = ''
RESUME_ROOT = ''  # entire previous continuous_rd output, unpacked
SEEDS = (42,)     # pilot; final study: (42,43,44)
GAMMAS = (0.01,0.05,0.1,0.25,0.5,1.0)  # same sweep for E5/E6
SELECTION = 'allocation'  # or legacy_mse, consistently for every model
TARGETS = (64,76,153)
RUN_OFFICIAL = False
OFFICIAL_EXPERIMENTS = tuple(f'rd_e{i}' for i in range(1,8))
OFFICIAL_TARGETS = (64,76)
OFFICIAL_SEEDS = (42,)
OFFICIAL_PILOT_COUNT = 0  # 0=full; e.g.128=unscored pipeline pilot
BENCH_BATCH = 8          # use 1 for a batch=1 runtime comparison in a separate output
OUTPUT = Path('/kaggle/working/continuous_rd')
WORK = Path('/kaggle/tmp/continuous_rd_data')
TRAIN = WORK/'train'
TEST = WORK/'official'
NGPU = min(2,torch.cuda.device_count())
if not NGPU:
    raise RuntimeError('Enable GPU in Kaggle settings')
if len(SEEDS)==1:
    print('ONE-SEED PILOT: results are not multi-seed evidence')
if RESUME_ROOT:
    previous=Path(RESUME_ROOT)
    if previous.resolve()!=OUTPUT.resolve():
        shutil.copytree(previous,OUTPUT,dirs_exist_ok=True)
OUTPUT.mkdir(parents=True,exist_ok=True)
WORK.mkdir(parents=True,exist_ok=True)
if not os.environ.get('HF_TOKEN'):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ['HF_TOKEN']=UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        pass
print('GPUs',NGPU,'Source',SOURCE,'Output',OUTPUT)
'''

PREP='''# Prepare once; every run uses the identical frozen features, QA IDs and split.
from internvl_router_crb.data import train_inputs
from internvl_router_crb.reference import SPLIT
from rd_router.data import bind_ids,Inputs
records,_=train_inputs(GENERATION_NLL,SPLIT)
if FEATURE_INPUT:
    TRAIN=Path(FEATURE_INPUT)
    # Mounted Kaggle data are read-only. Keep payloads mounted, copy lightweight
    # files and link large .npy files into writable scratch for the QA receipt.
    source=TRAIN
    TRAIN=WORK/'train';TRAIN.mkdir(parents=True,exist_ok=True)
    for name in ('dataset.npz','embedding.npy','vocab.npy','pooled.npy','pooled.json','manifest.json','inputs_meta.json'):
        src=source/name
        if not src.is_file(): raise FileNotFoundError(src)
        dst=TRAIN/name
        if not dst.exists(): dst.symlink_to(src)
    bind_ids(TRAIN,records)
else:
    subprocess.run([sys.executable,str(SOURCE/'run.py'),'prepare','--work',str(TRAIN),
        '--nll',GENERATION_NLL,'--projected',PROJECTED_CACHE_INPUT,'--base',BASE_INPUT],check=True)
check=Inputs(TRAIN,'cpu')
print('Data fingerprint',check.fingerprint,'splits',[len(x) for x in check.rows])
del check,records
# Keep metadata required to verify official preparation and resume.
shutil.copyfile(TRAIN/'inputs_meta.json',OUTPUT/'inputs_meta.json')
'''

FIT='''# One variant/gamma job per GPU. Each job resumes at a completed epoch.
jobs=[]
RUNS={}
for seed in SEEDS:
    paths=[]
    for experiment in TRAIN_TYPES:
        for gamma in (GAMMAS if experiment in ('rd_e5','rd_e6') else (0.,)):
            run=OUTPUT/f'seed_{seed}'/f'{experiment}_g{gamma:g}'
            paths.append(str(run))
            jobs.append(['train','--data',str(TRAIN),'--output',str(run),'--experiment',experiment,
                '--gamma',str(gamma),'--seed',str(seed),'--selection',SELECTION,'--device','cuda:0'])
    RUNS[seed]=paths
run_jobs(jobs,SOURCE,OUTPUT/'train_logs',NGPU)
# Validation-only selection is completed BEFORE opening test predictions.
for seed,paths in RUNS.items():
    selected=OUTPUT/f'seed_{seed}'/'selection.json'
    subprocess.run([sys.executable,str(SOURCE/'run.py'),'select','--runs',*paths,'--output',str(selected)],check=True)
    display(pd.DataFrame(json.loads(selected.read_text())['selected']).T)
'''

EVAL='''jobs=[]
for seed in SEEDS:
    jobs.append(['evaluate','--data',str(TRAIN),'--selection',str(OUTPUT/f'seed_{seed}'/'selection.json'),
        '--output',str(OUTPUT/f'seed_{seed}'/'offline'),'--device','cuda:0','--targets',*map(str,TARGETS)])
run_jobs(jobs,SOURCE,OUTPUT/'evaluation_logs',NGPU)
tables=[pd.read_csv(OUTPUT/f'seed_{s}'/'offline'/'summary.csv') for s in SEEDS]
summary=pd.concat(tables,ignore_index=True)
summary.to_csv(OUTPUT/'summary_all_seeds.csv',index=False)
display(summary[(summary.split=='test') & (summary['mode']=='mean_k')][
    ['experiment','seed','target','mean_k','mean_prefill_tflops','deg_pct','cvar95_pct','evaluation_source']])
stats=summary.groupby(['experiment','target','mode','split'])[['mean_k','mean_prefill_tflops','deg_pct','cvar95_pct']].agg(['mean','std'])
stats.to_csv(OUTPUT/'mean_std.csv')
display(stats)
'''

OFFICIAL='''if RUN_OFFICIAL:
    subprocess.run([sys.executable,str(SOURCE/'run.py'),'prepare-official','--work',str(TEST),
        '--trained-inputs',str(OUTPUT),'--projected',PROJECTED_CACHE_INPUT,'--attention',PROMPT_ATTENTION_INPUT,
        '--base',BASE_INPUT,'--prepared',PREPARED_INPUT],check=True)
    jobs=[]
    for seed in OFFICIAL_SEEDS:
        if seed not in SEEDS: raise ValueError('Official seed must have trained/selected models')
        for experiment in OFFICIAL_EXPERIMENTS:
            for target in OFFICIAL_TARGETS:
                dest=OUTPUT/f'seed_{seed}'/'official'/f'{experiment}_k{target}_b{BENCH_BATCH}_pilot{OFFICIAL_PILOT_COUNT}'
                subprocess.run([sys.executable,str(SOURCE/'run.py'),'route','--work',str(TEST),
                    '--selection',str(OUTPUT/f'seed_{seed}'/'selection.json'),'--offline',str(OUTPUT/f'seed_{seed}'/'offline'),
                    '--output',str(dest),'--experiment',experiment,'--target',str(target),'--device','cuda:0'],check=True)
                jobs.append(['generate','--work',str(TEST),'--output',str(dest),'--batch-size',str(BENCH_BATCH),
                    '--pilot-count',str(OFFICIAL_PILOT_COUNT)])
    run_jobs(jobs,SOURCE,OUTPUT/'generation_logs',NGPU)
    if not OFFICIAL_PILOT_COUNT:
        if shutil.which('java') is None:
            subprocess.run(['apt-get','update','-qq'],check=True)
            subprocess.run(['apt-get','install','-y','-qq','openjdk-17-jre-headless'],check=True)
        for args in jobs:
            dest=args[args.index('--output')+1]
            subprocess.run([sys.executable,str(SOURCE/'run.py'),'score','--output',dest],check=True)
else:
    print('Official generation disabled. Dense quality remains prediction_only/null.')
'''

EXPORT='''# Preserve the entire output (including batch journals) for resume.
from rd_router.reporting import plots
plots(OUTPUT)
archive=shutil.make_archive('/kaggle/working/continuous_rd_results','zip',OUTPUT)
display(FileLink(archive))
display(FileLink(str(OUTPUT/'summary_all_seeds.csv')))
'''


def build():
    files=sources()
    local={p.relative_to(HERE).as_posix():p.read_text(encoding='utf8') for p in HERE.rglob('*.py')
           if not any(x in p.relative_to(HERE).parts for x in ('_vendor','runs','__pycache__'))}
    files.update(local)
    for name,code in files.items():
        if name.endswith('.py'):compile(code,name,'exec')
    payload=json.dumps(files,ensure_ascii=False,sort_keys=True).encode()
    sha=hashlib.sha256(payload).hexdigest()
    encoded=base64.b64encode(zlib.compress(payload,9)).decode()
    setup=f'''import base64,zlib,json,hashlib,os,sys,subprocess,tempfile,importlib.metadata
from pathlib import Path
os.environ.update(USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
SOURCE=Path('/kaggle/tmp/continuous_rd_source_{sha[:12]}')
SOURCE.mkdir(parents=True,exist_ok=True)
payload=zlib.decompress(base64.b64decode({encoded!r}))
assert hashlib.sha256(payload).hexdigest()=={sha!r}
files=json.loads(payload)
for name,content in files.items():
    p=SOURCE/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(content.encode('utf8'))
# run.py's bootstrap can use these bundled packages directly without Git/network.
(SOURCE/'_vendor').mkdir(exist_ok=True)
for name,content in files.items():
    if name.startswith(('internvl_','drivevqa_eval/')):
        p=SOURCE/'_vendor'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(content.encode('utf8'))
(SOURCE/'_vendor'/'bundle-v2.json').write_text('{{"revision":"cc60b773698c4d95705acb7632256f105105967a"}}')
cuda_versions={{n:importlib.metadata.version(n) for n in ('torch','torchvision')}}
with tempfile.TemporaryDirectory() as tmp:
    constraint=Path(tmp)/'constraints.txt'
    constraint.write_text(''.join(n+'=='+v+'\\n' for n,v in cuda_versions.items()))
    subprocess.run([sys.executable,'-m','pip','install','-c',str(constraint),
        '-r',str(SOURCE/'_vendor'/'internvl_router_reg'/'requirements.txt'),'scipy','pytest','pandas','matplotlib'],check=True)
if any(importlib.metadata.version(n)!=v for n,v in cuda_versions.items()):
    raise RuntimeError('Kaggle CUDA packages changed; restore runtime')
sys.path.insert(0,str(SOURCE))
from bootstrap import activate
activate()
print('Embedded source build',{sha!r})
'''
    verify="""# Exact CPU baseline parity + finite gradients + five short train runs + resume.
subprocess.run([sys.executable,'-m','pytest',str(SOURCE/'tests'),'-q'],cwd=SOURCE,check=True)
"""
    content=[INTRO,setup,verify,CONFIG,'## Prepare verified E1 inputs',PREP,
             '## Train five checkpoint types; validation gamma sweep',FIT,
             '## E1–E7 offline evaluation; validation-frozen lambda',EVAL,
             '## Optional official generation on two GPUs',OFFICIAL,
             '## Export results and plots',EXPORT]
    cells=[]
    for i,source in enumerate(content):
        md=i==0 or source.startswith('## ')
        cell=dict(cell_type='markdown' if md else 'code',id=f'rd-{i}',metadata={},source=source.splitlines(keepends=True))
        if not md:
            compile(source,f'rd-{i}','exec');cell.update(outputs=[],execution_count=None)
        cells.append(cell)
    nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
            language_info=dict(name='python'),kaggle=dict(accelerator='nvidiaTeslaT4',isInternetEnabled=True)))
    path=HERE/'kaggle_continuous_rd_e1_e7.ipynb'
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    (HERE/'build_manifest.json').write_text(json.dumps(dict(source_sha=sha,files={k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()}),indent=2)+'\n')
    print(path, path.stat().st_size,'bytes')


if __name__=='__main__':build()
