"""Build T2a E1 Soft-BCE/MSE training + pinned official generation notebook."""
import json
from build_router_supervision_notebook import ROOT,PREP,payload_files
from build_router_spatial_notebook import setup_cell
from build_router_e1_153 import PREFLIGHT

OUTPUT=ROOT/'notebooks/kaggle_router_layer17_t2a_e1_official.ipynb'

INTRO="""# T2a E1 · Official DriveVQA · Soft-BCE và MSE

Chạy trên **Internet + T4 ×2**. T2a dùng target degradation NLL sau isotonic smoothing giảm dần,
giữ nguyên E1 CurveRouter MP4. Hai loss: Soft-BCE trên logits và MSE trên sigmoid(logits).
Mọi model mới có seed 42, batch 64, 10 epoch, AMP; chọn best bằng validation original-degradation B=64.
MSE dùng cùng target [0,1], không regression raw logits vào degradation.

**Input bắt buộc:** Generation NLL train Layer 17; projected cache all-splits; official prompt attention
Layer 17 cho 16.817 QA; base model/adapter tự chuẩn bị như notebook trước. Có thể đặt HF_TOKEN trong Secrets.
`FEATURE_INPUT` nhận supervision_features cũ để bỏ qua frozen feature preparation.

**Dùng lại Soft-BCE:** mặc định tìm T2a E1 trong supervision_layer17.zip hoặc output đã giải nén dưới /kaggle/input.
Nếu tìm đúng một model sẽ import best checkpoint, kiểm tra method/loss/split/frozen features.
Nếu không tìm thấy sẽ train cả hai model song song. Có nhiều ứng viên thì đặt đường dẫn rõ.
`BCE_CHECKPOINT_INPUT=''` buộc train lại BCE; đường dẫn ZIP hoặc thư mục model để import rõ.
MSE chưa có trong run cũ nên train mới; không chuyển checkpoint BCE thành MSE.

Sau train/import: chuẩn bị official inputs đúng checksum; route E1 với allocator TFLOPs cũ, mean K≈64
chỉ từ prediction, không cần NLL official. Top-K theo original Layer 17, giữ nguyên thứ tự token.
Generate từng variant bằng **hai GPU**, greedy đến EOS hoặc 512 token, checkpoint batch để resume.
Score bằng drivevqa_eval đã ghim: ACC 7.525 QA, language metrics theo pipeline official 16.817 QA.

Giữ đầy đủ output (kể cả batches) khi resume. Output mới `t2a_official_layer17`.
Không chọn loss hoặc checkpoint bằng official scores. Dùng test để báo cáo cả hai variant.
"""

CONFIG="""if 'BUILD_ID' not in globals():
    raise RuntimeError('Run setup first')
import os,gc,shutil,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from IPython.display import display,FileLink
from internvl_benchmark.store import digest,read_json
from internvl_router_crb.data import prepare_train,train_inputs,discover,NLL_SHA,prepare_test
from internvl_router_crb.reference import SPLIT
from internvl_router_reg.state import execution_identity
from internvl_router_supervision.experiment import atomic_json
from internvl_router_supervision.targets import K,degradation
from internvl_router_supervision.official import import_t2a,route,score

GENERATION_NLL=''
PROJECTED_CACHE_INPUT=''
PROMPT_ATTENTION_INPUT=''
BASE_INPUT=''
PREPARED_INPUT=''
FEATURE_INPUT=''
SAVE_FEATURES=False
RESUME_ROOT=''              # only output from THIS notebook, with batch journals
BCE_CHECKPOINT_INPUT='auto' # 'auto', explicit ZIP/model folder, or '' to train BCE from scratch
VARIANTS=('soft_bce','mse')
RUN_OFFICIAL=True
TARGET_MEAN_K=64
BENCH_BATCH=8
SEED=42
EPOCHS=10
BATCH_SIZE=64
if torch.cuda.device_count()<2:
    raise RuntimeError('Select Kaggle T4 x2')
if not VARIANTS or len(set(VARIANTS))!=len(VARIANTS) or not set(VARIANTS)<={'soft_bce','mse'}:
    raise ValueError('Choose soft_bce and/or mse')
if not 8<=TARGET_MEAN_K<=512:
    raise ValueError('Budget outside [8,512]')
if not os.environ.get('HF_TOKEN'):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ['HF_TOKEN']=UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        pass
TRAIN,TEST=WORK/'train',WORK/'official'
OFFICIAL=OUTPUT_ROOT/'official'
for p in (TRAIN,TEST,OUTPUT_ROOT,OFFICIAL):
    p.mkdir(parents=True,exist_ok=True)
if RESUME_ROOT:
    old=Path(RESUME_ROOT)
    if not (old/'version.json').is_file():
        raise ValueError('Resume root needs version.json from this notebook')
    if old.resolve()!=OUTPUT_ROOT.resolve():
        if any(OUTPUT_ROOT.rglob('best.pt')):
            raise ValueError('Resume into a fresh output folder')
        shutil.copytree(old,OUTPUT_ROOT,dirs_exist_ok=True)
version=dict(build=BUILD_ID,runtime=execution_identity('benchmark'),budget=TARGET_MEAN_K)
if (OUTPUT_ROOT/'version.json').exists() and read_json(OUTPUT_ROOT/'version.json')!=version:
    raise ValueError('Build/runtime/budget changed; use fresh output')
for p in (OUTPUT_ROOT,TRAIN,TEST):
    atomic_json(p/'version.json',version)
print('Output:',OUTPUT_ROOT)
"""

TRAINING="""from internvl_router_supervision.runner import launch
from internvl_router_supervision.official import load_t2a
if BCE_CHECKPOINT_INPUT=='auto':
    found=list(Path('/kaggle/input').rglob('supervision_layer17.zip'))
    for p in Path('/kaggle/input').rglob('job.json'):
        try:
            j=read_json(p)
            if j['mode']=='E1' and j['spec']['method']=='T2a' and j['spec'].get('loss','soft_bce')=='soft_bce':
                found.append(p.parent)
        except (KeyError,ValueError):
            continue
    if len(found)>1:
        raise ValueError(f'Multiple BCE candidates; set BCE_CHECKPOINT_INPUT explicitly: {found}')
    BCE_CHECKPOINT_INPUT=str(found[0]) if found else ''
    print('Existing BCE:',BCE_CHECKPOINT_INPUT or 'not found; train from scratch')
expected_dataset=read_json(TRAIN/'supervision_identity.json')
if BCE_CHECKPOINT_INPUT and 'soft_bce' in VARIANTS:
    folder=OUTPUT_ROOT/'models/soft_bce'
    if not (folder/'best.pt').exists():
        import_t2a(BCE_CHECKPOINT_INPUT,folder,'soft_bce')
    probe,epoch=load_t2a(folder,expected_dataset,'soft_bce',device='cpu')
    del probe
    print('Verified imported BCE, best epoch',epoch)
jobs=[]
for loss in VARIANTS:
    folder=OUTPUT_ROOT/'models'/loss
    if loss=='soft_bce' and (folder/'import.json').exists():
        continue
    cfg=dict(epochs=EPOCHS,batch_size=BATCH_SIZE,eval_batch=128,lr=1e-4,weight_decay=.05,gamma=.9,
             budget=TARGET_MEAN_K,eval_budgets=[32,64,128],oracle_seconds=180,require_exact_oracle=True,
             batch_group='template_id',pairs=4,quality_input='',quality_cohort=False,
             full_correct_cohort=False,vision_shuffle=False,implementation_revision='supervision-v2')
    jobs.append(dict(id=f'models/{loss}',spec=dict(stage=1,method='T2a',loss=loss),seed=SEED,mode='E1',config=cfg))
atomic_json(OUTPUT_ROOT/'selected_jobs.json',jobs)
from internvl_router_supervision.selfcheck import run
run()
launch(jobs,TRAIN,OUTPUT_ROOT,SOURCE,2)
for loss in VARIANTS:
    print(loss,OUTPUT_ROOT/'models'/loss/'best.pt')
"""

OFFICIAL_PREP="""if RUN_OFFICIAL:
    reader=prepare_test(TEST,OUTPUT_ROOT,PROJECTED_CACHE_INPUT,PROMPT_ATTENTION_INPUT,BASE_INPUT,
                        PREPARED_INPUT,str(TRAIN/'merged') if (TRAIN/'merged').exists() else '')
    from internvl_router_crb.benchmark import plan
    for loss in VARIANTS:
        name='T2a_'+loss
        folder=OFFICIAL/name
        classes=route(TEST,OUTPUT_ROOT/'models'/loss,folder,loss,TARGET_MEAN_K,expected_dataset)
        plan(TEST,OFFICIAL,reader,name,classes,BENCH_BATCH,digest(OUTPUT_ROOT/'models'/loss/'best.pt'))
        print(name,read_json(folder/'lambda.json'))
    gc.collect()
    torch.cuda.empty_cache()
"""

GENERATE="""if RUN_OFFICIAL:
    from internvl_router_crb.parallel import parallel_generate
    results=[]
    for loss in VARIANTS:
        name='T2a_'+loss
        parallel_generate(TEST,OFFICIAL,SOURCE,max_gpus=2,name=name)
        scores=score(TEST,OFFICIAL,name,OUTPUT_ROOT/'models'/loss/'best.pt')
        results.append(dict(loss=loss,mean_k=scores['mean_k'],total_tflops=scores['total_tflops'],
                            ACC=scores['acc']['overall']['acc'],**scores['metrics_display']))
        pd.DataFrame(results).to_csv(OUTPUT_ROOT/'official_summary.csv',index=False)
        display(pd.DataFrame(results))
    # Compact archive excludes batch journals; use the complete Kaggle Output for RESUME_ROOT.
    from internvl_router_crb.runner import bundle
    display(FileLink(str(bundle(OUTPUT_ROOT,'test'))))
"""


def build():
    base=json.loads((ROOT/'notebooks/kaggle_router_layer17_train_four.ipynb').read_text(encoding='utf8'))
    setup=setup_cell(base,payload_files(),'t2a_official',('internvl_router_crb','internvl_router_supervision',
                      'router_reference_experiment','router_oracle','router_kaggle','drivevqa_eval'))
    setup+="\nsubprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','scipy==1.14.1'],check=True)\n"
    preflight='if RUN_OFFICIAL:\n'+'\n'.join('    '+s for s in PREFLIGHT.splitlines())
    sources=[INTRO,setup,CONFIG,'## 1 · Frozen training input và isotonic target',PREP,
             '## 2 · Import BCE hoặc train hai loss · không dùng official labels',TRAINING,
             '## 3 · Kiểm tra scorer và generation protocol',preflight,
             '## 4 · Official input, calibration và top-K selection',OFFICIAL_PREP,
             '## 5 · Generation trên hai GPU và official scoring',GENERATE]
    base['cells']=[]
    for i,source in enumerate(sources):
        md=i==0 or source.startswith('## ')
        cell=dict(id=f't2a-official-{i}',cell_type='markdown' if md else 'code',metadata={},
                  source=(source.strip()+'\n').splitlines(True))
        if not md:
            compile(source,cell['id'],'exec')
            cell.update(execution_count=None,outputs=[])
        base['cells'].append(cell)
    OUTPUT.write_text(json.dumps(base,ensure_ascii=False,indent=1)+'\n',encoding='utf8')


if __name__=='__main__':
    build()
