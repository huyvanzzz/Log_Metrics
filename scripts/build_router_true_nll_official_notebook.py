"""Package a no-router, true-generation-NLL official test on Kaggle T4 x2."""
import json
from pathlib import Path

from build_router_e1_153 import ROOT,source_files,PREFLIGHT
from build_router_spatial_notebook import setup_cell
from build_router_test_generation_nll_notebook import PREPARE as OFFICIAL_INPUTS

OUTPUT = ROOT/'notebooks/kaggle_router_layer17_true_nll_official.ipynb'

INTRO = """# True NLL oracle · Official DriveVQA · Không train router

Notebook dùng trực tiếp **NLL đã đo cho từng official QA** để chọn K, rồi **generate đáp án mới**
với K đó và chấm official DriveVQA. Không khởi tạo, train hoặc load checkpoint router.

Gắn các dataset sau, bật **Internet + T4 ×2**, rồi Run All:

1. [Generation NLL official](https://www.kaggle.com/datasets/cunmincut/nll-router-generation-16000):
   file `router_nll.json` gồm `nll_ref`, `nll_8`…`nll_512`; giữ manifest/export nếu có.
2. [Projected cache all-splits](https://www.kaggle.com/datasets/huynguyn12123/internvl-cache-connector).
3. [Official prompt attention](https://www.kaggle.com/datasets/huynguyn12123/attention-internvl),
   bản đầy đủ hoặc Layer 17 đã tách, như các notebook official trước.

`NLL_INPUT=''` tự tìm bảng official trong dataset được gắn. Mặc dù tên dataset có “16000”,
notebook kiểm tra **đủ 16.817 QA**, đúng thứ tự, câu hỏi, đáp án và đường dẫn 6 camera;
không gán nhãn “official đầy đủ” cho một tập thiếu dòng. Base/LoRA tải theo revision đã ghim;
đặt Kaggle Secret HF_TOKEN nếu cần. Không cần NLL train, supervision_features hoặc checkpoint router.

**Cách chọn K giống pipeline router:**

`d_true(K) = 1 - exp(-max(nll_K - nll_ref, 0))`.

Dùng trực tiếp vector 7 giá trị này thay cho sigmoid(logits) của router. Chọn K bằng
`argmin_K [d_true(K) + lambda * LLM_prefill_TFLOPs(K)]`, hiệu chỉnh lambda theo predictions/labels đã có
để mean K gần **64**. Đặt `TARGET_MEAN_KS=(32,64,128)` nếu muốn generate ba mức budget.
Chi phí router bằng 0; chi phí đo NLL trước đó không tính vào inference reported ở đây.

Đây là **hindsight oracle theo NLL**, dùng nhãn của chính official set để quyết định K.
NLL được đo trên đáp án full model đã sinh; không phải nhãn tối ưu cho ACC/CIDEr.
Oracle ở đây dùng lambda allocator của pipeline cũ, không phải chứng nhận tối ưu MILP.
Điểm đáp án chỉ biết sau khi generate và score; không diễn giải hình NLL Pareto thành answer accuracy.

Top-K visual vẫn lấy theo attention Layer 17 trên 1.536 token gốc, giữ vị trí/thứ tự nguồn.
Mỗi budget dùng cả hai GPU cho generation: greedy, EOS hoặc tối đa 512 token. Scorer DriveVQA đã ghim,
language metrics trên 16.817 QA và ACC trên 7.525 QA. Không generate lại full model để đo NLL.

Output `/kaggle/working/true_nll_oracle_layer17`: `official_summary.csv`, `nll_validation.json`,
`nll_pareto.png`, allocation/histogram, predictions và scores từng budget.
`RESUME_ROOT` nhận output đầy đủ của chính notebook này (bao gồm batches); ZIP gọn không chứa batch journals.
Không resume bằng output của notebook router khác. Giữ nguyên build, NLL, budget, batch và dependencies.

Baseline official cũ không được chạy lại. Notebook này chỉ chạy các budget NLL oracle đã chọn.
"""

CONFIG = """import os,gc,shutil,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from IPython.display import display,FileLink,Image
from internvl_benchmark.store import atomic_json,atomic_jsonl,digest,read_json,identity
from internvl_router_reg.state import execution_identity
from internvl_router_nll_oracle.official import find_nll,load_nll,allocate,plot_pareto

NLL_INPUT=''                 # router_nll.json or its folder in the attached Kaggle dataset
PROJECTED_CACHE_INPUT=''
PROMPT_ATTENTION_INPUT=''
BASE_INPUT=''
MERGED_MODEL_INPUT=''
PREPARED_INPUT=''
RAW_TEST_INPUT=''
TARGET_MEAN_KS=(64,)          # optional: (32,64,128); each budget generates 16,817 answers
BENCH_BATCH=8
RESUME_ROOT=''               # full true_nll_oracle_layer17 output only
if torch.cuda.device_count()<2:
    raise RuntimeError('Select Kaggle T4 x2')
if (not TARGET_MEAN_KS or len(set(TARGET_MEAN_KS))!=len(TARGET_MEAN_KS)
        or any(type(k) is not int or not 8<=k<=512 for k in TARGET_MEAN_KS)):
    raise ValueError('Choose unique integer mean budgets in [8,512]')
if not os.environ.get('HF_TOKEN'):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ['HF_TOKEN']=UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        pass
WORK.mkdir(parents=True,exist_ok=True)
OUTPUT_ROOT.mkdir(parents=True,exist_ok=True)
if RESUME_ROOT:
    old=Path(RESUME_ROOT)
    if not (old/'version.json').is_file():
        raise ValueError('Resume needs version.json from this notebook')
    if old.resolve()!=OUTPUT_ROOT.resolve():
        if (OUTPUT_ROOT/'version.json').exists():
            raise ValueError('Resume into a fresh output folder')
        shutil.copytree(old,OUTPUT_ROOT,dirs_exist_ok=True)
version=dict(build=BUILD_ID,runtime=execution_identity('benchmark'),budgets=list(TARGET_MEAN_KS),bench_batch=BENCH_BATCH)
if (OUTPUT_ROOT/'version.json').exists() and read_json(OUTPUT_ROOT/'version.json')!=version:
    raise ValueError('Build/runtime/budgets/batch changed; use fresh output')
atomic_json(OUTPUT_ROOT/'version.json',version)
atomic_json(WORK/'version.json',version)
NLL_PATH=find_nll(NLL_INPUT)
print('Measured NLL:',NLL_PATH,'Output:',OUTPUT_ROOT)
"""

PREPARE = OFFICIAL_INPUTS.replace('from router_reference_experiment import generation_nll, run_generation\n','')
PREPARE += """
# Preserve official inputs directly; no router features or training dataset are prepared.
if len(official)!=16817:
    raise ValueError('Expected 16,817 official rows')
for i,(item,(qa,cameras)) in enumerate(zip(official,source,strict=True)):
    expected={'CAM_'+name.upper().replace('-','_'):item['camera_paths'][name] for name in rk.CAMERAS}
    if item['sample_id']!=f'test-{i}' or item['eval_id']!=i or item['question']!=qa['Q'] or item['answer']!=qa['A'] or expected!=cameras:
        raise ValueError(f'Official source mapping differs at row {i}')
atomic_jsonl(WORK/'inputs.jsonl',official)
atomic_json(WORK/'execution.json',dict(model_dir=str(merged),cache=receipt))
nll,nll_audit=load_nll(NLL_PATH,official,model_identity=model_id,attention_sha=reader.manifest['files']['attention.npy'])
if (OUTPUT_ROOT/'nll_validation.json').exists():
    old_audit=read_json(OUTPUT_ROOT/'nll_validation.json')
    if old_audit['canonical_sha256']!=nll_audit['canonical_sha256']:
        raise ValueError('NLL labels changed; use fresh output')
atomic_json(OUTPUT_ROOT/'nll_validation.json',nll_audit)
prompt_lengths=np.array([len(row['input_ids']) for row in official])
np.savez_compressed(OUTPUT_ROOT/'true_nll_inputs.npz',nll=nll,prompt_lengths=prompt_lengths)
print('Verified',len(nll),'official QA; provenance:',nll_audit)
"""

PLAN = """from internvl_router_crb.benchmark import plan
OFFICIAL=OUTPUT_ROOT/'official'
OFFICIAL.mkdir(exist_ok=True)
allocations={}
for budget in TARGET_MEAN_KS:
    name=f'NLL_ORACLE_K{budget}'
    folder=OFFICIAL/name
    folder.mkdir(parents=True,exist_ok=True)
    classes,fit=allocate(nll,prompt_lengths,budget)
    fit.update(nll_sha256=nll_audit['canonical_sha256'],uses_official_labels=True)
    atomic_json(folder/'lambda.json',fit)
    np.savez_compressed(folder/'oracle_allocation.npz',classes=classes,selected_k=np.array([8,16,32,64,128,256,512])[classes])
    plan(WORK,OFFICIAL,reader,name,classes,BENCH_BATCH,nll_audit['canonical_sha256'])
    allocations[name]=fit
display(pd.DataFrame([dict(variant=name,**fit) for name,fit in allocations.items()]))
image_path=plot_pareto(nll,prompt_lengths,allocations,OUTPUT_ROOT)
display(Image(filename=str(image_path)))
gc.collect()
torch.cuda.empty_cache()
"""

GENERATE = """from internvl_router_crb.parallel import parallel_generate
from internvl_router_nll_oracle.official import score
from internvl_router_crb.runner import bundle
results=[]
for budget in TARGET_MEAN_KS:
    name=f'NLL_ORACLE_K{budget}'
    parallel_generate(WORK,OFFICIAL,SOURCE,max_gpus=2,name=name)
    result=score(WORK,OFFICIAL,name)
    results.append(dict(variant=name,target_mean_k=budget,mean_k=result['mean_k'],
                        router_tflops=0.,total_tflops=result['total_tflops'],
                        measured_nll_deg_pct=result['measured_nll_deg_pct'],ACC=result['acc']['overall']['acc'],
                        **result['metrics_display']))
    summary=pd.DataFrame(results)
    summary.to_csv(OUTPUT_ROOT/'official_summary.csv',index=False)
    display(summary)
display(FileLink(str(OUTPUT_ROOT/'official_summary.csv')))
display(FileLink(str(bundle(OUTPUT_ROOT,'test'))))
"""


def payload():
    files = source_files()
    files['internvl_router_crb/__init__.py'] = (ROOT/'internvl_router_crb/__init__.py').read_text(encoding='utf8')
    files['router_kaggle.py'] = (ROOT/'drivelm_analysis/router_kaggle.py').read_text(encoding='utf8')
    for path in sorted((ROOT/'internvl_router_nll_oracle').glob('*.py')):
        files['internvl_router_nll_oracle/'+path.name] = path.read_text(encoding='utf8')
    return files


def build():
    base = json.loads((ROOT/'notebooks/kaggle_router_layer17_train_four.ipynb').read_text(encoding='utf8'))
    setup = setup_cell(base,payload(),'true_nll_oracle',('internvl_router_crb','internvl_router_nll_oracle','router_kaggle','drivevqa_eval'))
    protocol = PREFLIGHT.replace("assert (ARCH['layers'], ARCH['heads'], ARCH['d_model']) == (2,4,256)\n",'')
    protocol = protocol.replace("'Architecture', ARCH", "'Allocation', 'measured true NLL; no router'")
    sources = [INTRO,setup,CONFIG,'## 1 · Pinned scorer và generation protocol',protocol,
               '## 2 · Official cache, model, attention và kiểm tra NLL từng QA',PREPARE,
               '## 3 · NLL oracle allocation và Pareto NLL',PLAN,
               '## 4 · Generate hai GPU và official answer scoring',GENERATE]
    base['cells'] = []
    for i,source in enumerate(sources):
        markdown = i==0 or source.startswith('## ')
        cell = dict(id=f'true-nll-official-{i}',cell_type='markdown' if markdown else 'code',metadata={},
                    source=(source.strip()+'\n').splitlines(True))
        if not markdown:
            compile(source,cell['id'],'exec')
            cell.update(execution_count=None,outputs=[])
        base['cells'].append(cell)
    OUTPUT.write_text(json.dumps(base,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    print(OUTPUT)


if __name__=='__main__':
    build()
