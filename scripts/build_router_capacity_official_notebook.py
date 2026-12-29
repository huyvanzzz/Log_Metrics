"""Build two larger E1 routers with training and pinned official generation.

Architecture support is applied only to this notebook's isolated source payload;
existing supervision notebooks and the original E1 factory remain unchanged.
"""
import json

from build_router_supervision_notebook import ROOT, PREP, payload_files
from build_router_spatial_notebook import setup_cell
from build_router_t2a_official_notebook import CONFIG as BASE_CONFIG
from build_router_e1_153 import PREFLIGHT

OUTPUT = ROOT/'notebooks/kaggle_router_layer17_capacity_official.ipynb'

INTRO = """# E1 capacity · 4 layers · Train + official DriveVQA

Upload notebook lên Kaggle, bật **Internet + T4 ×2**, gắn các input rồi **Run All**.
Notebook train đúng **hai model mới**, mỗi GPU một model; sau đó generate lần lượt từng model
trên cả hai GPU và score đủ **16.817 official QA** (ACC trên 7.525 QA).

| Variant | Layers | Hidden | Heads | FFN | Parameters |
|---|---:|---:|---:|---:|---:|
| E1_L4_D256_H4 | 4 | 256 | 4 | 512 | 3.220.231 |
| E1_L4_D384_H6 | 4 | 384 | 6 | 768 | 6.398.855 |

FFN = 2 × hidden; bottleneck head giữ 64. Input vẫn là [CLS] + 96 visual + question tokens,
max question 119. Chỉ tăng capacity, giữ target **T0 degradation NLL gốc, không isotonic smoothing**,
**MSE trên sigmoid(logits)**, seed 42, 10 epoch, batch 64, AMP, AdamW lr=1e-4, weight decay .05, scheduler gamma .9.
Grouped batches và split 27.313 / 3.412 / 3.413 giữ như pipeline supervision hiện tại.
Best checkpoint chọn bằng validation degradation tại mean token budget 64, không chọn bằng official score.

**Input:**

1. Generation NLL Layer 17 (`router_nll.json`, `manifest.json`, `export.json` của router-generation-34000).
2. Projected cache all-splits (gồm training và official frames).
3. Official prompt attention Layer 17 đúng bản đã dùng trong các notebook E1 trước.
4. Base/adapter tải theo revision đã ghim; có thể đặt Kaggle Secret `HF_TOKEN`.

`FEATURE_INPUT` có thể trỏ tới `supervision_features` cũ, vẫn cần gắn NLL để kiểm tra dữ liệu.
Đường dẫn để trống sẽ tự tìm theo pipeline cũ; nếu có nhiều bản thì điền rõ ở cell cấu hình.
Hai router mới train từ đầu. `BASELINE_INPUT='auto'` tìm checkpoint T0 MSE 2-layer cũ trong output/ZIP
gắn trên Kaggle; nếu thiếu, train baseline chỉ để vẽ Pareto. Có nhiều bản thì đặt đường dẫn rõ.
Baseline chỉ inference trên validation/internal test, **không chạy lại official generation**.
Hàng official T0 MSE do bạn cung cấp được giữ nguyên trong bảng so sánh.

Sau mỗi epoch, worker lưu validation Pareto khi cả hai variant đã có dự đoán:
`models/<variant>/pareto_epoch_XX.png`. Các đường dùng epoch mới nhất của từng worker, baseline dùng best.
Sau train, cell Pareto hiển thị đủ baseline, hai variant, **Hard top-K** và **Oracle (label-aware lambda sweep)**
trên validation/internal test, cùng nhãn NLL đo sẵn. Oracle là đường dùng nhãn thật theo lambda,
không phải chứng nhận tối ưu MILP. Hard top-K và oracle không cộng chi phí router.
File `pareto.png` và `pareto.csv` dùng best checkpoints; chấm lớn tại target budget.

Official: allocator TFLOPs cũ, **mean K≈64**, calibration chỉ dùng predictions và prompt lengths;
Layer 17 top-K trên 1.536 visual token gốc, khôi phục thứ tự trước generation.
Greedy tới EOS hoặc 512 token; scorer DriveVQA và generation protocol được ghim như notebook official cũ.
FLOPs router được tính theo đúng kiến trúc từng model; total gồm router + LLM prefill từ cache.

**Resume:** đặt `RESUME_ROOT` tới output đầy đủ của chính notebook này, gồm batch journals.
Giữ nguyên recipe, architecture, dependencies và build. Nếu OOM, giảm BATCH_SIZE cho **cả hai model**
và chạy output mới; không đổi batch khi resume. Generation batch có thể cấu hình qua BENCH_BATCH.
Output `/kaggle/working/capacity_mse_official_layer17`, bảng cuối `official_summary.csv` có cả baseline.
ZIP gọn không chứa batch journals; giữ toàn bộ Kaggle Output để resume generation.

Notebook được tạo và kiểm tra cấu trúc local; training/CUDA và official generation sẽ chạy trên Kaggle.
"""


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('Capacity overlay anchor changed: '+old)
    return source.replace(old, new, 1)


def capacity_payload():
    files = payload_files()
    # Keep upstream trainer/loss/checkpoint behavior; supply explicit per-job architecture.
    key = 'internvl_router_supervision/experiment.py'
    code = files[key]
    code = replace_once(code, 'from internvl_router_crb.model import make_model',
                        'from internvl_router_supervision.capacity import make_model')
    code = replace_once(code, 'model = make_model(mode,MAX_Q)',
                        "model = make_model(mode,MAX_Q,cfg['router_arch'])")
    code = replace_once(code, 'def evaluate(cost, truth, arrays, rows, mode, budgets, head_width):',
                        'def evaluate(cost, truth, arrays, rows, mode, budgets, head_width, arch):')
    code = replace_once(code, 'from internvl_router_crb.metrics import router_cost',
                        'from internvl_router_supervision.capacity import router_cost')
    code = replace_once(code, "router_cost(mode,np.diff(arrays['q_offsets'])[rows])",
                        "router_cost(arch,np.diff(arrays['q_offsets'])[rows])")
    # All four evaluation paths: validation, final splits, quality, vision shuffle.
    if sum('evaluate(' in line and ',width)' in line for line in code.splitlines()) != 4:
        raise ValueError('Trainer evaluation call sites changed')
    code = '\n'.join(line.replace(',width)', ",width,cfg['router_arch'])") if 'evaluate(' in line else line
                     for line in code.splitlines())+'\n'
    code = replace_once(code, "        z = predictions(model,data,val,cfg['eval_batch'])", """        z = predictions(model,data,val,cfg['eval_batch'])
        if cfg.get('live_pareto',False):
            from internvl_router_supervision.capacity_report import epoch_pareto
            epoch_pareto(output,job,z,val,a,epoch+1)""")
    files[key] = code

    key = 'internvl_router_supervision/official.py'
    code = files[key]
    code = replace_once(code, "def load_router(folder, expected_dataset, loss, device='cuda:0', method='T2a'):",
                        "def load_router(folder, expected_dataset, loss, device='cuda:0', method='T2a', expected_arch=None):")
    code = replace_once(code, 'from internvl_router_crb.model import make_model',
                        'from internvl_router_supervision.capacity import make_model, validate_arch, BASELINE_ARCH')
    code = replace_once(code, "model=make_model('E1',MAX_Q)", """arch=validate_arch(job['config'].get('router_arch',BASELINE_ARCH))
    if expected_arch is not None and arch!=expected_arch:
        raise ValueError('Checkpoint architecture differs from requested variant')
    if json.loads((Path(folder)/'job.json').read_text(encoding='utf8'))!=job:
        raise ValueError('Checkpoint and job metadata differ')
    model=make_model('E1',MAX_Q,arch)""")
    code = replace_once(code, "def route(work, trained, output, loss, budget, expected_dataset, method='T2a'):",
                        "def route(work, trained, output, loss, budget, expected_dataset, method='T2a', expected_arch=None):")
    code = replace_once(code, 'load_router(trained,expected_dataset,loss,method=method)',
                        'load_router(trained,expected_dataset,loss,method=method,expected_arch=expected_arch)')
    code = replace_once(code, 'from internvl_router_crb.metrics import router_cost',
                        'from internvl_router_supervision.capacity import router_cost, validate_arch')
    code = replace_once(code, "tflops=cost_matrix(a['prompt_length'])", """job=read_json(Path(checkpoint).parent/'job.json')
    arch=validate_arch(job['config']['router_arch'])
    if read_json(root/'lambda.json')['checkpoint_sha256']!=digest(checkpoint):
        raise ValueError('Scoring checkpoint differs from routing checkpoint')
    tflops=cost_matrix(a['prompt_length'])""")
    code = replace_once(code, "router_cost('E1',np.diff(a['q_offsets']))", "router_cost(arch,np.diff(a['q_offsets']))")
    code = replace_once(code, "scores.update(allocation=", "scores.update(architecture=arch,allocation=")
    files[key] = code
    return files


CONFIG = BASE_CONFIG.replace("BCE_CHECKPOINT_INPUT='auto' # 'auto', explicit ZIP/model folder, or '' to train BCE from scratch\n", '')
CONFIG = CONFIG.replace("VARIANTS=('soft_bce','mse')", """from internvl_router_supervision.capacity import ARCHITECTURES,parameter_count,selfcheck
VARIANTS=('E1_L4_D256_H4','E1_L4_D384_H6')""")
CONFIG = CONFIG.replace("not set(VARIANTS)<={'soft_bce','mse'}", 'not set(VARIANTS)<=set(ARCHITECTURES)')
CONFIG = CONFIG.replace("raise ValueError('Choose soft_bce and/or mse')", "raise ValueError('Choose the two capacity variants')")
CONFIG = CONFIG.replace("RUN_OFFICIAL=True", """RUN_OFFICIAL=True
BASELINE_INPUT='auto'       # explicit model folder/best.pt/ZIP, or auto-discover on Kaggle
TRAIN_BASELINE_IF_MISSING=True  # offline only; never repeat baseline official test
from internvl_router_supervision.capacity import BASELINE_ARCH,BASELINE_NAME
from internvl_router_supervision.capacity_report import BASELINE_OFFICIAL""")
# Version includes recipe so even a cell-only change cannot silently resume a different run.
CONFIG = CONFIG.replace('budget=TARGET_MEAN_K)',
                        "budget=TARGET_MEAN_K,seed=SEED,epochs=EPOCHS,batch_size=BATCH_SIZE,bench_batch=BENCH_BATCH,architectures=ARCHITECTURES,loss='mse')")

BASELINE_PREP = """# Original T0 MSE: offline baseline for Pareto, never official generation.
from internvl_router_supervision.capacity_report import import_baseline,baseline_predictions
from internvl_router_supervision.runner import launch
expected_dataset=read_json(TRAIN/'supervision_identity.json')
baseline_folder=OUTPUT_ROOT/'models'/BASELINE_NAME
reused=import_baseline(BASELINE_INPUT,baseline_folder)
if not reused:
    if not TRAIN_BASELINE_IF_MISSING:
        raise ValueError('Attach the old T0 MSE output or allow offline baseline training')
    cfg=dict(epochs=EPOCHS,batch_size=BATCH_SIZE,eval_batch=128,lr=1e-4,weight_decay=.05,gamma=.9,
             budget=TARGET_MEAN_K,eval_budgets=[32,64,128],oracle_seconds=180,require_exact_oracle=True,
             batch_group='template_id',pairs=4,quality_input='',quality_cohort=False,
             full_correct_cohort=False,vision_shuffle=False,implementation_revision='capacity-mse-v2',
             router_arch=dict(BASELINE_ARCH),live_pareto=False)
    baseline_job=dict(id='models/'+BASELINE_NAME,spec=dict(stage=1,method='T0',loss='mse'),
                      seed=SEED,mode='E1',config=cfg)
    launch([baseline_job],TRAIN,OUTPUT_ROOT,SOURCE,1)
if read_json(baseline_folder/'job.json')['seed']!=SEED:
    raise ValueError('Baseline seed differs; select a baseline matching SEED')
best_epoch=baseline_predictions(TRAIN,OUTPUT_ROOT,expected_dataset)
atomic_json(OUTPUT_ROOT/'baseline_provenance.json',dict(reused=reused,best_epoch=best_epoch,
    checkpoint_sha256=digest(baseline_folder/'best.pt'),official=BASELINE_OFFICIAL,
    official_rerun=False,offline_only=True))
display(pd.DataFrame([BASELINE_OFFICIAL]))
"""

TRAINING = """from internvl_router_supervision.runner import launch
from internvl_router_supervision.official import load_router
expected_dataset=read_json(TRAIN/'supervision_identity.json')
checks=selfcheck()
atomic_json(OUTPUT_ROOT/'architecture_selfcheck.json',checks)
display(pd.DataFrame(checks))
jobs=[]
for name in VARIANTS:
    cfg=dict(epochs=EPOCHS,batch_size=BATCH_SIZE,eval_batch=128,lr=1e-4,weight_decay=.05,gamma=.9,
             budget=TARGET_MEAN_K,eval_budgets=[32,64,128],oracle_seconds=180,require_exact_oracle=True,
             batch_group='template_id',pairs=4,quality_input='',quality_cohort=False,
             full_correct_cohort=False,vision_shuffle=False,implementation_revision='capacity-mse-v2',
             router_arch=dict(ARCHITECTURES[name]),live_pareto=True)
    jobs.append(dict(id='models/'+name,spec=dict(stage=1,method='T0',loss='mse'),
                     seed=SEED,mode='E1',config=cfg))
atomic_json(OUTPUT_ROOT/'selected_jobs.json',jobs)
gc.collect()
torch.cuda.empty_cache()
launch(jobs,TRAIN,OUTPUT_ROOT,SOURCE,2)
summaries=[dict(variant=BASELINE_NAME,**metric) for metric in read_json(OUTPUT_ROOT/'models'/BASELINE_NAME/'metrics.json')]
for name in VARIANTS:
    folder=OUTPUT_ROOT/'models'/name
    model,epoch=load_router(folder,expected_dataset,'mse',device='cpu',method='T0',expected_arch=ARCHITECTURES[name])
    assert sum(p.numel() for p in model.parameters())==parameter_count(ARCHITECTURES[name])
    del model
    for metric in read_json(folder/'metrics.json'):
        summaries.append(dict(variant=name,**metric))
    display(FileLink(str(folder/'best.pt')))
summary=pd.DataFrame(summaries)
summary.to_csv(OUTPUT_ROOT/'internal_summary.csv',index=False)
display(summary)
"""

PARETO = """from internvl_router_supervision.capacity_report import plot_pareto
from IPython.display import Image
image_path=plot_pareto(TRAIN,OUTPUT_ROOT,VARIANTS,TARGET_MEAN_K)
display(Image(filename=str(image_path)))
display(FileLink(str(image_path)))
display(FileLink(str(OUTPUT_ROOT/'pareto.csv')))
print('Epoch validation plots:', [str(OUTPUT_ROOT/'models'/n/'pareto_epoch_*.png') for n in VARIANTS])
"""

OFFICIAL_PREP = """if RUN_OFFICIAL:
    from internvl_router_supervision.official import route
    from internvl_router_crb.benchmark import plan
    reader=prepare_test(TEST,OUTPUT_ROOT,PROJECTED_CACHE_INPUT,PROMPT_ATTENTION_INPUT,BASE_INPUT,
                        PREPARED_INPUT,str(TRAIN/'merged') if (TRAIN/'merged').exists() else '')
    for name in VARIANTS:
        checkpoint=OUTPUT_ROOT/'models'/name/'best.pt'
        classes=route(TEST,checkpoint.parent,OFFICIAL/name,'mse',TARGET_MEAN_K,expected_dataset,
                      method='T0',expected_arch=ARCHITECTURES[name])
        plan(TEST,OFFICIAL,reader,name,classes,BENCH_BATCH,digest(checkpoint))
        print(name,read_json(OFFICIAL/name/'lambda.json'))
    gc.collect()
    torch.cuda.empty_cache()
"""

GENERATE = """if RUN_OFFICIAL:
    from internvl_router_crb.parallel import parallel_generate
    from internvl_router_supervision.official import score
    from internvl_router_crb.runner import bundle
    results=[dict(BASELINE_OFFICIAL)]
    for name in VARIANTS:
        checkpoint=OUTPUT_ROOT/'models'/name/'best.pt'
        parallel_generate(TEST,OFFICIAL,SOURCE,max_gpus=2,name=name)
        scores=score(TEST,OFFICIAL,name,checkpoint)
        arch=ARCHITECTURES[name]
        results.append(dict(method='T0',loss='mse',variant=name,layers=arch['layers'],d_model=arch['d_model'],heads=arch['heads'],
                            ffn=arch['ffn'],parameters=parameter_count(arch),mean_k=scores['mean_k'],
                            total_tflops=scores['total_tflops'],ACC=scores['acc']['overall']['acc'],
                            **scores['metrics_display'],row_source='new official evaluation'))
        pd.DataFrame(results).to_csv(OUTPUT_ROOT/'official_summary.csv',index=False)
        display(pd.DataFrame(results))
    display(FileLink(str(OUTPUT_ROOT/'official_summary.csv')))
    display(FileLink(str(bundle(OUTPUT_ROOT,'test'))))
"""


def build():
    base = json.loads((ROOT/'notebooks/kaggle_router_layer17_train_four.ipynb').read_text(encoding='utf8'))
    files = capacity_payload()
    setup = setup_cell(base, files, 'capacity_mse_official', ('internvl_router_crb','internvl_router_supervision',
                       'router_reference_experiment','router_oracle','router_kaggle','drivevqa_eval'))
    setup += "\nsubprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','scipy==1.14.1'],check=True)\n"
    protocol = PREFLIGHT.replace("assert (ARCH['layers'], ARCH['heads'], ARCH['d_model']) == (2,4,256)",
                                 "assert all(ARCHITECTURES[name]['layers']==4 for name in VARIANTS)")
    protocol = protocol.replace("'Architecture', ARCH)", "'Architectures', {name:ARCHITECTURES[name] for name in VARIANTS})")
    preflight = 'if RUN_OFFICIAL:\n'+'\n'.join('    '+line for line in protocol.splitlines())
    sources = [INTRO,setup,CONFIG,'## 1 · Frozen features và target NLL gốc',PREP,
               '## 2 · T0 MSE baseline · offline Pareto only',BASELINE_PREP,
               '## 3 · Architecture self-check và train hai model MSE trên hai GPU',TRAINING,
               '## 4 · Pareto: baseline, hai variant, hard top-K và oracle',PARETO,
               '## 3 · Pinned scorer và generation protocol',preflight,
               '## 4 · Official inputs, routing và top-K selection',OFFICIAL_PREP,
               '## 5 · Generate hai GPU và official scoring',GENERATE]
    base['cells'] = []
    for i, source in enumerate(sources):
        markdown = i == 0 or source.startswith('## ')
        cell = dict(id=f'capacity-official-{i}',cell_type='markdown' if markdown else 'code',metadata={},
                    source=(source.strip()+'\n').splitlines(True))
        if not markdown:
            compile(source,cell['id'],'exec')
            cell.update(execution_count=None,outputs=[])
        base['cells'].append(cell)
    OUTPUT.write_text(json.dumps(base,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    print(OUTPUT)


if __name__ == '__main__':
    build()
