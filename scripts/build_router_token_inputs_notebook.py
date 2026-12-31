"""Build seven matched MSE router-input experiments and official generation."""
import json

from build_router_supervision_notebook import ROOT,PREP,payload_files
from build_router_spatial_notebook import setup_cell
from build_router_t2a_official_notebook import CONFIG as BASE_CONFIG
from build_router_e1_153 import PREFLIGHT

OUTPUT = ROOT/'notebooks/kaggle_router_layer17_token_inputs_e3_e8.ipynb'

INTRO = """# E3–E8 · Router visual input: random, adaptive pooling, importance Top-K

**Số token dưới đây là tổng visual token đưa vào router trên cả 6 camera.** Đây không phải K cuối
của LLM. Mọi router vẫn dự đoán degradation tại K=8/16/32/64/128/256/512; allocator cho LLM
giữ mean K≈64 trên official như notebook trước.

| Variant | Router input | Total visual tokens |
|---|---|---:|
| E3_random64 | Random selection, cố định theo QA và seed | 64 |
| E4_pool96 | Adaptive spatial mean pooling, 4×4 mỗi camera | 96 |
| E4_pool64 | Adaptive spatial mean pooling, 10–11 vùng/camera | 64 |
| E5_top64 | Importance Top-K từ attention chuẩn | 64 |
| E6_top32 | Importance Top-K từ attention chuẩn | 32 |
| E7_top128 | Importance Top-K từ attention chuẩn | 128 |
| E8_top9 | Importance Top-K từ attention chuẩn | 9 |

**Cố định:** E1 backbone 2 layers, dim 256, 4 heads, FFN 512, head 256→64→7,
2.166.023 parameters cho cả bảy model; question tokens, split theo frame, target NLL gốc,
MSE trên sigmoid(logits), seed 42, 10 epoch, batch 64, AMP, AdamW lr=1e-4.
Chọn best bằng validation allocation degradation B=64; không chọn bằng official scores.
E4_pool96 giữ đúng phép MP4 và hình học E1 gốc, có self-check đối chiếu forward với CurveRouter.

**Pooling:** mỗi camera được cấp floor(M/6) hoặc ceil(M/6) vùng. Với M=64, số vùng lần lượt là
11/11/11/11/10/10 theo camera order chuẩn. Mỗi lưới 16×16 chia thành adaptive rectangles,
không trộn camera. M=96 cho sáu lưới 4×4; M=64 dùng ba dải hàng, mỗi dải 3–4 cột.
Pooled token nhận trung bình embedding vùng 4×4 gốc; selected token giữ đúng camera/vùng nguồn.
Random và importance chọn trên toàn bộ 1.536 token, không áp quota camera, không chọn trùng,
sau đó khôi phục thứ tự nguồn. Importance tie-break theo source index; random không đổi theo epoch.

### Kaggle inputs · Internet + T4 ×2

1. Generation NLL **train 34.138 QA** Layer 17 (router-generation-34000), kèm manifest/export.
2. Projected cache all-splits: original FP16 `[frame,6,256,2048]` và index/manifest.
3. **[Attention chuẩn alpha07 Layer 17](https://www.kaggle.com/datasets/cunmincut/alpha07-router-cache-layer17)**:
   `targets.npy`, `samples.jsonl`, `manifest.json`. Đặt TARGET_INPUT nếu có nhiều bản.
   Bắt buộc khớp SHA, model, cache, subset và QA order của NLL. Không dùng attention thay thế,
   không tính lại attention và không lấy importance từ embedding norm.
4. Official prompt attention riêng cho 16.817 QA khi RUN_OFFICIAL=True. Alpha07 là tập train,
   không dùng điểm train thay cho điểm official. Official dùng cùng nguồn Layer 17 như pipeline trước.

`FEATURE_INPUT` có thể dùng supervision_features đã kiểm tra từ notebook trước để bỏ qua chuẩn bị
text embeddings/MP4. Vẫn cần projected cache gốc và alpha07 targets để tạo các input mới.
`STAGE='auto'` chép một bản raw frames (~21,5 GiB) sang scratch nếu đủ chỗ; nếu không thì đọc từ mount.
Chỉ cache thêm adaptive-64 theo frame (~0,9 GiB) và top-128 indices theo QA (~9 MiB), không nhân bản
dense visual features theo từng QA. E4_pool96 dùng pooled.npy có sẵn.

Mỗi wave train hai model độc lập trên hai GPU (7 jobs / 4 waves). Sau train có internal metrics,
learning curves, **Pareto theo TFLOPs và mean K**, gồm cả bảy model, hard top-K và oracle label-aware.
Official generate lần lượt từng model, mỗi model dùng hai GPU, đủ 16.817 QA. Greedy tới EOS/512 token,
scorer DriveVQA đã ghim. Để chạy theo phiên, chọn subset VARIANTS rồi resume đúng build/recipe/seed.

**Chi phí:** router FLOPs tính theo số token input từng variant; total = router + LLM prefill.
Attention importance đã được đo trước bằng full model; chi phí tạo attention, cache I/O và offline pooling
không nằm trong router FLOPs. Không diễn giải đây là latency end-to-end của một hệ thống chưa có attention.

Output `/kaggle/working/token_inputs_layer17`: `internal_summary.csv`, `official_summary.csv`,
`pareto_total_tflops.png`, `pareto_mean_k.png`, `learning_curves.png`, checkpoints và predictions.
Giữ toàn bộ output gồm batch journals để resume generation. ZIP gọn không chứa batch journals.
Notebook đã kiểm tra local; phần CUDA/train/generate cần chạy trên Kaggle.
"""


def once(code,old,new):
    if code.count(old)!=1:
        raise ValueError('Token-input overlay anchor changed: '+old)
    return code.replace(old,new,1)


def payload():
    files = payload_files()
    for folder in ('internvl_router_token_inputs',):
        for path in sorted((ROOT/folder).glob('*.py')):
            files[folder+'/'+path.name] = path.read_text(encoding='utf8')
    for name in ('__init__.py','inputs.py'):
        files['internvl_router_compression/'+name] = (ROOT/'internvl_router_compression'/name).read_text(encoding='utf8')
    key = 'internvl_router_supervision/experiment.py'
    code = files[key]
    code = once(code,'from internvl_router_crb.training import Inputs','from internvl_router_token_inputs.inputs import Inputs')
    code = once(code,'from internvl_router_crb.model import make_model','from internvl_router_token_inputs.model import make_model')
    code = once(code,"data = Inputs(Path(work),mode,'cuda:0')","data = Inputs(Path(work),cfg['compression'],'cuda:0',cfg['selection_seed'])")
    code = once(code,'def evaluate(cost, truth, arrays, rows, mode, budgets, head_width):',
                'def evaluate(cost, truth, arrays, rows, mode, budgets, head_width, variant):')
    code = once(code,'from internvl_router_crb.metrics import router_cost','from internvl_router_token_inputs.report import router_cost')
    code = once(code,"router_cost(mode,np.diff(arrays['q_offsets'])[rows])","router_cost(variant,np.diff(arrays['q_offsets'])[rows])")
    if sum('evaluate(' in line and ',width)' in line for line in code.splitlines())!=4:
        raise ValueError('Evaluation paths changed')
    code = '\n'.join(line.replace(',width)',",width,cfg['compression'])") if 'evaluate(' in line else line for line in code.splitlines())+'\n'
    files[key] = code
    key = 'internvl_router_supervision/official.py'
    code = files[key]
    code = once(code,"def load_router(folder, expected_dataset, loss, device='cuda:0', method='T2a'):",
                "def load_router(folder, expected_dataset, loss, device='cuda:0', method='T2a', expected_variant=None):")
    code = once(code,'from internvl_router_crb.model import make_model','from internvl_router_token_inputs.model import make_model\n    from internvl_router_token_inputs import VARIANTS')
    code = once(code,"model=make_model('E1',MAX_Q)","""variant=job['config']['compression']
    if variant not in VARIANTS or (expected_variant is not None and variant!=expected_variant):
        raise ValueError('Checkpoint compression variant differs')
    if json.loads((Path(folder)/'job.json').read_text(encoding='utf8'))!=job:
        raise ValueError('Checkpoint and job metadata differ')
    model=make_model('E1',MAX_Q)""")
    code = once(code,"def route(work, trained, output, loss, budget, expected_dataset, method='T2a'):",
                "def route(work, trained, output, loss, budget, expected_dataset, method='T2a', expected_variant=None):")
    code = once(code,'from internvl_router_crb.training import Inputs','from internvl_router_token_inputs.inputs import Inputs')
    code = once(code,'from internvl_benchmark.store import atomic_json,digest','from internvl_benchmark.store import atomic_json,digest,read_json')
    code = once(code,"data=Inputs(work,'E1','cuda:0')","cfg=read_json(trained/'job.json')['config']\n    data=Inputs(work,cfg['compression'],'cuda:0',cfg['selection_seed'])")
    code = once(code,'load_router(trained,expected_dataset,loss,method=method)',
                'load_router(trained,expected_dataset,loss,method=method,expected_variant=expected_variant)')
    code = once(code,'from internvl_router_crb.metrics import router_cost','from internvl_router_token_inputs.report import router_cost')
    code = once(code,"tflops=cost_matrix(a['prompt_length'])","""job=read_json(Path(checkpoint).parent/'job.json')
    variant=job['config']['compression']
    if read_json(root/'lambda.json')['checkpoint_sha256']!=digest(checkpoint):
        raise ValueError('Scoring checkpoint differs from selection checkpoint')
    tflops=cost_matrix(a['prompt_length'])""")
    code = once(code,"router_cost('E1',np.diff(a['q_offsets']))","router_cost(variant,np.diff(a['q_offsets']))")
    files[key] = code
    return files


CONFIG = BASE_CONFIG.replace("BCE_CHECKPOINT_INPUT='auto' # 'auto', explicit ZIP/model folder, or '' to train BCE from scratch\n",'')
CONFIG = CONFIG.replace("VARIANTS=('soft_bce','mse')","""from internvl_router_token_inputs import VARIANTS as ALL
VARIANTS=tuple(ALL)
TARGET_INPUT=''              # exact alpha07 target_last_layer17 directory or its parent
STAGE='auto'                # True/False/auto: stage raw projected frames on scratch""")
CONFIG = CONFIG.replace("not set(VARIANTS)<={'soft_bce','mse'}",'not set(VARIANTS)<=set(ALL)')
CONFIG = CONFIG.replace("raise ValueError('Choose soft_bce and/or mse')","raise ValueError('Choose a nonempty subset of E3-E8 variants')")
CONFIG = CONFIG.replace('budget=TARGET_MEAN_K)',"budget=TARGET_MEAN_K,seed=SEED,epochs=EPOCHS,batch_size=BATCH_SIZE,bench_batch=BENCH_BATCH,loss='mse')")

DATA = PREP+"""
from internvl_router_token_inputs.prepare import train_selection
train_selection(TRAIN,OUTPUT_ROOT,nll,PROJECTED_CACHE_INPUT,TARGET_INPUT,BASE_INPUT,STAGE)
print('Validated alpha07 input attention:',read_json(OUTPUT_ROOT/'attention_audit.json'))
"""

TRAINING = """from internvl_router_token_inputs.model import selfcheck
from internvl_router_supervision.runner import launch
from internvl_router_supervision.official import load_router
display(pd.DataFrame(selfcheck()))
expected_dataset=read_json(TRAIN/'supervision_identity.json')
jobs=[]
for name in VARIANTS:
    cfg=dict(epochs=EPOCHS,batch_size=BATCH_SIZE,eval_batch=128,lr=1e-4,weight_decay=.05,gamma=.9,
             budget=TARGET_MEAN_K,eval_budgets=[32,64,128],oracle_seconds=180,require_exact_oracle=True,
             batch_group='template_id',pairs=4,quality_input='',quality_cohort=False,
             full_correct_cohort=False,vision_shuffle=False,implementation_revision='token-inputs-v1',
             compression=name,selection_seed=SEED)
    jobs.append(dict(id='models/'+name,spec=dict(stage=1,method='T0',loss='mse'),seed=SEED,mode='E1',config=cfg))
atomic_json(OUTPUT_ROOT/'selected_jobs.json',jobs)
gc.collect();torch.cuda.empty_cache()
launch(jobs,TRAIN,OUTPUT_ROOT,SOURCE,2)
records=[]
for name in VARIANTS:
    folder=OUTPUT_ROOT/'models'/name
    model,epoch=load_router(folder,expected_dataset,'mse',device='cpu',method='T0',expected_variant=name)
    parameters=sum(p.numel() for p in model.parameters())
    assert parameters==2166023
    del model
    records.extend(dict(variant=name,router_input_tokens=ALL[name][1],loss='mse',**r) for r in read_json(folder/'metrics.json'))
    display(FileLink(str(folder/'best.pt')))
summary=pd.DataFrame(records)
summary.to_csv(OUTPUT_ROOT/'internal_summary.csv',index=False)
display(summary.query('budget == 64')[['variant','router_input_tokens','split','best_epoch','r2','deg_pct','router_tflops','total_tflops']])
"""

PARETO = """from internvl_router_token_inputs.report import plot
from IPython.display import Image
image_path=plot(TRAIN,OUTPUT_ROOT,VARIANTS,TARGET_MEAN_K)
display(Image(filename=str(image_path)))
display(Image(filename=str(OUTPUT_ROOT/'pareto_mean_k.png')))
display(Image(filename=str(OUTPUT_ROOT/'learning_curves.png')))
display(FileLink(str(OUTPUT_ROOT/'pareto.csv')))
"""

OFFICIAL_PREP = """if RUN_OFFICIAL:
    from internvl_router_token_inputs.prepare import official_selection
    from internvl_router_supervision.official import route
    from internvl_router_crb.benchmark import plan
    reader=prepare_test(TEST,OUTPUT_ROOT,PROJECTED_CACHE_INPUT,PROMPT_ATTENTION_INPUT,BASE_INPUT,
                        PREPARED_INPUT,str(TRAIN/'merged') if (TRAIN/'merged').exists() else '')
    official_selection(TEST,PROJECTED_CACHE_INPUT,reader,STAGE)
    for name in VARIANTS:
        checkpoint=OUTPUT_ROOT/'models'/name/'best.pt'
        classes=route(TEST,checkpoint.parent,OFFICIAL/name,'mse',TARGET_MEAN_K,expected_dataset,method='T0',expected_variant=name)
        plan(TEST,OFFICIAL,reader,name,classes,BENCH_BATCH,digest(checkpoint))
        print(name,read_json(OFFICIAL/name/'lambda.json'))
    gc.collect();torch.cuda.empty_cache()
"""

GENERATE = """if RUN_OFFICIAL:
    from internvl_router_crb.parallel import parallel_generate
    from internvl_router_supervision.official import score
    from internvl_router_crb.runner import bundle
    results=[]
    for name in VARIANTS:
        checkpoint=OUTPUT_ROOT/'models'/name/'best.pt'
        parallel_generate(TEST,OFFICIAL,SOURCE,max_gpus=2,name=name)
        result=score(TEST,OFFICIAL,name,checkpoint)
        results.append(dict(variant=name,router_input_tokens=ALL[name][1],compression=ALL[name][0],loss='mse',
            mean_k=result['mean_k'],total_tflops=result['total_tflops'],ACC=result['acc']['overall']['acc'],
            **result['metrics_display']))
        pd.DataFrame(results).to_csv(OUTPUT_ROOT/'official_summary.csv',index=False)
        display(pd.DataFrame(results))
    display(FileLink(str(OUTPUT_ROOT/'official_summary.csv')))
    display(FileLink(str(bundle(OUTPUT_ROOT,'test'))))
"""


def build():
    base = json.loads((ROOT/'notebooks/kaggle_router_layer17_train_four.ipynb').read_text(encoding='utf8'))
    setup = setup_cell(base,payload(),'token_inputs',('internvl_router_crb','internvl_router_supervision',
        'internvl_router_token_inputs','internvl_router_compression','router_reference_experiment','router_oracle','router_kaggle','drivevqa_eval'))
    setup += "\nsubprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','scipy==1.14.1'],check=True)\n"
    sources = [INTRO,setup,CONFIG,'## 1 · Frozen training inputs và exact alpha07 importance',DATA,
        '## 2 · E1 equivalence/shape self-check và train 7 MSE routers',TRAINING,
        '## 3 · Dense Pareto và learning curves',PARETO,
        '## 4 · Pinned official generation/scoring protocol',PREFLIGHT,
        '## 5 · Official attention, router inputs và budget allocation',OFFICIAL_PREP,
        '## 6 · Generate hai GPU và score từng variant',GENERATE]
    base['cells'] = []
    for i,source in enumerate(sources):
        markdown = i==0 or source.startswith('## ')
        cell = dict(id=f'token-inputs-{i}',cell_type='markdown' if markdown else 'code',metadata={},
                    source=(source.strip()+'\n').splitlines(True))
        if not markdown:
            compile(source,cell['id'],'exec');cell.update(execution_count=None,outputs=[])
        base['cells'].append(cell)
    OUTPUT.write_text(json.dumps(base,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    print(OUTPUT)


if __name__=='__main__':
    build()
