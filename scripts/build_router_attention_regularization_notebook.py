"""Layerwise attention regularization, 21-config loss-weight sweep, official winners."""
import json
from build_router_supervision_notebook import ROOT,PREP,payload_files
from build_router_spatial_notebook import setup_cell
from build_router_t2a_official_notebook import CONFIG as BASE_CONFIG
from build_router_e1_153 import PREFLIGHT

OUTPUT=ROOT/'notebooks/kaggle_router_layer17_attention_regularization_sweep.ipynb'

INTRO="""# Router attention regularization · Layerwise normalized mass + alignment sweep

Giữ **CLS readout + MP4-96 visual + toàn bộ question tokens**, Transformer 2L/256, 4 heads,
FFN 512, head 256→64→7, cùng NLL train, split, seed 42, 10 epoch, batch 64, AMP và optimizer như trước.
Không kết hợp top-9/top-32 trong thí nghiệm này. MSE tính trên sigmoid(logits).

| Family | Objective | Configurations |
|---|---|---:|
| E0 | MSE | 1 |
| E1 | MSE + alpha × normalized mass loss | 3 |
| E2 | MSE + beta × importance KL | 3 |
| E3 | MSE + alpha × mass + beta × KL | 9 |
| E4 | MSE + text dropout p=0.1 | 1 |
| E5 | MSE + beta × KL + text dropout p=0.1 | 3 |
| TXT | Text-only MSE control, same CLS/text backbone | 1 |

**21 configurations**: alpha=(0.001,0.01,0.1), beta=(0.0001,0.001,0.01). Không lặp baseline ở các zero weights.
E0 có thể import checkpoint E4_pool96 MSE cùng seed/recipe/frozen inputs; khi đó chỉ còn 20 lượt train mới.
Các variant còn lại khởi tạo độc lập, không fine-tune từ E0. TXT bỏ hẳn visual sequence, đóng băng các module
visual không dùng; báo cả total và trainable parameters. Các model E0–E5 đều có 2.166.023 parameters.

### Attention supervision — compute loss riêng từng layer

Capture **CLS query row trước attention dropout**, trung bình trên heads, giữ computational graph.
Tính mass/KL riêng từng layer rồi mới lấy trung bình loss; không trung bình attention giữa layers trước loss.
SDPA vẫn dùng cho forward chính; không tạo full N×N attention matrix để ghi log/loss.
CLS trước layer 1 chưa trộn thông tin câu hỏi; alignment tại layer 1 vì vậy là một regularizer
có giới hạn biểu diễn, không bảo đảm khớp được teacher theo câu hỏi. Vẫn supervise cả hai layer
đúng protocol này và log riêng mass_loss_l0/l1, align_loss_l0/l1 để kiểm tra layer nào chịu áp lực.

Alpha07 scores phải không âm, đúng QA và spatial order. Cộng 16 điểm trong từng vùng MP4 4×4 của mỗi camera,
thành P[96], normalize tổng=1. Q của từng layer là mean-head attention normalize trong visual tokens.
KL(P||Q) tính bằng log-sum-exp ổn định; không detach attention trên đường loss. Zero-score teacher rows
được loại khỏi alignment, vẫn dùng MSE và được ghi số lượng trong audit.

Normalized visual mass r_l = m_l / (96/(97+Lq)), với Lq là số question tokens hợp lệ, không tính padding.
E0 best checkpoint được chọn bằng validation; **thresholds chỉ fit trên attention của TRAIN**.
Percentile 75 riêng từng layer trong các nhóm Lq≤8, 9–16, 17–32, 33–64, 65–119.
Nhóm ít hơn 128 mẫu được mở rộng sang các nhóm lân cận; ghi rõ support/counts.
Threshold dùng chung cho toàn grid. Vì r có trần (97+Lq)/96, threshold mỗi sample được chặn dưới
trần khả thi với margin 1e-4; notebook báo threshold_clip_fraction. Không calibrate bằng val/test.

Text dropout mask tất cả question keys ở mọi layer, giữ CLS học được; chỉ bật khi train.
E5 chỉ tính alignment trên sample còn text và teacher hợp lệ. Evaluation/official luôn giữ text đầy đủ.
Teacher chỉ dùng khi train/diagnostics; inference không cần alpha07 importance scores.

### Inputs · Kaggle Internet + T4 ×2

1. Generation NLL train Layer 17 34.138 QA, kèm manifest/export.
2. Projected cache all-splits, cùng model như các notebook trước.
3. [Attention alpha07 chuẩn](https://www.kaggle.com/datasets/cunmincut/alpha07-router-cache-layer17):
   targets.npy, samples.jsonl, manifest.json. Bắt buộc khớp NLL targets SHA/subset/model/order.
4. Official prompt attention 16.817 QA khi chạy official. Không dùng alpha07 train thay cho official attention.

`FEATURE_INPUT` nhận supervision_features cũ để dùng lại frozen MP4/text. `E0_INPUT='auto'` tìm pooling-96
checkpoint trong folder/ZIP gắn trên Kaggle; có nhiều bản thì điền đường dẫn rõ. '' buộc train E0 mới.
Không cần raw-token staging 21,5 GiB; dùng pooled.npy (~1,4 GiB) và teacher P96 (~13 MiB).

### Protocol và báo cáo

Train E0/TXT trước, calibrate thresholds, rồi train 19 cấu hình còn lại. Dynamic queue dùng GPU vừa rảnh;
log stage/epoch/batch/progress.json, checkpoint từng epoch. Resume tiếp từ epoch đã hoàn thành.
**Chọn checkpoint và trọng số bằng validation allocation degradation B=64**, tie-break validation MSE,
không so sánh weighted total loss giữa các weights. Không dùng internal test/official để chọn winners.
Official chỉ generate **6 đại diện E0–E5**, mỗi family một winner, mean K≈64; không generate cả grid/TXT.
Greedy đến EOS/512 token, hai GPU/variant, pinned DriveVQA scorer như trước. Có thể tắt RUN_OFFICIAL
để train/report trước; giữ output đầy đủ gồm batch journals để resume generation.

Output `/kaggle/working/attention_regularization_layer17`: all_metrics.csv, validation_selected.csv,
validation_grid.png, Pareto (selected families + TXT + hard top-K + oracle), attention_layers.png,
image_shuffle_summary.csv, mass_calibration.json, logs từng loss và official_summary.csv.
Shuffle chỉ trong cùng template, khác frame khi có thể; báo changed fraction và paired MSE trên subset thật sự đổi ảnh.
Attention mass tăng chưa đủ chứng minh visual reliance; đọc cùng shuffle sensitivity, MSE/R² và Pareto.
FLOPs reported là router forward + LLM prefill, không gồm chi phí đã đo attention teacher từ full VLM.
"""

CONFIG=BASE_CONFIG.replace("BCE_CHECKPOINT_INPUT='auto' # 'auto', explicit ZIP/model folder, or '' to train BCE from scratch\n",'')
CONFIG=CONFIG.replace("VARIANTS=('soft_bce','mse')","""from internvl_router_attention_regularization import specifications
ALPHAS=(0.001,0.01,0.1)
BETAS=(0.0001,0.001,0.01)
TEXT_DROPOUT=0.1
TARGET_INPUT=''
E0_INPUT='auto'  # existing compatible E4_pool96 MSE folder/best.pt/ZIP, or '' to train
CALIBRATION_MIN_COUNT=128
SPECS=specifications(ALPHAS,BETAS,TEXT_DROPOUT,text_control=True)
VARIANTS=tuple(s['id'] for s in SPECS)""")
CONFIG=CONFIG.replace("if not VARIANTS or len(set(VARIANTS))!=len(VARIANTS) or not set(VARIANTS)<={'soft_bce','mse'}:",
                      'if not VARIANTS or len(set(VARIANTS))!=len(VARIANTS):')
CONFIG=CONFIG.replace("raise ValueError('Choose soft_bce and/or mse')","raise ValueError('Invalid regularization sweep')")
CONFIG=CONFIG.replace("from internvl_router_supervision.official import import_t2a,route,score",'')
CONFIG=CONFIG.replace('budget=TARGET_MEAN_K)',"budget=TARGET_MEAN_K,seed=SEED,epochs=EPOCHS,batch_size=BATCH_SIZE,bench_batch=BENCH_BATCH,alphas=list(ALPHAS),betas=list(BETAS),text_dropout=TEXT_DROPOUT,min_bin_count=CALIBRATION_MIN_COUNT)")

DATA=PREP+"""
from internvl_router_attention_regularization.data import prepare_importance
teacher_audit=prepare_importance(TRAIN,OUTPUT_ROOT,nll,TARGET_INPUT)
display(pd.DataFrame([teacher_audit]))
"""

TRAINING="""from internvl_router_attention_regularization.model import selfcheck
from internvl_router_attention_regularization.runner import launch
from internvl_router_attention_regularization.baseline import import_e0,calibrate_e0
from internvl_router_attention_regularization.report import select,collect
print(selfcheck())
expected_dataset=read_json(TRAIN/'supervision_identity.json')

def make_job(spec,calibration_sha=None):
    cfg=dict(epochs=EPOCHS,batch_size=BATCH_SIZE,eval_batch=128,lr=1e-4,weight_decay=.05,gamma=.9,
        budget=TARGET_MEAN_K,eval_budgets=[32,64,128],family=spec['family'],alpha=spec['alpha'],beta=spec['beta'],
        text_dropout=spec['text_dropout'],text_only=spec['text_only'],calibration_sha=calibration_sha if spec['alpha'] else None,
        dataset_sha=digest(TRAIN/'supervision_identity.json'),teacher_sha=digest(TRAIN/'importance96.npz'),
        implementation_revision='attention-regularization-v1')
    return dict(id='models/'+spec['id'],spec=dict(stage=1,method='T0',loss='mse'),seed=SEED,mode='E1',config=cfg)

initial=[make_job(s) for s in SPECS if s['family'] in ('E0','TXT')]
e0=next(j for j in initial if j['config']['family']=='E0')
if import_e0(E0_INPUT,TRAIN,OUTPUT_ROOT,e0):
    print('E0: verified compatible baseline checkpoint; no retraining')
gc.collect();torch.cuda.empty_cache()
launch(initial,TRAIN,OUTPUT_ROOT,SOURCE,2)
calibration=calibrate_e0(TRAIN,OUTPUT_ROOT,e0,CALIBRATION_MIN_COUNT)
print('Training-only, per-length, per-layer thresholds:',calibration)
calibration_sha=digest(OUTPUT_ROOT/'mass_calibration.json')
jobs=[make_job(s,calibration_sha) for s in SPECS]
atomic_json(OUTPUT_ROOT/'sweep_jobs.json',jobs)
gc.collect();torch.cuda.empty_cache()
launch([j for j in jobs if j['config']['family'] not in ('E0','TXT')],TRAIN,OUTPUT_ROOT,SOURCE,2)
selected=select(jobs,OUTPUT_ROOT,TARGET_MEAN_K)
all_metrics=pd.DataFrame(collect(jobs,OUTPUT_ROOT))
all_metrics.to_csv(OUTPUT_ROOT/'all_metrics.csv',index=False)
history=[]
for job in jobs:
    for event in read_json(OUTPUT_ROOT/job['id']/'history.json'):
        history.append(dict(job=job['id'],family=job['config']['family'],alpha=job['config']['alpha'],
                            beta=job['config']['beta'],**event))
pd.DataFrame(history).to_csv(OUTPUT_ROOT/'training_history.csv',index=False)
selected_ids={j['id'] for j in selected}
comparison=all_metrics.query('budget == @TARGET_MEAN_K').copy()
comparison['selected_by_validation']=comparison['job'].isin(selected_ids)
comparison.to_csv(OUTPUT_ROOT/'internal_summary.csv',index=False)
validation=comparison.query("split == 'val' and selected_by_validation")
validation.to_csv(OUTPUT_ROOT/'validation_selected.csv',index=False)
display(validation[['family','alpha','beta','text_dropout','best_epoch','mse','r2','deg_pct']])
display(comparison.query("split == 'test' and selected_by_validation"))
"""

REPORT="""from internvl_router_attention_regularization.report import plot
from IPython.display import Image
plot(TRAIN,OUTPUT_ROOT,jobs,selected,TARGET_MEAN_K)
for name in ('validation_grid','pareto_total_tflops','pareto_mean_k','attention_layers'):
    display(Image(filename=str(OUTPUT_ROOT/(name+'.png'))))
shuffle=[]
for job in selected:
    result=read_json(OUTPUT_ROOT/job['id']/'image_shuffle.json')
    original=next(r for r in read_json(OUTPUT_ROOT/job['id']/'metrics.json') if r['split']=='test' and r['budget']==TARGET_MEAN_K)
    shuffle.append(dict(family=job['config']['family'],original_deg_pct=original['deg_pct'],
        shuffled_deg_pct=result['after']['deg_pct'],changed_frame_fraction=result['changed_frame_fraction'],
        paired_count=result['paired_count'],prediction_change_mae=result['prediction_change_mae'],
        original_paired_mse=result.get('original_paired_mse'),shuffled_paired_mse=result.get('shuffled_paired_mse')))
pd.DataFrame(shuffle).to_csv(OUTPUT_ROOT/'image_shuffle_summary.csv',index=False)
display(pd.DataFrame(shuffle))
display(FileLink(str(OUTPUT_ROOT/'internal_summary.csv')))
"""

OFFICIAL_PREP="""if RUN_OFFICIAL:
    from internvl_router_attention_regularization.official import route
    from internvl_router_crb.benchmark import plan
    reader=prepare_test(TEST,OUTPUT_ROOT,PROJECTED_CACHE_INPUT,PROMPT_ATTENTION_INPUT,BASE_INPUT,
        PREPARED_INPUT,str(TRAIN/'merged') if (TRAIN/'merged').exists() else '')
    official_jobs=[j for j in selected if not j['config']['text_only']]
    assert len(official_jobs)==6
    for job in official_jobs:
        family=job['config']['family'];folder=OUTPUT_ROOT/job['id'];checkpoint=folder/'best.pt'
        classes=route(TEST,folder,OFFICIAL/family,expected_dataset,TARGET_MEAN_K)
        plan(TEST,OFFICIAL,reader,family,classes,BENCH_BATCH,digest(checkpoint))
        print(family,read_json(OFFICIAL/family/'lambda.json'))
    gc.collect();torch.cuda.empty_cache()
"""

GENERATE="""if RUN_OFFICIAL:
    from internvl_router_crb.parallel import parallel_generate
    from internvl_router_supervision.official import score
    from internvl_router_crb.runner import bundle
    results=[]
    for job in official_jobs:
        cfg=job['config'];family=cfg['family'];checkpoint=OUTPUT_ROOT/job['id']/'best.pt'
        parallel_generate(TEST,OFFICIAL,SOURCE,max_gpus=2,name=family)
        result=score(TEST,OFFICIAL,family,checkpoint)
        results.append(dict(family=family,alpha=cfg['alpha'],beta=cfg['beta'],text_dropout=cfg['text_dropout'],
            mean_k=result['mean_k'],total_tflops=result['total_tflops'],ACC=result['acc']['overall']['acc'],**result['metrics_display']))
        pd.DataFrame(results).to_csv(OUTPUT_ROOT/'official_summary.csv',index=False)
        display(pd.DataFrame(results))
    display(FileLink(str(OUTPUT_ROOT/'official_summary.csv')))
    display(FileLink(str(bundle(OUTPUT_ROOT,'test'))))
"""


def payload():
    files=payload_files()
    for path in sorted((ROOT/'internvl_router_attention_regularization').glob('*.py')):
        files['internvl_router_attention_regularization/'+path.name]=path.read_text(encoding='utf8')
    for name in ('__init__.py','selection.py','prepare.py'):
        files['internvl_router_token_inputs/'+name]=(ROOT/'internvl_router_token_inputs'/name).read_text(encoding='utf8')
    return files


def build():
    base=json.loads((ROOT/'notebooks/kaggle_router_layer17_train_four.ipynb').read_text(encoding='utf8'))
    setup=setup_cell(base,payload(),'attention_regularization',('internvl_router_crb','internvl_router_supervision',
        'internvl_router_attention_regularization','internvl_router_token_inputs','router_reference_experiment',
        'router_oracle','router_kaggle','drivevqa_eval'))
    setup+="\nsubprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','scipy==1.14.1'],check=True)\n"
    sources=[INTRO,setup,CONFIG,'## 1 · Frozen MP4/text features và exact alpha07 P96',DATA,
        '## 2 · Gradient self-check, E0 calibration và 21-config sweep',TRAINING,
        '## 3 · Validation winners, Pareto và visual reliance',REPORT,
        '## 4 · Pinned official generation protocol',PREFLIGHT,
        '## 5 · Route 6 validation winners trên official inputs',OFFICIAL_PREP,
        '## 6 · Official generation hai GPU và scoring',GENERATE]
    base['cells']=[]
    for i,source in enumerate(sources):
        markdown=i==0 or source.startswith('## ')
        cell=dict(id=f'attn-reg-{i}',cell_type='markdown' if markdown else 'code',metadata={},source=(source.strip()+'\n').splitlines(True))
        if not markdown:
            compile(source,cell['id'],'exec');cell.update(execution_count=None,outputs=[])
        base['cells'].append(cell)
    OUTPUT.write_text(json.dumps(base,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    print(OUTPUT)


if __name__=='__main__': build()
