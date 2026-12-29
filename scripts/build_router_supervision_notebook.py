"""Build the self-contained Kaggle T0--T5 notebook with frozen upstream source."""
import json
from pathlib import Path
from build_router_spatial_notebook import setup_cell
from build_router_e1_153 import ROOT, source_files

OUTPUT = ROOT/'notebooks/kaggle_router_layer17_supervision.ipynb'
RERUN_OUTPUT = ROOT/'notebooks/kaggle_router_layer17_t3_t4_rerun.ipynb'

INTRO = """# Router Layer 17 · Alternative supervision T0–T5 · Kaggle T4 ×2

Notebook thực thi các giả thuyết trong đề xuất: **representation → allocation objective → actual answer quality**.
Baseline T0 train một **E0 text-only** và một **E1 text + vision**. Các cấu hình còn lại chỉ train **E1**,
cùng input, split, seed, batch và training budget.
Giữ TextRouter/CurveRouter MP4: 96 visual tokens, hai Transformer block, hidden 256. Chỉ thay output/loss cần thiết.

**Đầu vào**: bật Internet + **GPU T4 ×2**; gắn `router-generation-34000` gồm `router_nll.json`,
`manifest.json`, `export.json` và projected cache all-splits của các notebook Layer 17 trước.
Split cố định 27.313 train / 3.412 validation / 3.413 internal test, không trộn frame giữa split.
Model gốc + adapter chỉ dùng tạo frozen question embeddings. Có thể dùng Kaggle Secret `HF_TOKEN`.
Notebook nhúng source đã ghim; không cần upload repository.

**Mặc định**: `PRESET='full'`, `STAGES=(1,2)`, `SEEDS=(42,)`: **42 cấu hình supervision, 43 lượt train**,
chia thành **22 đợt**, mỗi lượt 10 epoch. Đợt đầu GPU 0 train T0 E0, GPU 1 train T0 E1.
Sau đó hai GPU chạy hai cấu hình E1 khác nhau đồng thời; đợt cuối còn một E1.
Notebook yêu cầu đủ hai GPU. Chưa chạy VLM generation.
Giảm `STAGES`, `METHODS`, `SEEDS` để chia phiên khi cần; checkpoint hỗ trợ resume.

**Stage là nhóm thí nghiệm, không phải các bước fine-tune nối tiếp một model.** Mỗi lượt khởi tạo router mới.

| Stage | Câu hỏi nghiên cứu | Các phương pháp | Cấu hình / lượt train |
|---|---|---|---:|
| 1 · Target representation | Giữ NLL, thay cách biểu diễn target có giúp router học tốt hơn? | T0 baseline; T1a/b/c signed ΔNLL; T2a/b smoothing; T2c power-law | 9 / 10 |
| 2 · Allocation-oriented learning | Giữ NLL, đổi mục tiêu học để phục vụ quyết định cấp token có tốt hơn? | T3a utility regression; T3b ranking; T3c regression + ranking; T4a/b/c/d budget/cost objectives | 33 / 33 |

Cả hai stage dùng lại NLL đo sẵn và frozen features, không cần generate lại đáp án.
Stage 1 không cung cấp checkpoint khởi tạo cho stage 2. E0/E1 luôn train độc lập từ đầu.
Stage 3 (T5: quality của đáp án generate thay NLL) là nhóm tùy chọn, mặc định tắt.
FP16 autocast + GradScaler, feature pooled nằm trên GPU, AdamW, scheduler và checkpoint mỗi epoch.
Đây là recipe AMP mới dùng chung mọi variant; T0 được train lại, không đối chiếu trực tiếp checkpoint FP32 cũ.

**T5 tùy chọn**: cần actual generated answers. Có cell sinh pilot full + bảy K trên hai GPU bằng generator hiện có,
giữ đúng Layer-17 selection scores và checkpoint của NLL. Hoặc gắn `quality.npz` đã đo theo schema bên dưới.
Không dùng NLL thay cho actual quality. Có baseline T0/T1/T2/T3/T4 trên đúng cohort T5 để so sánh.

Output: checkpoints, target statistics, logs, per-QA predictions, CSV/plots, ranking trong cùng template/question,
can thiệp shuffle vision và ZIP dưới `/kaggle/working/supervision_layer17`.
Đây là notebook để bạn chạy; chưa có kết quả training thực tế.
"""

CONFIG = """if 'BUILD_ID' not in globals():
    raise RuntimeError('Run setup first')
import os, gc, shutil, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from IPython.display import display, FileLink
from internvl_benchmark.store import digest, read_json
from internvl_router_crb.data import prepare_train, train_inputs, discover, NLL_SHA
from internvl_router_crb.reference import SPLIT
from internvl_router_reg.state import execution_identity
from internvl_router_supervision.experiment import atomic_json
from internvl_router_supervision.targets import K, degradation, isotonic, fit_stats

GENERATION_NLL = ''
PROJECTED_CACHE_INPUT = ''
BASE_INPUT = ''
FEATURE_INPUT = ''       # reusable supervision_features from a previous run
SAVE_FEATURES = True     # a few GB; attach this folder next session to skip model preparation
RESUME_ROOT = ''         # trusted unpacked supervision_layer17 output; never untrusted .pt
PRESET = 'full'          # default filter: 33 T3/T4 E1 runs
STAGES = (2,)            # rerun T3/T4 only; stage 1 and stage 3 are off
METHODS = ('T3a','T3b','T3c','T4a','T4b','T4c','T4d')
SEEDS = (42,)           # recommended final reporting: (42,43,44)
GPU_COUNT = 2            # two different E1 configurations per wave
EPOCHS = 10
BATCH_SIZE = 64          # same for all; reduce to 32 for ALL variants if memory is insufficient
EVAL_BATCH = 128
BUDGET = 64
EVAL_BUDGETS = (32, 64, 128)
ORACLE_SECONDS = 180     # MILP limit for T4b; solver may need much longer on 27k QA
REQUIRE_EXACT_ORACLE = True  # fail T4b if optimality isn't certified; False explicitly allows approximate labels
VISION_SHUFFLE = True

# T5 pilot, optional. TARGET_INPUT must be the ORIGINAL target_last_layer17 folder from NLL generation.
RUN_T5_GENERATION = False
TARGET_INPUT = ''
QUALITY_INPUT = ''       # quality.npz; row_ids refer to original 34,138 QA indices
QUALITY_METRIC = 'rouge_l_f1'  # open-ended pilot; 'exact' only for categorical/strict-match tasks
PILOT_PER_SPLIT = 256
PILOT_TASKS = ()         # optional task whitelist; empty means all
GENERATION_BATCH = 4

if GPU_COUNT != 2 or torch.cuda.device_count() < 2:
    raise RuntimeError('Select T4 x2 in Kaggle settings to run two training jobs concurrently')
if PRESET not in ('priority','full') or not STAGES or not set(STAGES)<={1,2,3}:
    raise ValueError('Check preset and stages')
if not SEEDS or BATCH_SIZE<2 or BATCH_SIZE%2 or EPOCHS<1 or not 8<=BUDGET<=512:
    raise ValueError('Check seeds, batch size, epochs, budget')
if not os.environ.get('HF_TOKEN'):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        pass
TRAIN = WORK/'train'
TRAIN.mkdir(parents=True,exist_ok=True)
OUTPUT_ROOT.mkdir(parents=True,exist_ok=True)
if RESUME_ROOT:
    previous = Path(RESUME_ROOT)
    if not (previous/'version.json').exists():
        raise ValueError('RESUME_ROOT must contain version.json')
    if previous.resolve()!=OUTPUT_ROOT.resolve():
        if any(OUTPUT_ROOT.rglob('latest.pt')):
            raise ValueError('Resume into a fresh output folder to avoid overwriting current checkpoints')
        shutil.copytree(previous,OUTPUT_ROOT,dirs_exist_ok=True)
version = dict(build=BUILD_ID,runtime=execution_identity('benchmark'))
if (OUTPUT_ROOT/'version.json').exists() and read_json(OUTPUT_ROOT/'version.json') != version:
    raise ValueError('Code/dependencies changed. Use a fresh output folder.')
atomic_json(OUTPUT_ROOT/'version.json',version)
print('GPUs:',GPU_COUNT,[torch.cuda.get_device_name(i) for i in range(GPU_COUNT)])
print('Output:',OUTPUT_ROOT)
"""

PREP = """nll = discover(GENERATION_NLL,'router_nll.json','reference_source','full_generation')
records, nll_policy = train_inputs(nll,SPLIT)
required = ('manifest.json','dataset.npz','vocab.npy','embedding.npy','pooled.npy','pooled.json')
if FEATURE_INPUT:
    from internvl_router.data import load_dataset
    from internvl_router.pooled import verify_pooled
    feature = Path(FEATURE_INPUT)
    receipt = read_json(feature/'supervision_identity.json')
    if receipt['nll'] != NLL_SHA or receipt['pool'] != 4:
        raise ValueError('Wrong feature cache')
    for name in required:
        if digest(feature/name) != receipt['files'][name]:
            raise ValueError('Feature checksum differs: '+name)
        shutil.copyfile(feature/name,TRAIN/name)
    verify_pooled(TRAIN,expected_pool=4)
    load_dataset(TRAIN,verify=True)
else:
    prepare_train(TRAIN,OUTPUT_ROOT,SPLIT,nll,PROJECTED_CACHE_INPUT,BASE_INPUT)
with np.load(TRAIN/'dataset.npz',allow_pickle=False) as f:
    arrays = {k:f[k] for k in f.files}
np.testing.assert_array_equal(arrays['split'],SPLIT)
assert arrays['delta'].shape == (34138,7) and np.isfinite(arrays['delta']).all()
np.save(OUTPUT_ROOT/'split.npy',SPLIT)
atomic_json(OUTPUT_ROOT/'inputs_meta.json',dict(embedding=read_json(TRAIN/'manifest.json')['meta']['embedding_sha'],
            pool=4,nll=NLL_SHA,split=digest(OUTPUT_ROOT/'split.npy')))
# Identical template definition as the original CRB pipeline. Different-scene checks use frame_row.
task_id = np.unique([r['qtype'] for r in records],return_inverse=True)[1]
np.savez(TRAIN/'supervision_meta.npz',task_id=task_id)
receipt = dict(nll=NLL_SHA,pool=4,files={name:digest(TRAIN/name) for name in required},
               metadata_sha=digest(TRAIN/'supervision_meta.npz'),split_sha=hashlib.sha256(SPLIT.tobytes()).hexdigest())
atomic_json(TRAIN/'supervision_identity.json',receipt)
atomic_json(TRAIN/'version.json',version)
if SAVE_FEATURES and not FEATURE_INPUT:
    saved = OUTPUT_ROOT.parent/'supervision_features'
    saved.mkdir(exist_ok=True)
    for name in (*required,'supervision_identity.json'):
        shutil.copyfile(TRAIN/name,saved/name)
    print('Reusable features:',saved)
delta = arrays['delta']
d = degradation(delta)
audit = pd.DataFrame(dict(k=K,negative_delta_pct=100*(delta<0).mean(0),
                          mean_delta=delta.mean(0),mean_deg_pct=100*d.mean(0)))
audit.to_csv(OUTPUT_ROOT/'target_audit.csv',index=False)
display(audit)
print('QA with monotonic violation:',float((np.diff(d,axis=1)>0).any(1).mean()))
print('Train / validation / test:',np.bincount(SPLIT))
"""

QUALITY = """from internvl_router_supervision.quality import generate_pilot, validate_quality, alignment
if RUN_T5_GENERATION:
    # Run before training workers so generation gets both GPUs exclusively.
    QUALITY_INPUT = str(generate_pilot(OUTPUT_ROOT/'t5_pilot',SOURCE,records,nll_policy,SPLIT,
        TARGET_INPUT,PROJECTED_CACHE_INPUT,BASE_INPUT,per_split=PILOT_PER_SPLIT,
        seed=42,metric=QUALITY_METRIC,batch_size=GENERATION_BATCH,gpus=GPU_COUNT,
        task_filter=PILOT_TASKS))
if QUALITY_INPUT:
    validate_quality(QUALITY_INPUT,len(records),NLL_SHA)
    dest = OUTPUT_ROOT/'quality.npz'
    if Path(QUALITY_INPUT).resolve()!=dest.resolve():
        shutil.copyfile(QUALITY_INPUT,dest)
    QUALITY_INPUT = str(dest)
    display(pd.DataFrame(alignment(QUALITY_INPUT,delta)))
    atomic_json(OUTPUT_ROOT/'quality_alignment.json',alignment(QUALITY_INPUT,delta))
elif 3 in STAGES:
    raise ValueError('Stage 3 needs QUALITY_INPUT or RUN_T5_GENERATION=True')
"""

PLAN = """def specifications(preset):
    full = preset=='full'
    specs = []
    def add(stage,method,**kwargs):
        specs.append(dict(stage=stage,method=method,**kwargs))
    for method in ('T0','T1a','T1b','T2a'):
        add(1,method)
    if full:
        add(1,'T1c')
        add(1,'T2c')
    for alpha in ((.25,.5,.75) if full else (.5,)):
        add(1,'T2b',alpha=alpha)  # alpha=1 is T2a, avoid duplicate runs
    add(2,'T3a')
    for pair in (('random','task','template','question') if full else ('random','template')):
        if full:
            add(2,'T3b',pair_mode=pair)
        for weight in ((.1,.5,1.) if full else (.5,)):
            add(2,'T3c',pair_mode=pair,rank_weight=weight)
    if full:
        for epsilon in (.01,.05,.1):
            add(2,'T4a',epsilon=epsilon)
        add(2,'T4b')
    # mu units: degradation per token; temperature is in degradation units.
    for mu in ((.0001,.0004,.001) if full else (.0004,)):
        for temperature in ((.005,.01,.03) if full else (.01,)):
            add(2,'T4c',mu=mu,temperature=temperature)
    for dual_lr in ((.1,.5,1.) if full else (.5,)):
        add(2,'T4d',dual_lr=dual_lr,temperature=.01)
    for method in ('T5a','T5b'):
        add(3,method)
    if QUALITY_INPUT:
        with np.load(QUALITY_INPUT,allow_pickle=False) as q:
            has_correctness = 'correct' in q and 'full_correct' in q
        if has_correctness:
            add(3,'T5c')
        elif 3 in STAGES:
            print('T5c skipped: selected metric has no boolean correctness. Use categorical exact/custom correctness.')
    for beta in ((.25,.5,.75,1.) if full else (.5,)):
        add(3,'T5d',beta=beta) # beta=1 also probes train-only scale matching before clipping
    return specs

specs = [s for s in specifications(PRESET) if s['stage'] in STAGES and (not METHODS or s['method'] in METHODS)]
if not specs:
    raise ValueError('No selected experiments')
config = dict(epochs=EPOCHS,batch_size=BATCH_SIZE,eval_batch=EVAL_BATCH,lr=1e-4,
              weight_decay=.05,gamma=.9,budget=BUDGET,eval_budgets=list(EVAL_BUDGETS),
              oracle_seconds=ORACLE_SECONDS,require_exact_oracle=REQUIRE_EXACT_ORACLE,
              batch_group='template_id',pairs=4,quality_input=QUALITY_INPUT,
              vision_shuffle=VISION_SHUFFLE,implementation_revision='supervision-v2')
jobs = []
def add_jobs(spec,cohort='all',full_correct=False):
    key = spec['method']+'-'+hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:8]
    for seed in SEEDS:
        modes = ('E0','E1') if spec['method']=='T0' and cohort=='all' else ('E1',)
        for mode in modes:
            cfg = dict(config,quality_cohort=cohort!='all',full_correct_cohort=full_correct)
            if QUALITY_INPUT and (cohort!='all' or spec['method'].startswith('T5')):
                cfg['quality_sha'] = digest(QUALITY_INPUT)
            else:
                cfg['quality_input'] = ''
            jobs.append(dict(id=f'{cohort}/{key}/s{seed}/{mode}',spec=spec,seed=seed,mode=mode,config=cfg))
for spec in specs:
    add_jobs(spec,'quality' if spec['stage']==3 else 'all')
if 3 in STAGES:
    # Matched pilot controls; never compare a 768-QA T5 router against a 27k-QA baseline alone.
    for spec in [dict(stage=3,method='T0'),dict(stage=3,method='T3c',pair_mode='template',rank_weight=.5)]:
        add_jobs(spec,'quality')
    if any(s['method']=='T5c' for s in specs):
        # All models in this comparison train/evaluate only full-model-correct QA.
        for spec in [dict(stage=3,method='T0'),dict(stage=3,method='T5a'),dict(stage=3,method='T5c')]:
            add_jobs(spec,'full_correct',True)
# Deduplicate explicit pilot controls.
jobs = list({j['id']:j for j in jobs}.values())
atomic_json(OUTPUT_ROOT/'selected_jobs.json',jobs)
display(pd.DataFrame([dict(id=j['id'],method=j['spec']['method'],mode=j['mode'],seed=j['seed']) for j in jobs]))
print(len(jobs),'runs;',int(np.ceil(len(jobs)/GPU_COUNT)),'waves;',EPOCHS,'epochs each')
"""

FIT = """from internvl_router_supervision.runner import launch
gc.collect()
torch.cuda.empty_cache()
launch(jobs,TRAIN,OUTPUT_ROOT,SOURCE,GPU_COUNT)
"""

REPORT = """import matplotlib.pyplot as plt
rows = []
for job in jobs:
    path = OUTPUT_ROOT/job['id']/'metrics.json'
    if path.exists():
        for row in read_json(path):
            rows.append(dict(row,cohort=job['id'].split('/')[0],spec=json.dumps(job['spec'],sort_keys=True)))
table = pd.DataFrame(rows)
if table.empty:
    raise RuntimeError('No completed jobs; inspect worker.log')
table.to_csv(OUTPUT_ROOT/'metrics.csv',index=False)
summary = table.groupby(['cohort','spec','mode','split','budget'])[
    ['deg_pct','cvar95_pct','mean_k','total_tflops']].agg(['mean','std','count'])
summary.to_csv(OUTPUT_ROOT/'seed_summary.csv')
internal = table.query("split=='test'")
columns = ['job','n','budget','mean_k','deg_pct','cvar95_pct','total_tflops',
           'oracle_lower_bound_pct','oracle_feasible_pct','gap_to_feasible_oracle_pp',
           'original_policy_mean_k','original_policy_reached','original_policy_deg_pct']
display(internal[columns].sort_values(['budget','deg_pct']))
# Select configurations on VALIDATION only. Internal test is a held-out report.
validation = table.query("split=='val' and budget==@BUDGET")
selected = validation.sort_values('deg_pct').groupby(['cohort','method','mode','seed'],as_index=False).first()
selected.to_csv(OUTPUT_ROOT/'validation_selected.csv',index=False)
paired = table.pivot_table(index=['cohort','spec','seed','split','budget'],columns='mode',
                          values=['deg_pct','cvar95_pct','total_tflops'])
if {'E0','E1'}<=set(paired.columns.get_level_values(1)):
    changes = pd.DataFrame({metric:paired[(metric,'E1')]-paired[(metric,'E0')]
                           for metric in ('deg_pct','cvar95_pct','total_tflops')}).dropna(how='all').reset_index()
    changes.to_csv(OUTPUT_ROOT/'e1_minus_e0.csv',index=False)
    display(changes.query("split=='test' and budget==@BUDGET"))
# All E1 methods vs the single T0 E0 baseline, matched on cohort, seed, split and budget.
# This is a comparison to a FIXED baseline, not a per-method E0/E1 modality ablation.
keys = ['cohort','seed','split','budget']
metrics = ['deg_pct','cvar95_pct','total_tflops']
baseline = table.query("method=='T0' and mode=='E0'")[keys+metrics]
comparison = table.query("mode=='E1'").merge(baseline,on=keys,suffixes=('','_baseline_e0'))
for metric in metrics:
    comparison[metric+'_minus_baseline_e0'] = comparison[metric]-comparison[metric+'_baseline_e0']
comparison.to_csv(OUTPUT_ROOT/'e1_vs_t0_e0.csv',index=False)
display(comparison.query("split=='test' and budget==@BUDGET")[[
    'job','deg_pct','deg_pct_minus_baseline_e0','cvar95_pct_minus_baseline_e0']])
for cohort,data in internal[internal.job.isin(selected.job)].groupby('cohort'):
    fig,axes = plt.subplots(1,2,figsize=(13,4))
    for (spec,mode),group in data.groupby(['spec','mode']):
        means = group.groupby('budget')[['total_tflops','deg_pct','cvar95_pct']].mean().sort_index()
        params=json.loads(spec)
        label=params['method']+' '+mode+' '+','.join(f'{k}={v}' for k,v in params.items() if k not in ('stage','method'))
        axes[0].plot(means.total_tflops,means.deg_pct,'o-',label=label)
        axes[1].plot(means.index,means.cvar95_pct,'o-',label=label)
    axes[0].set(xlabel='Router + LLM prefill TFLOPs / QA',ylabel='Original NLL degradation (%)',title=cohort)
    axes[1].set(xlabel='Target mean K',ylabel='CVaR95 (%)')
    axes[1].legend(fontsize=7,bbox_to_anchor=(1,1))
    fig.tight_layout()
    fig.savefig(OUTPUT_ROOT/f'pareto_{cohort}.png',dpi=160,bbox_inches='tight')
    plt.show()
diagnostics=[]
for job in jobs:
    folder=OUTPUT_ROOT/job['id']
    if (folder/'within_group.json').exists():
        for group,value in read_json(folder/'within_group.json').items():
            diagnostics.append(dict(job=job['id'],group=group,**value))
if diagnostics:
    df=pd.DataFrame(diagnostics)
    df.to_csv(OUTPUT_ROOT/'within_group.csv',index=False)
    display(df)
archive=shutil.make_archive(str(OUTPUT_ROOT),'zip',root_dir=OUTPUT_ROOT.parent,base_dir=OUTPUT_ROOT.name)
display(FileLink(archive))
"""

PROTOCOL = """## Protocol và cách đọc kết quả

* **T0** Soft-BCE; **T1a/b/c** linear + Huber (standardization và signed-log scale chỉ fit train).
* **T2a/b** PAVA giảm dần, Soft-BCE; **T2c** head hai tham số `a*(K/8)^(-b)`, a sigmoid, b softplus.
  `power_fit.json` đo train fitting error trước khi diễn giải lợi ích mô hình hai tham số.
* **T3a** Huber trên signed marginal utility, có train-only scaling. Tích phân utility cho cost curve, bỏ row constant.
  **T3b** RankNet sáu output + sáu affine calibration từ validation để so sánh các transition.
  **T3c** Soft-BCE + λ RankNet từ sigmoid curve; random / same-task / same-template / exact-question,
  luôn khác frame. Temperature = train std utility từng transition; near tie < 5% std bị loại.
  Tối đa bốn partner/anchor; log số comparison thật, kể cả khi nhóm không đủ partner.
* Batch chung cho mọi model: 32 anchor + 32 partner cùng template khác frame khi có thể.
  Mỗi train QA làm anchor một lần/epoch; số exposure lớn hơn shuffle batch thông thường, áp dụng cả T0.
  Không dùng validation/test để chọn partner. Same-question có thể thiếu pair; xem logs và within_group.csv.
* **T4a** CE với epsilon; **T4b** MILP tối thiểu original train degradation dưới global token constraint.
  Chỉ dùng nhãn train. Nếu hết thời gian mà chưa chứng nhận optimality, mặc định dừng cấu hình đó;
  đặt `REQUIRE_EXACT_ORACLE=False` nếu chấp nhận nhãn xấp xỉ và đọc `train_oracle.json`.
* **T4c** soft CE từ `d+mu*K`; inference lấy `-T*log p-mu*K` để bỏ token price đã học,
  rồi áp dụng global allocation chung. **T4d** expected degradation + normalized squared budget penalty;
  argmax không bảo đảm actual mean K, nên inference cũng được budget calibration.
* Chọn checkpoint bằng **validation original-degradation tại cùng B** cho mọi objective.
  Không chọn bằng test hoặc so sánh trực tiếp loss khác đơn vị. LR nhân 0.9/epoch, AdamW 1e-4,
  weight decay .05, gradient clip 1.0. Các seed chạy cùng batch và khởi tạo tương ứng.
* `deg_pct`, `mean_k`, CVaR95 và TFLOPs dùng **cùng token-constrained allocator** cho mọi method:
  Lagrange search + positive-gain repair, bảo đảm tổng K ≤ floor(N*B). Đây là heuristic có dual bound,
  không phải exact global optimum. Bỏ ngân sách dư nếu mọi upgrade đều làm chất lượng dự đoán kém hơn.
  So sánh phải xem actual mean K và đường Pareto; mean K thấp hơn target có thể phản ánh predicted utility âm.
* `original_policy_*` chạy thêm **allocator cũ** (`calibrate_lambda` dùng real prefill TFLOPs, target mean K).
  Với T0/T1/T2/T3c, đây là phép đối chiếu trực tiếp cùng allocation protocol trước đây.
  Chỉ so sánh điểm `original_policy_reached=True` và actual mean K tương đương.
* `oracle_feasible_pct` là nghiệm feasible của cùng heuristic trên original labels;
  `oracle_lower_bound_pct` là cận dưới. True optimum nằm giữa hai số này.
  Không gọi khoảng cách tới heuristic là optimality gap chính xác; `oracle_certified` ghi trường hợp cận khớp.
* TFLOPs là ước tính matmul của router + LLM prefill từ cache trở đi, **không gồm vision encoder,
  attention-cache generation hoặc autoregressive decode**. R² chỉ phụ trợ và không dùng cho classifier/ranking thuần.
* Test luôn chấm original NLL degradation, kể cả model học smoothed/quality targets.
  T5 có thêm `*_quality_metrics.json` chấm quality gốc. So sánh T5 dùng cùng `quality` cohort;
  T5c và các controls `full_correct` chỉ train/evaluate QA full-model correct.
* Shuffle vision giữ nguyên câu hỏi và nhãn, hoán đổi visual giữa QA cùng template trên test.
  Xem `changed_frame_fraction`: nhóm nhỏ có thể không thay được frame. Không kết luận mô hình dùng vision
  chỉ từ E1 > E0; kết hợp within-template/question ranking và intervention.
  Chỉ T0 có cặp E0/E1 cùng objective. E1 của objective khác so với T0 E0 thay cả modality và objective,
  nên bảng `e1_vs_t0_e0.csv` là so sánh với baseline cố định, không tách riêng tác dụng của vision.

## T5: schema khi dùng dữ liệu đã generate

`quality.npz` dùng `allow_pickle=False`: `row_ids: int[N]` là chỉ số QA gốc, `nll_sha: scalar string`,
`full_score: float[N]`, `scores: float[N,7]`, `consistency: float[N,7]`, score trong [0,1].
T5c cần thêm `full_correct: bool[N]`, `correct: bool[N,7]` từ task-specific correctness.
Các cột theo K=8,16,32,64,128,256,512. Không lấy argmax similarity làm correctness một cách ngầm định.
Với METEOR/semantic/task scorer riêng, tính các score này bên ngoài rồi gắn NPZ cùng SHA của NLL.

Pilot generator ở notebook hỗ trợ normalized exact match hoặc token ROUGE-L F1.
Exact match chỉ dùng khi metric này phù hợp task; ROUGE-L là pilot cho open-ended, không phải DriveVQA official scorer.
T5d scale-matching dùng mean training degradation, sau đó clip [0,1]; beta grid được chọn trên validation.
Pilot độc lập theo split, không lấy QA nhạy nhất từ test. Chỉ 256 QA/split vẫn cần 6.144 lượt generation.
Đánh giá Spearman theo K là phân tích alignment; không dùng nó để chọn subset test.

Notebook này đánh giá offline trên internal test. Official downstream benchmark cần chạy generation với K đã chọn
trong pipeline official hiện có; TFLOPs/NLL offline không thay thế benchmark answer quality chính thức.
"""


RERUN_INTRO = """# Layer 17 · Chạy lại riêng T3 và T4 · implementation v2

Mặc định **33 cấu hình E1**, seed 42, 10 epoch; **17 đợt**, hai cấu hình khác nhau trên hai GPU T4.
Không train E0, T0, T1, T2 hoặc T5. Mỗi model khởi tạo mới, không dùng checkpoint T3/T4 cũ.
Stage 2 là nhóm objective allocation; không phải fine-tune tiếp stage 1.

Gắn Generation NLL Layer 17 (`router_nll.json`, `manifest.json`, `export.json`) và projected cache all-splits.
Nếu đã lưu `supervision_features`, đặt `FEATURE_INPUT` để dùng lại input cố định; vẫn gắn NLL để kiểm tra QA.
Bật Internet + T4 ×2. Các file source được nhúng trong notebook.

**Các sửa đổi có chủ đích:**

* T3b: output score chuẩn hóa riêng từng transition; calibration chỉ dùng TRAIN, bù mức utility
  trung bình của từng nhóm mà ranking trong nhóm không xác định được. Ridge ngăn slope bùng nổ.
  Đây là ranking + train-only magnitude calibration; không tuyên bố ranking thuần tự xác định magnitude.
* T3b/T3c: partner ưu tiên đúng same-task/template/question được chọn, luôn kiểm tra khác frame.
* T4d: thay penalty budget từng minibatch bằng nonnegative global dual price, cập nhật trên toàn TRAIN
  mỗi epoch; thêm entropy T=0.01. Inference dùng `-T*log p - price*K`, bỏ token price đã học,
  thay vì coi `-log p` là degradation. Global budget tính trên QA duy nhất, không tính lặp partner.
* Log thêm entropy, train expected K, dual price, score std, calibration slope và allocation histogram.
  Không ép phải có nhiều K: nếu dữ liệu/model không phân biệt được, constant allocation vẫn có thể xảy ra.

Grid T4d mới: `dual_lr = 0.1, 0.5, 1.0`, T=0.01; không phải ba giá trị penalty cũ.
Đây là sửa protocol/objective, cần so sánh v2 riêng, không nối checkpoint v1.
Output mới `/kaggle/working/supervision_t3_t4_v2_layer17` tránh ghi đè run cũ.
"""

RERUN_PROTOCOL = """## Protocol v2

T3a: Huber trên utility; T3b: RankNet + calibration utility bằng train group priors và positive ridge slope;
T3c: Soft-BCE + lambda RankNet (random/task/template/question × 0.1/0.5/1.0).
T4a: threshold CE; T4b: exact train-oracle CE; T4c: cost-aware soft CE.
T4d: expected degradation + T sum(p log p) + dual*(mean K/B-1), normalize quality terms by train mean d.
Dual khởi tạo bằng train-label entropy oracle, sau đó cập nhật từ predicted mean K của toàn train.
Không dùng validation/test labels để cập nhật dual hoặc fit calibration.

Best checkpoint của tất cả model chọn theo validation original-degradation B=64. Test dùng original labels.
K=8,16,32,64,128,256,512; eval B=32,64,128. Allocator token-feasible chung và allocator TFLOPs cũ
được báo riêng. Kiểm tra actual mean K và reached trước khi so sánh.
Exact train-oracle T4b có time limit, mặc định dừng nếu không chứng nhận optimality.

Mỗi train QA làm anchor một lần/epoch, thêm partner để rank; T4d chỉ dùng anchor trong pointwise objective.
Loss khác đơn vị không so sánh trực tiếp. Checkpoint/optimizer/RNG lưu từng epoch.
TFLOPs chỉ gồm router + LLM prefill từ cache. Internal NLL không thay thế official answer scoring.

Kiểm thử tổng hợp không chứng minh v2 sẽ tốt hơn trên dữ liệu thật. Nếu allocation lại tập trung K=64,
xem histogram, entropy, utility std và dual trước khi kết luận.
"""


def payload_files():
    files = source_files()
    files['internvl_router_crb/__init__.py'] = (ROOT/'internvl_router_crb/__init__.py').read_text(encoding='utf8')
    files['router_reference_experiment.py'] = (ROOT/'drivelm_analysis/router_reference_experiment.py').read_text(encoding='utf8')
    files['router_oracle.py'] = (ROOT/'drivelm_analysis/router_oracle.py').read_text(encoding='utf8')
    files['router_kaggle.py'] = (ROOT/'drivelm_analysis/router_kaggle.py').read_text(encoding='utf8')
    for path in sorted((ROOT/'internvl_router_supervision').glob('*.py')):
        files['internvl_router_supervision/'+path.name] = path.read_text(encoding='utf8')
    return files


def build():
    base = json.loads((ROOT/'notebooks/kaggle_router_layer17_train_four.ipynb').read_text(encoding='utf8'))
    files=payload_files()
    setup = setup_cell(base,files,'supervision_t3_t4_v2',('internvl_router_crb','internvl_router_supervision',
                         'router_reference_experiment','router_oracle','router_kaggle','drivevqa_eval'))
    # Explicit extra dependency for MILP. Upstream setup already installs its pinned requirements.
    setup += "\nsubprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','scipy==1.14.1'],check=True)\n"
    intro = RERUN_INTRO
    sources = [intro,setup,CONFIG,'## 1 · Frozen input và target audit',PREP,
               '## 2 · T5 pilot tùy chọn: generate trước khi train',QUALITY,
               '## 3 · Lập grid thực nghiệm',PLAN,RERUN_PROTOCOL,
               'from internvl_router_supervision.selfcheck import run\nrun()',
               '## 4 · Train trên hai GPU · log và checkpoint từng epoch',FIT,
               '## 5 · Kết quả internal test và E1 − E0',REPORT]
    base['cells'] = []
    for i,source in enumerate(sources):
        markdown = i==0 or source.startswith('## ')
        cell = dict(id=f'supervision-{i}',cell_type='markdown' if markdown else 'code',metadata={},
                    source=(source.strip()+'\n').splitlines(True))
        if not markdown:
            compile(source,cell['id'],'exec')
            cell.update(execution_count=None,outputs=[])
        base['cells'].append(cell)
    OUTPUT.write_text(json.dumps(base,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    RERUN_OUTPUT.write_text(OUTPUT.read_text(encoding='utf8'),encoding='utf8')


if __name__=='__main__':
    build()
