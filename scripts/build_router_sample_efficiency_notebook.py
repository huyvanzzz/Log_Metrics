"""Build Kaggle notebook for E0/E1 with nested, proportionally sampled QA sets."""
import json

from build_router_spatial_notebook import (ROOT, CONFIG as BASE_CONFIG, PREFLIGHT,
                                           GENERATE, source_files, setup_cell)

OUTPUT = ROOT/'notebooks/kaggle_router_layer17_e0_e1_samples.ipynb'

INTRO = """# DriveLM · E0 text-only và E1 theo lượng dữ liệu train

Giữ nguyên 3.412 QA validation và 3.413 QA internal test. Chỉ thay số QA train của Generation NLL Layer 17.
E0 đọc toàn bộ câu hỏi bằng TextRouter. E1 dùng CurveRouter gốc với câu hỏi và 16 visual token/camera sau
mean pooling 4×4. Notebook huấn luyện lại cả hai baseline 100% để đối chiếu cùng môi trường và seed.

| Tỷ lệ của train | Số QA | Cặp train độc lập |
|---:|---:|---|
| 30% | 8.194 | E0, E1 |
| 50% | 13.657 | E0, E1 |
| 80% | 21.850 | E0, E1 |
| 100% | 27.313 | E0, E1 |

**Đầu vào** · Bật Internet và GPU (ưu tiên T4 ×2). Chạy cell setup đầu tiên đến khi in **Setup complete**.
Gắn Generation NLL train tại `docs/router-result/data-router-generation/router-generation-34000`
(`router_nll.json`, `manifest.json` và `export.json`) cùng projected cache đủ tất cả split.
Phần train dùng trực tiếp nhãn đo sẵn. Model gốc và adapter dùng để trích xuất input cố định cho E0/E1.
Có thể đặt HF_TOKEN trong Kaggle Secrets nếu cần.

Để thử theo phiên, đặt TRAIN_RATES = (100, 30) rồi gắn lại output, đặt RESUME_ROOT và chạy (50, 80).
Giữ nguyên seed, code và thư viện. Checkpoint được lưu sau mỗi epoch. Các đường so sánh hoàn chỉnh cần đủ tám model.
Phần official tùy chọn cần thêm prompt attention test và dữ liệu benchmark như E1.
"""

CONFIG = """if 'BUILD_ID' not in globals():
    raise RuntimeError('Run the setup cell first')
import gc, os, shutil
import numpy as np
import pandas as pd
import torch
from IPython.display import display, FileLink, Image
from internvl_benchmark.store import atomic_json, read_json, digest
from internvl_router_reg.state import execution_identity
from internvl_router_crb import BUDGET
from internvl_router_crb.data import prepare_train, prepare_test, train_inputs, discover
from internvl_router_crb.reference import SPLIT
from internvl_router_crb.runner import waves, bundle
from internvl_router_crb.training import RECIPE10, route
from internvl_router_scaling.sampling import RATES, MODELS, export, materialize
from internvl_router_scaling.report import distributions, chart

GENERATION_NLL = ''          # file router_nll.json
PROJECTED_CACHE_INPUT = ''   # folder with projected.npy, index.json and manifest.json
BASE_INPUT = ''
TRAIN_RATES = (50,)
SAMPLE_SEED = 42
RESUME_ROOT = ''             # unpacked scaling_layer17 folder
RUN_OFFICIAL = True
OFFICIAL_RATES = TRAIN_RATES
OFFICIAL_MODELS = ('E1',)
PROMPT_ATTENTION_INPUT = ''
PREPARED_INPUT = ''
BENCH_BATCH = 8
GENERATION_GPUS = 2

if not TRAIN_RATES or len(set(TRAIN_RATES)) != len(TRAIN_RATES) or not set(TRAIN_RATES)<=set(RATES):
    raise ValueError('Choose distinct rates from 30, 50, 80, 100')
if not torch.cuda.is_available():
    raise RuntimeError('Enable a Kaggle GPU')
""" + BASE_CONFIG[BASE_CONFIG.index('if not os.environ.get('):BASE_CONFIG.index("print(OUTPUT_ROOT, VARIANTS")].replace(
    'spatial_layer17','scaling_layer17').replace("glob('*/checkpoints')","glob('p*/*/checkpoints')").replace(
    'budget=BUDGET)', 'budget=BUDGET, sampling_seed=SAMPLE_SEED)') + """
print(OUTPUT_ROOT, torch.cuda.get_device_name(), 'Recipe:', RECIPE10, 'Target mean K:', BUDGET)
"""

SAMPLING = """## 1 · Kiểm tra phân bố mẫu trước khi train

Tạo tập lồng nhau ở cấp **QA**. Mẫu được rút từ đúng 27.313 dòng train. Một frame có thể được giữ một phần QA.
Tất cả câu hỏi còn lại của frame đó vẫn thuộc train gốc. Không chuyển bất kỳ dòng nào sang validation hoặc test.

1. Tính số QA mục tiêu bằng làm tròn gần nhất, 0,5 làm tròn lên. Phân bổ theo tỷ lệ từng question type.
2. Trong từng loại, dùng đúng template E1: thay nội dung trong ngoặc nhọn bằng `<object>`, cắt khoảng trắng hai đầu
   và chuyển sang chữ thường. Tính quota theo tần suất trong 100% train.
3. Lấy phần nguyên rồi cấp phần dư cho nhóm có phần lẻ cao nhất, bảo toàn số đã chọn ở tỷ lệ trước.
   Xáo QA trong mỗi nhóm đúng một lần, dùng prefix cho các tỷ lệ. Seed chỉ điều khiển thứ tự và phá hoà.
4. Xuất chỉ số dòng QA gốc (bắt đầu tại 0), kiểm tra kích thước, tính lồng nhau và hai holdout cố định.
   Không áp dụng α lần nữa. NLL và degradation không tham gia chọn mẫu.

`max_task_pp` và `max_joint_pp` là chênh lệch tỷ trọng lớn nhất theo điểm phần trăm.
`joint_tv_pct` = 50 × tổng chênh lệch tuyệt đối giữa hai phân bố xác suất của loại câu hỏi × template.
Nhóm hiếm có thể có quota nhỏ hơn 1. Tỷ trọng gần nhau vẫn có thể đi kèm độ phủ thấp.
"""

DRAW = """nll = discover(GENERATION_NLL, 'router_nll.json', 'reference_source', 'full_generation')
records, policy = train_inputs(nll, SPLIT)
coverage = export(OUTPUT_ROOT, records, SPLIT, seed=SAMPLE_SEED)
stats, by_type = distributions(OUTPUT_ROOT)
assert stats.questions.tolist() == [8194,13657,21850,27313]
print('Frame split (QA):', np.bincount(SPLIT))
display(stats)
display(by_type)
display(Image(filename=str(OUTPUT_ROOT/'sampling/distribution.png'),width=1150))
print('QA indices and distribution CSVs:', OUTPUT_ROOT/'sampling')
del records
gc.collect()
"""

SETUP_DATA = """prepare_train(TRAIN, OUTPUT_ROOT, SPLIT, nll, PROJECTED_CACHE_INPUT, BASE_INPUT)
base = np.load(TRAIN/'dataset.npz',allow_pickle=False)
np.testing.assert_array_equal(base['split'], SPLIT)
assert base['delta'].shape == (34138,7)
assert np.isfinite(base['delta']).all()
base.close()
sizes = {}
for pct in TRAIN_RATES:
    dataset, run = materialize(TRAIN, OUTPUT_ROOT, pct)
    ids = np.load(run/'split.npy',allow_pickle=False)
    sizes[pct] = [int((ids==idx).sum()) for idx in (0,1,2)]
display(pd.DataFrame.from_dict(sizes,orient='index',columns=['Train','Validation','Internal test']))
print('Frozen E0/E1 inputs ready')
"""

TRAINING = """## 3 · Train E0 và E1

Tám lượt train độc lập. Dùng nguyên `internvl_router_crb.training.fit`, cùng seed 42, AdamW, 10 epoch, batch 64,
LR 10⁻⁴, Soft BCE trên 7 giá trị degradation. Checkpoint tốt nhất theo validation MSE, phá hoà theo validation loss.
Cùng số epoch nên tập ít QA có ít bước optimizer hơn. Có thể xem từng log trong thư mục p30, p50, p80 hoặc p100.

Đầu vào E0 chỉ có text. E1 nhận thêm 96 token visual. Mỗi mức có chung train IDs cho hai router.
Các QA train bị loại được đánh dấu −1. Trainer chỉ chọn dòng split = 0, không thay vị trí hay nhãn QA.
Trên hai GPU, E0 và E1 chạy đồng thời. Trên một GPU, chúng chạy lần lượt. Nếu phiên bị gián đoạn,
gắn lại output đầy đủ qua RESUME_ROOT. Chỉ khôi phục checkpoint tự tạo.
"""

FIT = """from internvl_router_scaling.report import tables
for pct in TRAIN_RATES:
    inputs, run = TRAIN/f'p{pct}', OUTPUT_ROOT/f'p{pct}'
    print(f'{pct}% · {sizes[pct][0]:,} QA')
    for pair in waves('train', MODELS, inputs, run, SOURCE):
        print('Finished', pair)
        for variant in pair:
            saved = read_json(run/variant/'offline.json')
            print(variant, 'best epoch', saved['meta']['best']['epoch'],
                  'validation MSE', saved['val']['mse'])
    tables(OUTPUT_ROOT)
    print('Saved',run)
"""

SUMMARY = """## 4 · Đọc kết quả trên cùng QA

Hai cột Pareto dùng riêng validation và internal test. Trục x gồm router và LLM prefill, trục y là degradation trung bình.
Góc dưới trái tốt hơn. Mỗi đường chỉ nối các điểm không bị trội của chính cấu hình đó. CSV giữ đủ 40 mức λ,
điểm đã hiệu chỉnh, bảy Fixed K và Oracle. Các chấm lớn biểu diễn mục tiêu K trung bình 64, hiệu chỉnh riêng từng split
bằng dự đoán theo policy gốc. Kiểm tra cột reached trước khi kết luận về chất lượng ở cùng budget.

Biểu đồ learning curve cho thấy ảnh hưởng của kích thước train tới MSE, MAE, R², mean degradation,
CVaR95 (5% QA có degradation lớn nhất) và gain so với fixed K cùng chi phí. File per_budget.csv
lưu MSE và R² từng K. Allocation đo tỷ lệ QA được gán vào từng K. Chọn checkpoint chỉ dùng validation.
"""

COMPARE = """metrics, changes = chart(OUTPUT_ROOT,BUDGET)
internal = metrics.query("split == 'test'").sort_values(['variant','rate'])
columns = ['variant','rate','questions','epoch','reached','mean_k','tflops','deg_pct','cvar95_pct',
           'gain_pct','mse','mae','global_r2','mean_r2','bce']
display(internal[columns].round(6))
print('Validation')
display(metrics.query("split == 'val'")[columns].round(6))
print('Delta = smaller subset minus same model at 100%. Negative deg_pct means improvement in percentage points.')
if len(changes):
    display(changes.query("split == 'test' and model == baseline").round(6))
    print('Delta = E1 minus E0 at the same train fraction.')
    display(changes.query("split == 'test' and model != baseline").round(6))
if len(internal)!=8:
    print('Partial run. Attach the output folder to a subsequent session to finish the other pairs.')
if not internal.reached.all():
    print('Budget unmatched: exclude these operating points from matched-K conclusions.')
for file in ('pareto_val','pareto_test','learning_curve','relative_to_full','by_k','history'):
    chart_path = OUTPUT_ROOT/(file+'.png')
    if chart_path.exists():
        display(Image(filename=str(chart_path),width=1220))
display(FileLink(str(OUTPUT_ROOT/'comparison.pdf')))
display(FileLink(str(bundle(OUTPUT_ROOT,'train'))))
"""

EXTRA = """## 5 · Official test tùy chọn

RUN_OFFICIAL mặc định tắt. Bật sau khi có checkpoint để chạy generation trên toàn bộ 16.817 QA official
cho mỗi cấu hình trong OFFICIAL_RATES. Cần gắn prompt attention official Layer 17 và dữ liệu all-splits.
Có thể chia từng cặp theo phiên vì chi phí generate cao. λ được hiệu chỉnh theo cùng mean K = 64 mà không dùng
nhãn test. Phần này xuất các metric ngôn ngữ và ACC overall trên 7.525 QA có nhãn, tách khỏi internal test.
"""

OFFICIAL_PLAN = """if RUN_OFFICIAL:
    from internvl_router_crb.benchmark import plan
    if not OFFICIAL_RATES or not set(OFFICIAL_RATES) <= set(RATES):
        raise ValueError('Choose OFFICIAL_RATES from the trained budgets')
    if not OFFICIAL_MODELS or not set(OFFICIAL_MODELS) <= set(MODELS):
        raise ValueError('Choose OFFICIAL_MODELS from E0, E1')
    reader = prepare_test(TEST, OUTPUT_ROOT, PROJECTED_CACHE_INPUT, PROMPT_ATTENTION_INPUT, BASE_INPUT,
                          PREPARED_INPUT, str(TRAIN/'merged') if (TRAIN/'merged').exists() else '')
    jobs = []
    for pct in OFFICIAL_RATES:
        trained = OUTPUT_ROOT/f'p{pct}'
        for name in OFFICIAL_MODELS:
            receipt = read_json(trained/name/'model.json')
            classes = route(TEST, trained, OFFICIAL/f'p{pct}', name)
            plan(TEST, OFFICIAL/f'p{pct}', reader, name, classes, BENCH_BATCH, receipt['best_sha'])
            jobs.append((pct,name))
    gc.collect()
    torch.cuda.empty_cache()
"""


def build():
    nb = json.loads((ROOT/'notebooks/kaggle_router_layer17_train_four.ipynb').read_text(encoding='utf8'))
    files = source_files()
    for path in sorted((ROOT/'internvl_router_scaling').glob('*.py')):
        if not path.name.startswith('test_'):
            files[path.relative_to(ROOT).as_posix()] = path.read_text(encoding='utf8')
    files['internvl_router_crb/__init__.py'] = (ROOT/'internvl_router_crb/__init__.py').read_text(encoding='utf8')
    setup = setup_cell(nb, files, 'scaling', ('internvl_router_crb','internvl_router_scaling','drivevqa_eval'))
    official = """if RUN_OFFICIAL:
    from drivevqa_eval.score import score_rows
    from internvl_router.bench_worker import configuration_plan
    from internvl_router.state import BenchmarkStore
    from internvl_router_crb.parallel import parallel_generate
    summaries = []
    for pct in OFFICIAL_RATES:
        folder = OFFICIAL/f'p{pct}'
        for job in OFFICIAL_MODELS:
            parallel_generate(TEST, folder, SOURCE, max_gpus=GENERATION_GPUS, name=job)
            root = folder/job
            policy = read_json(root/'config.json')
            _, _, ks, batches = configuration_plan(root, policy, job)
            items = BenchmarkStore(root, policy, job, batches).finalized_rows()
            if len(items)!=16817 or not np.array_equal([r['k'] for r in items],ks):
                raise ValueError('Official order or selected K differs')
            scores = score_rows(items)
            overall = scores['acc']['overall']
            assert overall['count']==7525
            atomic_json(root/'scores.json',scores)
            summaries.append(dict(rate=pct,variant=job,mean_k=ks.mean(),**scores['metrics_display'],
                                  ACC_Overall=overall['acc']))
            pd.DataFrame(summaries).to_csv(OUTPUT_ROOT/'official.csv',index=False)
            display(pd.DataFrame(summaries))
    display(FileLink(str(bundle(OUTPUT_ROOT,'test'))))
"""
    content=[('markdown',INTRO), ('code',setup), ('code',CONFIG), ('markdown',SAMPLING), ('code',DRAW),
             ('markdown','## 2 · Chuẩn bị text embedding, visual cache và manifest cho từng mức'),
             ('code',SETUP_DATA), ('markdown',TRAINING), ('code',FIT), ('markdown',SUMMARY), ('code',COMPARE),
             ('markdown',EXTRA), ('code','if RUN_OFFICIAL:\n'+'\n'.join('    '+l for l in PREFLIGHT.splitlines())),
             ('code',OFFICIAL_PLAN), ('code',official)]
    nb['cells']=[]
    for i,(kind,body) in enumerate(content):
        cell=dict(id=f'qa-scale-{i}',cell_type=kind,metadata={},source=(body.strip()+'\n').splitlines(keepends=True))
        if kind=='code':
            compile(body, cell['id'], 'exec')
            cell.update(outputs=[],execution_count=None)
        nb['cells'].append(cell)
    OUTPUT.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf8')


if __name__=='__main__':
    build()
