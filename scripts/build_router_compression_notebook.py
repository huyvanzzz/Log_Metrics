"""Build the self-contained Kaggle notebook for E1 vs the MetaCompress family."""
import json

from build_router_spatial_notebook import (ROOT, PREFLIGHT, GENERATE, PLAN, source_files, setup_cell)

OUTPUT = ROOT/'notebooks/kaggle_router_layer17_metacompress.ipynb'

INTRO = """# DriveLM · So sánh E1 với ba cách nén visual token

**Câu hỏi thực nghiệm** · Học cách tổng hợp 256 token thành 16 slot mỗi camera có giúp ước lượng degradation
chính xác hơn mean pooling 4×4 không? Chạy bốn router với cùng split, seed, nhãn và ngân sách trung bình.

| Tên trong bảng | Cách tạo 16 token/camera | Đầu ra |
|---|---|---|
| E1 | Mean pooling MP4 của repo trước projection | CLS → 7 logits |
| E1-Meta | MetaCompress với 16 query học được, chia sẻ giữa 6 camera | CLS → 7 logits |
| E2 | FiLM trên query theo token cuối hợp lệ của câu hỏi | CLS → 7 logits |
| E3 | FiLM theo 7 embedding ngân sách, một bộ trọng số Transformer | 1 logit/K, head dùng chung |

### Dữ liệu Kaggle

Bật Internet và GPU, ưu tiên T4 ×2. Gắn hai nguồn đã giải nén.

* [Projected cache all-splits](https://www.kaggle.com/datasets/huynguyn12123/internvl-cache-connector)
  có `projected.npy`, `index.json`, `manifest.json`. E1 dùng bản pooled FP16 theo frame.
  Các nhánh học nén đọc token gốc FP16 [6,256,2048] trước pooling. Khi đủ chỗ, notebook chép một lần
  3.673 frame train (khoảng 21,5 GiB) sang /kaggle/tmp để tránh đọc ngẫu nhiên từ dataset mount.
* Generation NLL train ở `docs/router-result/data-router-generation/router-generation-34000` gồm
  `router_nll.json`, `export.json`, `manifest.json`. Dùng nhãn của 34.138 QA đã đo bằng Top-K Layer 17.
  Attention α=0.7 đã được dùng khi đo nhãn. Các router học trực tiếp từ projected cache và câu hỏi.
* Khi bật RUN_OFFICIAL, gắn thêm [prompt attention official](https://www.kaggle.com/datasets/huynguyn12123/attention-internvl)
  và chuẩn bị checkpoint như E1. Dùng Kaggle Secret HF_TOKEN nếu cần.

**Chạy từ cell thiết lập đầu tiên**. Khi thấy `Setup complete`, kiểm tra đường dẫn và cấu hình ở cell kế.
Có thể chia nhiều phiên bằng VARIANTS, SEEDS và RESUME_ROOT. Để trống đường dẫn nếu chỉ có một bản dữ liệu phù hợp.
"""

CONFIG = """if 'BUILD_ID' not in globals():
    raise RuntimeError('Run the setup cell before configuration')
import gc, os, shutil
import numpy as np
import pandas as pd
import torch
from IPython.display import display, FileLink
from internvl_benchmark.store import atomic_json, digest, read_json
from internvl_router_reg.state import execution_identity
from internvl_router_crb.data import prepare_train, prepare_test as official_inputs, NLL_SHA, CACHE_ID
from internvl_router_crb.reference import SPLIT
from internvl_router_crb.training import RECIPE10
from internvl_router_crb.runner import waves, bundle
from internvl_router_compression import VARIANTS as ALL, LITE
from internvl_router_compression.experiment import route, lite_gate
from internvl_router_compression.inputs import Inputs, visual_source
from internvl_router_compression.worker import launch

GENERATION_NLL = ''          # router_nll.json
PROJECTED_CACHE_INPUT = ''   # directory with projected.npy
BASE_INPUT = ''
RESUME_ROOT = ''             # previously saved, unpacked compression_layer17
VARIANTS = ALL               # ('E1', 'E1-Meta', 'E2', 'E3')
SEEDS = (42,)                # E1 recipe; use (42, 43, 44) for paired repeats
BUDGET = 64
GPU_COUNT = min(2, torch.cuda.device_count())
STAGE = 'auto'               # True / False / 'auto'
BUDGET_CHUNK = 2             # E3 & Lite parallel K per transformer/pool call, 1..7
SPATIAL_POSITION = False     # True enables shared learned 16x16 input positions for all learned variants
AUTO_LITE = True             # gated only by validation MSE
RUN_OFFICIAL = False
OFFICIAL_VARIANTS = VARIANTS
OFFICIAL_SEEDS = SEEDS[:1]
PROMPT_ATTENTION_INPUT = ''
PREPARED_INPUT = ''
BENCH_BATCH = 8

if not 1 <= GPU_COUNT <= min(2, torch.cuda.device_count()):
    raise RuntimeError('Enable GPU in Kaggle and check GPU_COUNT')
if not VARIANTS or not set(VARIANTS) <= set(ALL) or not SEEDS or BUDGET not in (8,16,32,64,128,256,512):
    raise ValueError('Check VARIANTS, SEEDS and BUDGET')
if len(set(SEEDS)) != len(SEEDS) or len(set(VARIANTS)) != len(VARIANTS) or not 1 <= BUDGET_CHUNK <= 7:
    raise ValueError('Use distinct variants and seeds and chunk between 1 and 7')
if not os.environ.get('HF_TOKEN'):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        pass
TRAIN, TEST = WORK/'train', WORK/'official'
OFFICIAL = OUTPUT_ROOT/'official'
for directory in (TRAIN, TEST, OFFICIAL):
    directory.mkdir(parents=True, exist_ok=True)
if RESUME_ROOT:
    previous = Path(RESUME_ROOT)
    if not (previous/'version.json').is_file():
        raise ValueError('Select an unpacked compression_layer17 run with version.json')
    if previous.resolve() != OUTPUT_ROOT.resolve():
        if any(OUTPUT_ROOT.glob('*/checkpoints')):
            raise RuntimeError('Resume into an empty work directory')
        shutil.copytree(previous, OUTPUT_ROOT, dirs_exist_ok=True)
options = dict(chunk=BUDGET_CHUNK, spatial_position=SPATIAL_POSITION)
version = dict(build=BUILD_ID, runtime=execution_identity('benchmark'), budget=BUDGET, options=options)
if (OUTPUT_ROOT/'version.json').exists() and read_json(OUTPUT_ROOT/'version.json') != version:
    raise ValueError('Use the same software, architecture and budget to resume')
for directory in (TRAIN, TEST, OUTPUT_ROOT):
    atomic_json(directory/'version.json', version)
print('GPU count', GPU_COUNT, 'Variants', VARIANTS, 'Seeds', SEEDS)
print('Pinned E1', RECIPE10, 'Mean K', BUDGET)
print(OUTPUT_ROOT)
"""

DATA = """prepare_train(TRAIN, OUTPUT_ROOT, SPLIT, GENERATION_NLL, PROJECTED_CACHE_INPUT, BASE_INPUT)
frames = visual_source(TRAIN, PROJECTED_CACHE_INPUT, STAGE)
with np.load(TRAIN/'dataset.npz') as arrays:
    assert np.array_equal(arrays['split'], SPLIT)
    assert arrays['delta'].shape == (34138,7) and np.isfinite(arrays['delta']).all()
    last = arrays['q_tokens'][arrays['q_offsets'][1:]-1]
    tr = SPLIT == 0
    print('Unique final token IDs (train)', len(np.unique(last[tr])),
          'Most common share', round(np.bincount(last[tr]).max()/tr.sum(), 4))
audit = dict(nll=NLL_SHA, cache=CACHE_ID, dataset=digest(TRAIN/'manifest.json'),
             split=digest(OUTPUT_ROOT/'split.npy'), pooled=digest(TRAIN/'pooled.json'),
             counts=np.bincount(SPLIT).tolist())
atomic_json(OUTPUT_ROOT/'audit.json', audit)
atomic_json(TRAIN/'training_job.json', dict(frames=frames, options=options, budget=BUDGET))
print(audit)
"""

CHECK = """from internvl_router_compression.model import make_model
from internvl_router.config import K_VALUES
from internvl_router.training import seed_everything, precision

@torch.no_grad()
def check_models():
    precision()
    sample = Inputs(TRAIN, frames, 'cuda:0')
    rows = np.flatnonzero(sample.a['split'] == 0)[:2]
    info = []
    for name in ALL + (LITE,):
        seed_everything(42)
        model = make_model(name, **options).cuda().eval()
        visual, question, mask = sample.batch(name, rows)
        logits = model(visual, question, mask)
        assert logits.shape == (len(rows), 7) and torch.isfinite(logits).all()
        row = dict(variant=name, parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   tokens_per_camera=16, output=list(logits.shape))
        if name != 'E1':
            x = model.project(visual)
            text = model.question_proj(model.question_norm(question.float()))
            slot_queries = model.queries(text, mask)
            z, weights = model.compress(x, model.k_proj(x), slot_queries)
            assert z.shape == weights.shape == (len(rows), 7 if name in ('E3', LITE) else 1, 6, 16, 256)
            torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[...,0]))
            row.update(matrix=list(weights.shape), max_sum_error=(weights.sum(-1)-1).abs().max().item())
            if name == 'E1-Meta':
                reference = logits.clone()
            if name == 'E2':
                torch.testing.assert_close(reference, logits)
        info.append(row)
    return pd.DataFrame(info)
print('K:', K_VALUES)
display(check_models())
gc.collect()
torch.cuda.empty_cache()
"""

TRAINING = """def collect_metrics():
    records = []
    for name in (*ALL,LITE):
        for seed in SEEDS:
            path = OUTPUT_ROOT/f'{name}_{seed}'/'result.json'
            if path.exists():
                records.extend(read_json(path)['metrics'])
    return pd.DataFrame(records)

def run_group(variants):
    jobs = [(variant,seed) for seed in SEEDS for variant in variants]
    for _ in launch(jobs, TRAIN, OUTPUT_ROOT, SOURCE, GPU_COUNT):
        collect_metrics().to_csv(OUTPUT_ROOT/'metrics.csv', index=False)

run_group(VARIANTS)
table = collect_metrics()
decision = lite_gate(table.to_dict('records'), SEEDS)
atomic_json(OUTPUT_ROOT/'lite_decision.json', decision)
print('Lite validation gate', decision)
if AUTO_LITE and decision['run']:
    run_group((LITE,))
table = collect_metrics()
display(table.query("split == 'val'")[['variant','seed','best_epoch','mse','mae','global_r2','mean_k','reached']])
"""

REPORT = """from internvl_router.config import K_VALUES
from internvl_router_reg.losses import predict_numpy
import matplotlib.pyplot as plt

table = collect_metrics()
internal = table.query("split == 'test'").set_index(['variant','seed']).sort_index()
quality = ['mse','global_r2','mean_r2','mae','loss','allocation_accuracy','mean_k','deg_pct','cvar95_pct','gain_pct']
expense = ['parameters','router_gflops','total_tflops','router_ms','forward_extra_mib','train_peak_mib','epoch_s']
per_k = [f'r2_{k}' for k in K_VALUES]
display(internal[['reached']+quality])
display(internal[expense])
display(internal[per_k])
summary = internal[quality+expense+per_k].groupby(level='variant').agg(['mean','std'])
summary.to_csv(OUTPUT_ROOT/'summary.csv')
display(summary[quality])
pairs = []
for control, name in [('E1','E1-Meta'),('E1','E2'),('E1','E3'),('E1-Meta','E2'),('E1-Meta','E3'),('E3',LITE)]:
    if not {control,name} <= set(internal.index.get_level_values('variant')):
        continue
    a, b = internal.loc[control], internal.loc[name]
    common = a.index.intersection(b.index)
    diff = b.loc[common,quality+expense] - a.loc[common,quality+expense]
    matched = a.loc[common,'reached'] & b.loc[common,'reached']
    diff.loc[~matched, ['deg_pct','cvar95_pct','allocation_accuracy','gain_pct']] = np.nan
    diff.insert(0,'comparison',f'{name} minus {control}')
    diff.insert(1,'matched_k',matched)
    pairs.append(diff.reset_index())
if pairs:
    contrast = pd.concat(pairs, ignore_index=True)
    contrast.to_csv(OUTPUT_ROOT/'paired.csv', index=False)
    display(contrast)

fig, axes = plt.subplots(1,2,figsize=(13,4),layout='constrained')
truth = None
for name, records in internal.groupby(level='variant'):
    predictions = []
    for variant, seed in records.index:
        with np.load(OUTPUT_ROOT/f'{variant}_{seed}'/'test.npz') as values:
            if truth is None:
                truth = values['target']
                order = values['rows']
            assert np.array_equal(values['rows'], order) and np.array_equal(values['target'], truth)
            predictions.append(predict_numpy(values['logits']).mean(0))
    axes[0].plot(range(7), np.mean(predictions,0)*100, marker='o', label=name)
    axes[1].plot(range(7), records[per_k].mean().values, marker='o', label=name)
axes[0].plot(range(7), truth.mean(0)*100, '--', color='black', label='Generation NLL')
for ax,title,y in zip(axes, ['Degradation by budget', 'Prediction quality by budget'], ['Mean degradation (%)','R²']):
    ax.set(xticks=range(7),xticklabels=K_VALUES, xlabel='K',ylabel=y,title=title)
    ax.grid(axis='y', alpha=.2)
    ax.legend(fontsize=8)
fig.savefig(OUTPUT_ROOT/'comparison.png', dpi=155)
plt.show()
display(FileLink(str(bundle(OUTPUT_ROOT, 'train'))))
"""

DETAILS = r"""## 1 · Kiểm tra đầu vào và chia theo frame

Lấy 27.313 QA train, 3.412 validation và 3.413 internal test của E1. Mỗi frame chỉ thuộc một split.
Vision encoder và embedding table của InternVL được đóng băng. Mô hình chỉ cập nhật router và module nén.
Text input giữ đủ các token câu hỏi của E1 cùng mask. E2 lấy token cuối hợp lệ sau phép chiếu chung
2048 → 256 của router, trước khi thêm position và type. Bảng thống kê token cuối giúp phát hiện trường hợp
nhiều câu hỏi có chung dấu kết thúc.

Nhãn mềm tại từng K là $1-\min(1,\exp(-\Delta NLL_K))$. Dùng Soft BCE trên 7 logits như E1.
"""

ARCHITECTURE = r"""## 2 · Kiểm tra số slot, phân bố trọng số và đầu ra

$X=\operatorname{Linear}(\operatorname{LN}(V))$. Mỗi camera có chung bộ 16 query, $P=\operatorname{softmax}(QK^T/16)$
trên 256 vị trí nguồn và $Z=PX$. Thêm embedding camera, slot và loại token sau nén.
Mặc định dùng đúng công thức X. Bật SPATIAL_POSITION cho một lần chạy riêng nếu muốn thêm embedding
vị trí 16×16 trước khi tính K và V như trong sơ đồ. Chỉ số camera không tham gia softmax.

**E2** có lớp FiLM cuối khởi tạo bằng 0. Câu hỏi tác động lên query và được giữ nguyên trong chuỗi fusion.
**E3** chiếu X và key một lần, tạo bảy bộ query từ embedding của K, rồi ghép từng bộ 96 visual token
với cùng câu hỏi và mask. Cả bảy nhánh dùng chung Transformer 2 block, 4 head, FFN 512 và head vô hướng.
Chia K thành từng nhóm và checkpoint activation ở E3 để giữ batch 64. Mỗi nhánh đều giữ 16 slot/camera,
kể cả K=8. K chỉ điều kiện hoá phép nén, chưa thực hiện pruning ở bước này.

Mở cell mã nguồn bên dưới để xem các hàm `queries`, `compress`, `branch` và `forward`.
"""

PROTOCOL = """## 3 · Train và chọn checkpoint

E1 dùng CurveRouter MP4 nguyên bản. Tất cả cấu hình dùng AdamW, 10 epoch, batch 64, LR 1e−4,
soft BCE, cùng thứ tự minibatch theo seed. Chọn checkpoint bằng MSE trên validation, phá hoà bằng validation BCE.
Không thêm loss tái tạo hay attention supervision. Checkpoint `latest.pt` lưu sau từng epoch.
Xem file log của từng model trong `/kaggle/working/compression_layer17`. Có thể chạy theo nhóm,
gắn lại output rồi đặt RESUME_ROOT. Nếu hết VRAM, giảm BUDGET_CHUNK xuống 1 và dùng thư mục output mới.

**Điều kiện E3-Lite** · Khi đủ các seed đã chọn, chạy thêm E3-Lite nếu MSE validation trung bình của E3
thấp hơn cả E1 và E1-Meta. Lite dùng lại cơ chế nén theo K, thay 7 lượt Transformer bằng attention pooling
chung theo câu hỏi và MLP vô hướng. Điều kiện này chỉ đọc validation, không dùng internal test.
"""

RESULTS = """## 4 · So sánh trên internal test

Bảng đầu báo kết quả của từng seed, bảng tiếp theo tổng hợp trung bình và độ lệch chuẩn.
Chênh lệch ghép theo cùng seed. Đọc ΔMSE, ΔMAE, Δdegradation và ΔCVaR95 theo hướng giảm, ΔR² theo hướng tăng.
R² toàn cục gộp 7 mức K. R² trung bình lấy trung bình các R² theo từng K. Allocation accuracy so K đã chọn
với oracle hiệu chỉnh riêng. Cùng thuật toán λ của E1 dùng prediction và chiều dài prompt để nhắm K trung bình.
Đặt trống các chênh lệch gắn với chính sách khi một trong hai model lệch mean K quá 1 token.

`router_ms` đo forward một QA trên GPU sau warm-up, tách khỏi đọc đĩa và chạy encoder. E1 nhận pooled cache,
các nhánh còn lại nhận đủ 1.536 token. Chi phí matmul tính cả phép nén và số lần fusion, dùng cùng quy ước
với E1. Các file `val_curves.json`, `test_curves.json` chứa 40 giá trị λ, oracle và fixed K.
Độ lệch chuẩn để trống khi chỉ có một seed.
"""

OFFICIAL_TEXT = """## 5 · Đánh giá official tùy chọn

Bật RUN_OFFICIAL trước khi chạy các cell dưới. Dùng prompt attention Layer 17 để xếp hạng token sau khi chọn K.
Phần này dùng official test và scorer DriveVQA giống E1. Mean K phải đạt sai số tối đa 1.
Chọn OFFICIAL_SEEDS theo các checkpoint đã train. Với nhiều model, có thể chia các phiên generation
bằng OFFICIAL_VARIANTS. Mỗi lượt chấm cần đủ 16.817 QA, ACC overall dùng 7.525 QA có nhãn ACC.
"""


def build():
    nb = json.loads((ROOT/'notebooks/kaggle_router_layer17_train_four.ipynb').read_text(encoding='utf8'))
    files = source_files()
    files['internvl_router_crb/__init__.py'] = (ROOT/'internvl_router_crb/__init__.py').read_text(encoding='utf8')
    del files['internvl_router_crb/parallel.py']
    for name in ('__init__.py','experiment.py','features.py','model.py'):
        key = 'internvl_router_spatial/' + name
        files[key] = (ROOT/key).read_text(encoding='utf8')
    for path in sorted((ROOT/'internvl_router_compression').glob('*.py')):
        if not path.name.startswith('test_'):
            files[path.relative_to(ROOT).as_posix()] = path.read_text(encoding='utf8')
    packages = ('internvl_router_crb', 'internvl_router_spatial', 'internvl_router_compression', 'drivevqa_eval')
    setup = setup_cell(nb, files, 'compression', packages)
    plan = PLAN.replace("Inputs(TEST, 'cuda:0')", "Inputs(TEST, visual_source(TEST, PROJECTED_CACHE_INPUT, False), 'cuda:0')")
    cells = [
        ('markdown', INTRO),
        ('code', setup),
        ('code', CONFIG),
        ('markdown', DETAILS),
        ('code', DATA),
        ('markdown', ARCHITECTURE),
        ('code', "from IPython.display import Code\ndisplay(Code(filename=str(SOURCE/'internvl_router_compression/model.py'), language='python'))"),
        ('code', CHECK),
        ('markdown', PROTOCOL),
        ('code', TRAINING),
        ('markdown', RESULTS),
        ('code', REPORT),
        ('markdown', OFFICIAL_TEXT),
        ('code', 'if RUN_OFFICIAL:\n' + '\n'.join('    '+line for line in PREFLIGHT.splitlines())),
        ('code', plan),
        ('code', GENERATE),
    ]
    nb['cells'] = []
    for index, (kind, source) in enumerate(cells):
        cell = dict(id=f'compression-{index}', cell_type=kind, metadata={},
                    source=(source.strip()+'\n').splitlines(keepends=True))
        if kind == 'code':
            compile(source, cell['id'], 'exec')
            cell.update(execution_count=None, outputs=[])
        nb['cells'].append(cell)
    OUTPUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1)+'\n', encoding='utf8')


if __name__ == '__main__':
    build()
