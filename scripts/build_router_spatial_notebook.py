"""Package the spatial ablations with the existing pinned Layer-17 setup and scorer."""
import base64
import hashlib
import json
from pathlib import Path
import zlib

from build_router_e1_153 import ROOT, PREFLIGHT, source_files

OUTPUT = ROOT/'notebooks/kaggle_router_layer17_spatial.ipynb'
INTRO = """# DriveLM · Spatial coverage E3 và semantic loss E5a/b/c

Bật **Internet + GPU** (ưu tiên T4 ×2). Gắn dữ liệu đã giải nén.

* Generation NLL train từ `docs/router-result/data-router-generation/router-generation-34000` gồm
  `router_nll.json`, `manifest.json`, `export.json`. Dùng đúng split E1 theo frame 27.313 / 3.412 / 3.413 QA.
* [Projected cache all-splits](https://www.kaggle.com/datasets/huynguyn12123/internvl-cache-connector).
* [Cache α=0.7 Layer 17](https://www.kaggle.com/datasets/cunmincut/alpha07-router-cache-layer17)
  gồm `targets.npy`, `samples.jsonl` và `manifest.json` trong `target_last_layer17/`.
  Để trống `TARGET_INPUT` và `TRAIN_ATTENTION` để tự tìm. Nếu có nhiều bản, đặt `TARGET_INPUT` tới thư mục
  chứa `targets.npy`. Notebook ưu tiên cache này và kiểm tra thứ tự QA, layer, model và projected cache.
  Mỗi QA dùng trực tiếp 1.536 điểm attention tại token cuối prompt, trung bình qua các head của Layer 17.
  Top-K dùng chung cả sáu camera. Nhãn degradation vẫn lấy từ Generation NLL.
  `audit.json` ghi nguồn điểm và kết quả đối chiếu SHA-256 với lần đo nhãn.
  Khi thiếu cache, có thể gắn bản xuất train `attention.npy` hoặc tính lại attention với mô hình đóng băng.
* Khi bật official cần [official prompt attention](https://www.kaggle.com/datasets/huynguyn12123/attention-internvl)
  đủ 24 layer. Có thể dùng Kaggle Secret HF_TOKEN để lấy checkpoint.

**Chạy theo phiên**. Mặc định train sáu model × ba seed, rồi đánh giá internal test.
Có thể giảm VARIANTS hoặc SEEDS và gắn lại output đã giải nén qua RESUME_ROOT.
Checkpoint latest lưu mỗi epoch. Dùng cùng phiên bản thư viện, kiến trúc, seed và budget khi resume.
SAVE_FEATURES lưu cache offline vào `/kaggle/working/spatial_features` để gắn lại qua FEATURE_INPUT.
Khi dùng cache này, có thể bỏ qua bước tạo đặc trưng và các đầu vào train gốc.
Phần official vẫn cần projected cache và model. Chỉ khôi phục checkpoint tự tạo.

E3 ở đây là coverage MLP. E0 dùng cùng MLP với 96 kênh coverage bằng 0. E1 dùng CurveRouter MP4 gốc với
toàn bộ câu hỏi. E3 và E5 lấy embedding cố định 2048 chiều của token câu hỏi cuối trước padding, chiếu xuống
256 trong router. E5 dùng 96 vector pooled và một text token mang budget. E5a tắt cả ba kênh,
E5b bật coverage, E5c bật thêm cosine distance và empty flag. Bảy sequence dùng chung trọng số.
E1 và E5a còn khác cách đọc text và pooling đầu ra. Dùng cặp E5a/b và E5b/c để đo riêng từng loại đặc trưng.
"""

CONFIG = """if 'BUILD_ID' not in globals():
    raise RuntimeError('Run the first setup code cell before configuring the routers.')
import gc, os, shutil
import numpy as np
import pandas as pd
import torch
from IPython.display import display, FileLink
from internvl_benchmark.store import atomic_json, digest, read_json
from internvl_router_reg.state import execution_identity
from internvl_router_spatial import VARIANTS as ALL
from internvl_router_spatial.prepare import training_inputs, official_inputs, restore_features
from internvl_router_spatial.features import Inputs
from internvl_router_spatial.experiment import fit, route
from internvl_router_crb.runner import waves, bundle

GENERATION_NLL = ''          # file router_nll.json
PROJECTED_CACHE_INPUT = ''   # projected.npy + index.json + manifest.json
TARGET_INPUT = ''            # auto-find alpha07-router-cache-layer17 / target_last_layer17
TRAIN_ATTENTION = ''         # alternative attention.npy export only
FEATURE_INPUT = ''           # verified spatial_features from this notebook
SAVE_FEATURES = True         # persist pooled frames and per-QA features for later sessions
BASE_INPUT = ''
RESUME_ROOT = ''             # unpacked spatial_layer17 output
VARIANTS = ALL               # e.g. ('E3', 'E5a', 'E5b', 'E5c')
SEEDS = (42, 43, 44)
BUDGET = 64                  # CRB default, one of K_VALUES
RUN_OFFICIAL = False         # enable generation after training
OFFICIAL_VARIANTS = VARIANTS
OFFICIAL_SEEDS = (42,)
PROMPT_ATTENTION_INPUT = ''
PREPARED_INPUT = ''
BENCH_BATCH = 8

if not torch.cuda.is_available():
    raise RuntimeError('Enable GPU in Kaggle')
if not VARIANTS or not set(VARIANTS) <= set(ALL) or not SEEDS or BUDGET not in (8,16,32,64,128,256,512):
    raise ValueError('Check VARIANTS, SEEDS and BUDGET')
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
    if not (previous/'version.json').exists():
        raise ValueError('Select the unpacked spatial_layer17 output root')
    if previous.resolve() != OUTPUT_ROOT.resolve():
        if any(OUTPUT_ROOT.glob('*/checkpoints')):
            raise ValueError('Resume into a fresh Kaggle session')
        shutil.copytree(previous, OUTPUT_ROOT, dirs_exist_ok=True)
version = dict(build=BUILD_ID, runtime=execution_identity('benchmark'), budget=BUDGET)
if (OUTPUT_ROOT/'version.json').exists() and read_json(OUTPUT_ROOT/'version.json') != version:
    raise ValueError('Code, budget or dependencies changed. Choose a fresh output directory.')
for directory in (TRAIN, TEST, OUTPUT_ROOT):
    atomic_json(directory/'version.json', version)
print(OUTPUT_ROOT, VARIANTS, SEEDS, torch.cuda.get_device_name())
"""

PREP = """if FEATURE_INPUT:
    TRAIN = restore_features(FEATURE_INPUT, OUTPUT_ROOT)
else:
    training_inputs(TRAIN, OUTPUT_ROOT, GENERATION_NLL, PROJECTED_CACHE_INPUT,
                    BASE_INPUT, TRAIN_ATTENTION, TARGET_INPUT)
    if SAVE_FEATURES:
        saved = OUTPUT_ROOT.parent/'spatial_features'
        saved.mkdir(exist_ok=True)
        for name in ('manifest.json','dataset.npz','vocab.npy','embedding.npy','pooled.npy',
                     'pooled.json','spatial.npy','spatial.json','version.json'):
            shutil.copyfile(TRAIN/name, saved/name)
        for name in ('inputs_meta.json','audit.json','split.npy'):
            shutil.copyfile(OUTPUT_ROOT/name, saved/name)
        print('Reusable cache', saved)
print(read_json(OUTPUT_ROOT/'audit.json'))
"""

FIT = """train_data = Inputs(TRAIN, 'cuda:0')
results = []
for seed in SEEDS:
    for name in VARIANTS:
        results.extend(fit(train_data, OUTPUT_ROOT, name, seed, BUDGET, 'cuda:0'))
        pd.DataFrame(results).to_csv(OUTPUT_ROOT/'metrics.csv', index=False)
        torch.cuda.empty_cache()
del train_data
gc.collect()
torch.cuda.empty_cache()
"""

REPORT = """table = pd.read_csv(OUTPUT_ROOT/'metrics.csv')
internal = table.query("split == 'test' and intervention == 'original'")
columns = ['global_r2', 'mae', 'allocation_accuracy', 'mean_k', 'deg_pct', 'cvar95_pct',
           'parameters', 'router_ms', 'forward_extra_mib', 'train_peak_mib']
display(internal[['variant','seed','reached'] + columns])
summary = internal.groupby('variant')[columns].agg(['mean','std'])
summary.to_csv(OUTPUT_ROOT/'summary.csv')
display(summary)
paired = []
scores = internal[internal.reached].set_index(['variant','seed'])[columns[:6]]
for before, after in [('E0','E3'), ('E1','E5a'), ('E5a','E5b'), ('E5b','E5c')]:
    if {before,after} <= set(scores.index.get_level_values(0)):
        difference = (scores.loc[after] - scores.loc[before]).dropna()
        difference.insert(0, 'comparison', f'{after} minus {before}')
        paired.append(difference.reset_index())
if paired:
    contrasts = pd.concat(paired, ignore_index=True)
    contrasts.to_csv(OUTPUT_ROOT/'paired.csv', index=False)
    display(contrasts)
display(internal[['variant', 'seed'] + [c for c in table if c.startswith('r2_')]])
display(table.query("split == 'test'").groupby(['variant','intervention'])[columns[:6]].mean())
display(FileLink(str(bundle(OUTPUT_ROOT, 'train'))))
"""

PLAN = """if RUN_OFFICIAL:
    from internvl_router_crb.benchmark import plan
    reader = official_inputs(TEST, OUTPUT_ROOT, PROJECTED_CACHE_INPUT, PROMPT_ATTENTION_INPUT,
                             BASE_INPUT, PREPARED_INPUT, str(TRAIN/'merged') if (TRAIN/'merged').exists() else '')
    official_data = Inputs(TEST, 'cuda:0')
    jobs = []
    for seed in OFFICIAL_SEEDS:
        for name in OFFICIAL_VARIANTS:
            classes, checkpoint = route(official_data, OUTPUT_ROOT, name, seed, BUDGET, 'cuda:0')
            job = f'{name}_{seed}'
            plan(TEST, OFFICIAL, reader, job, classes, BENCH_BATCH, checkpoint)
            jobs.append(job)
    del official_data
    gc.collect()
    torch.cuda.empty_cache()
"""

GENERATE = """if RUN_OFFICIAL:
    from drivevqa_eval.score import score_rows
    from internvl_router.bench_worker import configuration_plan
    from internvl_router.state import BenchmarkStore
    summaries = []
    for wave in waves('test', jobs, TEST, OFFICIAL, SOURCE):
        for job in wave:
            root = OFFICIAL/job
            run = read_json(root/'config.json')
            _, _, ks, batches = configuration_plan(root, run, job)
            records = BenchmarkStore(root, run, job, batches).finalized_rows()
            if len(records) != 16817 or not np.array_equal([r['k'] for r in records], ks):
                raise ValueError('Official QA order or allocation mismatch')
            scores = score_rows(records)
            overall = scores['acc']['overall']
            assert overall['count'] == 7525
            atomic_json(root/'scores.json', scores)
            summaries.append(dict(job=job, mean_k=ks.mean(), **scores['metrics_display'],
                                  ACC_Overall=overall['acc']))
        pd.DataFrame(summaries).to_csv(OUTPUT_ROOT/'official.csv', index=False)
        display(pd.DataFrame(summaries))
    display(FileLink(str(bundle(OUTPUT_ROOT, 'test'))))
"""


def setup_cell(base, files, run, packages):
    for name, content in files.items():
        if name.endswith('.py'):
            compile(content, name, 'exec')
    setup = ''.join(base['cells'][1]['source'])
    payload = json.dumps(files, ensure_ascii=False).encode()
    version = hashlib.sha256(payload + setup.encode()).hexdigest()
    encoded = base64.b64encode(zlib.compress(payload, 9)).decode()
    setup = setup.replace('/kaggle/working/routers_layer17', f'/kaggle/working/{run}_layer17')
    setup = setup.replace('/kaggle/tmp/router-layer17-', f'/kaggle/tmp/{run}-{version[:10]}-')
    setup += f"""
import base64, zlib
BUILD_ID = '{version}'
WORK = Path('/kaggle/tmp/{run}_data_{version[:12]}')
payload = zlib.decompress(base64.b64decode({encoded!r}))
assert hashlib.sha256(payload).hexdigest() == '{hashlib.sha256(payload).hexdigest()}'
for name, content in json.loads(payload).items():
    path = SOURCE/name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode('utf8'))
del payload, content
activate_source(SOURCE, packages=({','.join(map(repr, packages))}))
from internvl_benchmark import store
if Path(store.__file__).resolve() != (SOURCE/'internvl_benchmark/store.py').resolve():
    raise RuntimeError('Restart kernel and run setup to activate the pinned benchmark.')
print('Setup complete:', store.__file__)
"""
    return setup


def build():
    base = json.loads((ROOT/'notebooks/kaggle_router_layer17_train_four.ipynb').read_text(encoding='utf8'))
    files = source_files()
    files['internvl_router_crb/__init__.py'] = (ROOT/'internvl_router_crb/__init__.py').read_text(encoding='utf8')
    del files['internvl_router_crb/parallel.py']
    for path in sorted((ROOT/'internvl_router_spatial').glob('*.py')):
        if not path.name.startswith('test_'):
            files['internvl_router_spatial/'+path.name] = path.read_text(encoding='utf8')
    for name in ('__init__.py', 'features.py', 'data.py'):
        key = 'internvl_router_attention_ablation/' + name
        files[key] = (ROOT/key).read_text(encoding='utf8')
    files['router_kaggle.py'] = (ROOT/'drivelm_analysis/router_kaggle.py').read_text(encoding='utf8')
    packages = ('internvl_router_crb','internvl_router_spatial','internvl_router_attention_ablation','router_kaggle','drivevqa_eval')
    setup = setup_cell(base, files, 'spatial', packages)
    cells = [INTRO, setup, CONFIG,
             '## 1 · Kiểm tra nhãn và tạo cache\n\nTop-K stable toàn cục, ưu tiên vị trí gốc khi bằng điểm. '
             'Mỗi camera có 16 khối 4×4. Pooled FP16 theo frame, coverage, distance và empty theo QA × K. '
             'Vùng rỗng có distance = 0 và empty = 1. Chỉ giá trị distance dùng kept mean. '
             'audit.json ghi SHA-256 của targets, split và thời gian tạo spatial cache gồm đọc frame, '
             'xếp hạng, tính đặc trưng và ghi cache. Thời gian này loại trừ bước tạo projected cache và attention.',
             PREP,
             '## 2 · Train và đánh giá\n\nAdamW, Soft BCE, 10 epoch, batch 64, lr 1e−4 theo E1. '
             'Chọn best theo validation MSE. Lưu checkpoint mỗi epoch. Train lần lượt trên GPU 0. '
             'Mỗi lần can thiệp test hiệu chỉnh lại λ từ prediction để giữ cùng mean K.',
             FIT,
             '## 3 · Internal test\n\nAllocation accuracy là tỷ lệ chọn đúng K của oracle được hiệu chỉnh riêng. '
             'CVaR95 lấy trung bình 5% degradation cao nhất. Kiểm tra reached và mean_k khi so sánh. '
             'Latency đo forward batch 1 trên cache sau warm-up. Peak VRAM tính theo bộ nhớ PyTorch cấp phát. '
             'shuffle_branch chuyển cả pooled, coverage, distance và empty sang frame khác. '
             'Các phép shuffle đơn chỉ đổi kênh được nêu. Zero visual đặt pooled về 0.',
             REPORT,
             '## 4 · Official test tùy chọn\n\nBật RUN_OFFICIAL để chuẩn bị 16.817 QA và chạy generation theo K. '
             'Chọn OFFICIAL_SEEDS và OFFICIAL_VARIANTS theo từng phiên. Mean K phải nằm trong ±1. '
             'Overall là ACC overall trên các QA có nhãn ACC của DriveVQA. Các chỉ số ngôn ngữ dùng toàn bộ QA.',
             'if RUN_OFFICIAL:\n' + '\n'.join('    '+line for line in PREFLIGHT.splitlines()),
             PLAN, GENERATE]
    base['cells'] = []
    for index, source in enumerate(cells):
        # The setup inherited from train_four starts with a Python "# 1." comment.
        markdown = index == 0 or source.startswith('## ')
        cell = dict(id=f'spatial-{index}', cell_type='markdown' if markdown else 'code',
                    metadata={}, source=(source.strip()+'\n').splitlines(keepends=True))
        if cell['cell_type'] == 'code':
            compile(source, cell['id'], 'exec')
            cell.update(execution_count=None, outputs=[])
        base['cells'].append(cell)
    OUTPUT.write_text(json.dumps(base, ensure_ascii=False, indent=1)+'\n', encoding='utf8')


if __name__ == '__main__':
    build()
