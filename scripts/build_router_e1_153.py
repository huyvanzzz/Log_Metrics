"""Build one Kaggle E1 notebook with the frozen official DriveVQA scorer."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from internvl_router_crb import build as crb

SCORER = '20a56a17a0c720d1680554a3b9a42da59e7962a9'
OUTPUT = ROOT/'notebooks/kaggle_router_e1_generation_k153.ipynb'

INTRO = """# DriveLM · E1 self-attention router · Generation NLL · mean K 153

Kaggle **Internet + T4 ×2**. Train E1 trên một GPU, generate song song trên hai GPU.
Tự chạy một GPU nếu chỉ có một thiết bị. Gắn ba thư mục đã giải nén rồi chọn Run All.

1. `router-generation-34000` chứa `router_nll.json`, `manifest.json`, `export.json` của Layer 17.
2. [Projected cache cho mọi split](https://www.kaggle.com/datasets/huynguyn12123/internvl-cache-connector).
3. [Official prompt attention](https://www.kaggle.com/datasets/huynguyn12123/attention-internvl) cho 16.817 QA.

Có thể đặt đường dẫn ở ô cấu hình. Dùng Kaggle secret `HF_TOKEN` nếu cần.
Checkpoint tốt nhất theo validation MSE. Split theo frame của 34.138 QA gồm
27.313 train, 3.412 validation và 3.413 internal test. Chỉ train E1 với Soft BCE, 10 epoch, batch 64, seed 42.

Mỗi camera có lưới 16×16. Mean pool từng khối 4×4 không chồng lấn thành 16 token/camera.
Router chiếu riêng visual và text từ 2048 xuống 256 chiều, thêm embedding camera, ô, vị trí và loại token.
Ghép **[CLS] + 96 visual + L question** theo chiều chuỗi. Hai block self-attention pre-LN,
4 head, FFN 512. CLS → MLP 256 → 64 → 7 logits. Sigmoid dự đoán mức suy giảm tại
K ∈ {8, 16, 32, 64, 128, 256, 512}.

Trên official test, hiệu chỉnh λ bằng dự đoán router và chi phí prefill. Không cần NLL test.
Layer 17 xếp hạng 1.536 token gốc, lấy K cao nhất rồi khôi phục thứ tự nguồn trước khi generate.
Chấm một lần trên toàn bộ tập bằng drivevqa_eval theo docs/scoring.md.

Để tiếp tục sau gián đoạn, gắn nguyên thư mục output cũ (kể cả batches), đặt RESUME_ROOT và giữ nguyên
phần mềm, tham số và batch size. File ZIP cuối dùng cho phân tích, không chứa journal từng batch.
"""

CONFIG = """TARGET_MEAN_K = 153
GENERATION_GPUS = 2
if not 8 <= TARGET_MEAN_K <= 512:
    raise ValueError('Target outside K range')
os.environ['E1_TARGET_MEAN_K'] = str(TARGET_MEAN_K)
""" + crb.CONFIG.replace("from internvl_router_crb import VARIANTS, RESIDUAL",
                         "from internvl_router_crb import BUDGET\nVARIANTS = ('E1',)\nassert BUDGET == TARGET_MEAN_K").replace(
    "from internvl_router_crb.report import plot, table", "").replace("crb_layer17", "e1_generation_k153").replace(
    "RESUME_ROOT, 'crb'", "RESUME_ROOT, f'e1-k{TARGET_MEAN_K}'")

PREFLIGHT = """from drivevqa_eval.score import load_key, scoring_identity
from internvl_topk_benchmark.config import GENERATION
from internvl_router.config import ARCH, K_VALUES
if shutil.which('java') is None:
    subprocess.run(['apt-get', 'update', '-qq'], check=True)
    subprocess.run(['apt-get', 'install', '-y', '-qq', 'openjdk-17-jre-headless'], check=True)
key = load_key()
assert len(key) == 16817 and sum(bool(r['acc_type']) for r in key) == 7525
del key
assert tuple(K_VALUES) == (8,16,32,64,128,256,512)
assert (ARCH['layers'], ARCH['heads'], ARCH['d_model']) == (2,4,256)
assert all(GENERATION[k] == v for k,v in dict(do_sample=False, num_beams=1,
           max_new_tokens=512, eos_token_id=92542).items())
print('Scorer', scoring_identity()['pycocoevalcap_version'], 'Architecture', ARCH)
"""

FIT = """for completed in waves('train', VARIANTS, TRAIN, OUTPUT_ROOT, SOURCE):
    print('Trained', completed)
best = OUTPUT_ROOT/'E1/checkpoints/best.pt'
meta = read_json(OUTPUT_ROOT/'E1/model.json')
assert digest(best) == meta['best_sha']
print('Best checkpoint', meta['best'])
print('Parameters', meta['parameters'])
display(pd.DataFrame(read_json(OUTPUT_ROOT/'E1/offline.json')['history']))
display(FileLink(str(best)))
"""

ROUTE = """from internvl_router_crb.training import route
from internvl_router_crb.benchmark import plan
from internvl_router.selection import load_selection
from internvl_benchmark.store import atomic_jsonl, read_jsonl
classes = route(TEST, OUTPUT_ROOT, OFFICIAL, 'E1')
plan(TEST, OFFICIAL, reader, 'E1', classes, BENCH_BATCH, digest(best))
root = OFFICIAL/'E1'
order, ks = load_selection(root, 'E1')
fit = read_json(root/'lambda.json')
assert order.shape == (16817, 1536) and np.array_equal(ks, np.asarray(K_VALUES)[classes])
assert fit['target'] == TARGET_MEAN_K and fit['reached'] and abs(ks.mean()-TARGET_MEAN_K) <= 1
print('Target', TARGET_MEAN_K, 'Actual', ks.mean(), 'Lambda', fit['lam'])
display(pd.Series(ks).value_counts().reindex(K_VALUES, fill_value=0).rename('QA').to_frame())
atomic_jsonl(root/'allocation.jsonl', [dict(sample_id=r['sample_id'], eval_id=r['eval_id'], k=int(k))
             for r,k in zip(read_jsonl(root/'inputs.jsonl'), ks, strict=True)])
gc.collect()
torch.cuda.empty_cache()
"""

GENERATE = """from internvl_router_crb.parallel import parallel_generate
parallel_generate(TEST, OFFICIAL, SOURCE, max_gpus=GENERATION_GPUS)
"""

SCORE = """from drivevqa_eval.score import score_rows
from internvl_router.bench_worker import configuration_plan
from internvl_router.state import BenchmarkStore
from internvl_benchmark.store import atomic_json
run = read_json(root/'config.json')
_, _, planned_k, batches = configuration_plan(root, run, 'E1')
store = BenchmarkStore(root, run, 'E1', batches)
records = store.finalized_rows()
if len(records) != 16817 or not np.array_equal([r['k'] for r in records], planned_k):
    raise ValueError('Official coverage or allocation mismatch')
if any('quota' in r or r['stop_reason'] not in ('length','eos') or
       r['generated_length'] != len(r['generated_ids']) or r['generated_length'] > 512 for r in records):
    raise ValueError('Invalid natural generation')
scores = score_rows(records)
acc = scores['acc']['overall']
assert acc['count'] == 7525
scores['allocation'] = dict(fit, actual_mean_k=float(planned_k.mean()),
    histogram={str(k): int((planned_k == k).sum()) for k in K_VALUES})
scores['checkpoint_sha256'] = digest(best)
scores['predictions_sha256'] = digest(store.folder/'predictions.jsonl')
atomic_json(OUTPUT_ROOT/'metrics.json', scores)
summary = pd.DataFrame([dict(mean_k=planned_k.mean(), **scores['metrics_display'],
                             ACC=acc['acc'], majority_baseline=acc['majority_baseline'])])
summary.to_csv(OUTPUT_ROOT/'summary.csv', index=False)
display(summary)
for path in (store.folder/'predictions.jsonl', OUTPUT_ROOT/'metrics.json',
             OUTPUT_ROOT/'summary.csv', bundle(OUTPUT_ROOT, 'test')):
    display(FileLink(str(path)))
"""


def source_files():
    files = {'internvl_router_crb/parallel.py': (ROOT/'scripts/e1_parallel.py').read_text(encoding='utf8')}
    for name in ('__init__', 'model', 'metrics', 'reference', 'data', 'training', 'runner', 'benchmark'):
        code = (crb.HERE/f'{name}.py').read_text(encoding='utf8')
        if name == '__init__':
            code = code.replace('BUDGET = 64', "import os\nBUDGET = int(os.environ['E1_TARGET_MEAN_K'])")
        if name == 'benchmark':
            code = code.split('def score(')[0].replace('K buckets, scoring and', 'K buckets and')
        files[f'internvl_router_crb/{name}.py'] = code
    for name in ('__init__.py', 'build_key.py', 'score.py', 'data/manifest.json', 'data/test_key.jsonl'):
        path = 'drivevqa_eval/' + name
        files[path] = subprocess.check_output(
            ['git', '-c', f'safe.directory={ROOT.as_posix()}', 'show', f'{SCORER}:{path}'],
            cwd=ROOT).decode('utf8')
    for name, code in files.items():
        if name.endswith('.py'):
            compile(code, name, 'exec')
    manifest = json.loads(files['drivevqa_eval/data/manifest.json'])
    key = files['drivevqa_eval/data/test_key.jsonl'].encode()
    assert hashlib.sha256(key).hexdigest() == manifest['test_key_sha256']
    assert len(key.splitlines()) == 16817 and manifest['acc_count'] == 7525
    return files


def build():
    nb = json.loads((crb.NB/'kaggle_router_layer17_train_four.ipynb').read_text(encoding='utf8'))
    setup = ''.join(nb['cells'][1]['source'])
    payload = json.dumps(source_files(), ensure_ascii=False).encode()
    sha = hashlib.sha256(payload).hexdigest()
    encoded = base64.b64encode(zlib.compress(payload, 9)).decode()
    setup = setup.replace('/kaggle/working/routers_layer17', '/kaggle/working/e1_generation_k153')
    setup = setup.replace('/kaggle/tmp/router-layer17-', f'/kaggle/tmp/e1-{sha[:12]}-')
    setup += f"""
# Frozen E1 modules and drivevqa_eval @ {SCORER}
import base64, zlib
WORK = Path('/kaggle/tmp/e1_data_{sha[:12]}')
payload = zlib.decompress(base64.b64decode({encoded!r}))
assert hashlib.sha256(payload).hexdigest() == '{sha}'
for filename, content in json.loads(payload).items():
    path = SOURCE/filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode('utf8'))
del payload, content
activate_source(SOURCE, packages=('internvl_router_crb','drivevqa_eval'))
"""
    prep_test = 'from internvl_router_crb.data import prepare_test\nreader = ' + crb.PREP_TEST.split('reader = ')[1]
    cells = [INTRO, setup, CONFIG, PREFLIGHT, '## 1 · Kiểm tra NLL, split theo frame và mean pool 4×4',
             crb.PREP, '## 2 · Train E1 và chọn checkpoint theo validation MSE', FIT,
             '## 3 · Đối chiếu official test, cache và attention Layer 17', prep_test,
             '## 4 · Hiệu chỉnh λ để mean K gần 153 và chọn token\n\nK rời rạc. Dừng nếu sai lệch vượt 1 token.',
             ROUTE, '## 5 · Greedy generation trên hai GPU đến EOS hoặc 512 token\n\n'
             'Hai GPU nhận batch cùng K từ hàng đợi chung, ưu tiên batch có nhiều token đầu vào sau pruning. '
             'Mỗi batch lưu riêng để tiếp tục khi gián đoạn. Xem `official/E1_gpu0.log` và `official/E1_gpu1.log`. '
             'Chỉ ghép kết quả khi đủ 16.817 QA theo eval_id và đúng K đã chọn.',
             GENERATE, '## 6 · DriveVQA trên 16.817 QA\n\nPTB, BLEU-1..4, METEOR, ROUGE-L, CIDEr và ACC trên 7.525 câu. '
             'Bảng hiển thị CIDEr / 10, file metrics.json lưu cả điểm gốc và điểm hiển thị.', SCORE]
    nb['cells'] = []
    for i, source in enumerate(cells):
        md = i == 0 or source.startswith('## ')
        cell = dict(id=f'e1-{i}', cell_type='markdown' if md else 'code', metadata={},
                    source=(source.strip()+'\n').splitlines(keepends=True))
        if not md:
            compile(source, cell['id'], 'exec')
            cell.update(execution_count=None, outputs=[])
        nb['cells'].append(cell)
    OUTPUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1)+'\n', encoding='utf8')


if __name__ == '__main__':
    build()
