"""Build the train-only QCTS notebook using the existing generation/NLL workers."""
import json
from textwrap import dedent

from build_internvl_router_layer17_notebook import ROOT, make_notebook, replace
from build_router_reference_experiment_notebook import experiment_overlay


INTRO = """
# DriveLM · Generation NLL train với QCTS

Kaggle **Internet + 2 × T4**. Gắn [projected cache all-splits](https://www.kaggle.com/datasets/huynguyn12123/internvl-cache-connector)
đã giải nén. Có thể gắn thêm `router_train_qcts_teacher.zip` hoặc hai file `p_star.npy`, `l_star.npy` bên trong.
Nếu thiếu teacher, notebook lấy `train_mean_attn.npy` và `l_star.npy` từ
[Attention_map_train](https://drive.google.com/drive/folders/1vu4P1sIvfJChOrbenE9BZfWzCmeEBVxt).
Nếu Drive giới hạn lượt tải, gắn hai file NPY này dưới dạng Kaggle Dataset rồi chạy lại.

Chỉ chạy train α = 0,7. QCTS dùng **What is shown in this image?** theo run.json.
Drive đã lưu layer có JS lớn nhất cho mỗi QA trong `l_star.npy` (chỉ số 0–23).
Notebook lấy `train_mean_attn[i, l_star[i], :]`, chuẩn hóa L1 trên 1.536 token và kiểm tra SHA-256 của teacher.
Mô hình sinh một lần với 1.536 visual token. Tám phép đo cùng chấm chuỗi token sinh này.
Kết quả nằm ở `/kaggle/working/router_train_qcts/generation_targets/nll/`.
Để tiếp tục ở phiên khác, gắn output phiên cũ và đặt `RESUME_INPUT` tới thư mục
`router_train_qcts` đó. Giữ nguyên cấu hình, đường dẫn input và số GPU.
"""

CONFIG = """
PROJECTED_CACHE_INPUT = ''  # thư mục chứa projected.npy, index.json và manifest.json
BASE_INPUT = ''
ATTENTION_INPUT = ''  # thư mục NPY đã giải nén, để trống để tự tìm trong /kaggle/input
RESUME_INPUT = ''  # /kaggle/input/.../router_train_qcts
GPU_COUNT = 'auto'
GENERATION_BATCH = 4
CHUNK_ROWS = 128
BATCH_SIZES = dict(nll_ref=4, nll_8=16, nll_16=16, nll_32=16, nll_64=12,
                   nll_128=8, nll_256=8, nll_512=6)
import shutil
if RESUME_INPUT and not OUTPUT_ROOT.exists():
    previous = Path(RESUME_INPUT)
    if previous.name != OUTPUT_ROOT.name or not (previous / 'qcts_teacher/manifest.json').exists():
        raise ValueError('Select the router_train_qcts output from this notebook')
    shutil.copytree(previous, OUTPUT_ROOT)
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
if not os.environ.get('HF_TOKEN'):
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret('HF_TOKEN')
        if token:
            os.environ['HF_TOKEN'] = token
    except Exception:
        pass
"""

DATA = """
import numpy as np
import router_kaggle as rk
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from router_reference_experiment import run_generation, generation_nll

# Only QA and camera metadata are needed from the original pinned table.
rows, frames, subset_id, source = rk.read_subset(SOURCE / 'router/router_nll.json', 'main', include_source=True)
if subset_id != '5f9338ca498a5fc5a2a1991182d169d2855f619b714256b7899082f6a8f7c8d6':
    raise ValueError('Different train QA, frame mapping or order')
source = [({k: v for k, v in qa.items() if not k.startswith('nll_')}, paths) for qa, paths in source]
assert len(frames) == 3673 and len(rows) == 34138
print(len(rows), 'QA /', len(frames), 'frames')
"""

TEACHER = r"""
import subprocess
import zipfile
from pathlib import Path
import numpy as np

REFERENCE = 'What is shown in this image?'
FILES = {
    'train_mean_attn.npy': ('18Dh9VNbL-SLclFzK2EKH-QbgBJvB3Til', '4a4b3de69b51d92ca1163bf457291e6473d7a7ea9c9d4f4b0791d46c7101d79d'),
    'l_star.npy': ('1mtYMa6InNM4V-EXGwZ8LY-CuD-Stf2fe', '529f28408489680284ca2e52f3ec9386ff60a0ad4da4e3f94b359291b1a43315'),
    'p_star.npy': (None, '429be01a2345bb6a5735623452434b704900fc06f546c6e46adfd9d6674ccbae'),
}

bundle = next(Path('/kaggle/input').rglob('router_train_qcts_teacher.zip'), None)

def attention_file(name):
    file_id, checksum = FILES[name]
    paths = [Path(ATTENTION_INPUT) / name] if ATTENTION_INPUT else Path('/kaggle/input').rglob(name)
    for path in paths:
        if path.is_file() and digest(path) == checksum:
            return path
    if bundle and not ATTENTION_INPUT:
        with zipfile.ZipFile(bundle) as archive:
            if name in archive.namelist():
                local = Path('/kaggle/tmp/qcts_bundle') / name
                local.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as src, local.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
                if digest(local) != checksum:
                    raise ValueError(f'Wrong teacher checksum for {name}')
                return local
    if file_id is None:
        return None
    folder = Path('/kaggle/tmp/qcts_train')
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if not path.exists() or digest(path) != checksum:
        pending = path.with_suffix('.part')
        url = f'https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t'
        subprocess.run(['curl', '-fLsS', '--retry', '3', '-o', str(pending), url], check=True)
        if digest(pending) != checksum:
            raise ValueError(f'Attach the original {name} as a Kaggle input. Drive checksum differs.')
        pending.replace(path)
    return path

def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    mass = values.sum(axis=-1, keepdims=True)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Invalid attention')
    return np.divide(values, mass, out=np.full_like(values, 1 / 1536), where=mass > 1e-12)

def build_teacher(train, layers, destination):
    if train.shape != (34138, 24, 1536):
        raise ValueError('Expected 34,138 QA × 24 layers × 1,536 visual tokens')
    result = np.lib.format.open_memmap(destination, mode='w+', dtype=np.float32, shape=(len(train), 1536))
    for start in range(0, len(train), 512):
        idx = np.arange(start, min(start + 512, len(train)))
        result[idx] = distribution(train[idx, layers[idx], :])
    result.flush()

target_dir = OUTPUT_ROOT / 'qcts_teacher'
target_dir.mkdir(exist_ok=True)
target_path = target_dir / 'targets.npy'
layers = np.load(attention_file('l_star.npy'), allow_pickle=False)
if layers.shape != (len(rows),) or layers.dtype.kind not in 'iu' or layers.min() < 0 or layers.max() >= 24:
    raise ValueError('Expected one zero-based layer index per QA')
if not target_path.exists() or digest(target_path) != FILES['p_star.npy'][1]:
    pending = target_dir / 'pending.npy'
    ready = attention_file('p_star.npy')
    if ready:
        shutil.copyfile(ready, pending)
    else:
        train = np.load(attention_file('train_mean_attn.npy'), mmap_mode='r')
        build_teacher(train, layers, pending)
        del train
    if digest(pending) != FILES['p_star.npy'][1]:
        raise ValueError('Teacher differs from the verified 34,138-row QCTS output')
    pending.replace(target_path)
np.save(target_dir / 'l_star.npy', layers)
print('Verified teacher, QA per layer:', np.bincount(layers, minlength=24))
"""

PREPARE = """
devices = rk.gpu_devices(GPU_COUNT)
base, base_id = rk.get_base(BASE_INPUT)
receipt = rk.find_cache(PROJECTED_CACHE_INPUT, frames, base_id,
                        required_id='cef218ab9d8759ff1a3abf76631eed9b263c53fe702712f7f6d87c6fe0b640c8')
if receipt is None:
    raise FileNotFoundError('Attach the original all-splits projected cache of the router train run')
merged, model_id = rk.prepare_llm(base, Path('/kaggle/tmp/router-reference-model'))
if identity(model_id) != 'ae8db6370f2f7f7933afedd0b2549dc1a3879f6bf87ebbe47ec753ee4e787de7':
    raise ValueError('Checkpoint differs from the attention run')
base_policy = dict(subset_id=subset_id, cache_id=rk.cache_id(receipt), model=model_id,
                   dependency_revision=SOURCE_REVISION, reference_question=REFERENCE,
                   attention_sha256={name: sha for name, (_, sha) in FILES.items()})
atomic_jsonl(target_dir / 'samples.jsonl', rk.mapping_for(rows))
atomic_json(target_dir / 'manifest.json', dict(policy=rk.target_spec(len(rows), base_policy),
            targets_sha256=digest(target_path), samples_sha256=digest(target_dir / 'samples.jsonl')))
targets = rk.open_target(target_dir, rows, base_policy)
np.testing.assert_allclose(targets.sum(axis=1, dtype=np.float64), 1., atol=1e-6)
del targets
nll_policy = dict(base_policy, targets_sha256=digest(target_path), target_schema=rk.TARGET_POLICY['schema'],
                  teacher=rk.TARGET_POLICY)
"""

VERIFY = """
table = read_json(generation_path)
assert len(table) == 34138 and digest(generation_path) == read_json(generation_path.with_name('export.json'))['sha256']
spec = rk.nll_spec(dict(nll_policy, references_sha256=digest(references), reference_source='full_generation'),
                   CHUNK_ROWS, BATCH_SIZES)
records = rk.read_nll(generation_path.parent, rows, spec)
for i, ((qa, cameras), (original, paths), record) in enumerate(zip(table, source, records, strict=True)):
    expected = {k: v for k, v in original.items() if k != 'id'}
    expected.update({key: record[key] for key in rk.COLUMNS})
    if qa != expected or cameras != paths:
        raise ValueError(f'Export mismatch at row {i}')
print('Verified', len(table), 'train QA in', generation_path)
for key in rk.COLUMNS:
    print(key, np.mean([record[key] for record in records]))
"""


def build():
    patches = experiment_overlay()
    router = patches['router_kaggle.py']
    start = router.index('TARGET_POLICY =')
    end = router.index('def read_subset', start)
    patches['router_kaggle.py'] = router[:start] + dedent('''\
        TARGET_POLICY = dict(schema="internvl-router-qcts-train-v1", query="question-tokens",
                             layers=list(range(24)), reduction="mean-heads-then-question-l1",
                             selection="argmax-js-per-qa", teacher="original-question-at-selected-layer")


        ''') + router[end:]
    nb = make_notebook(patches)
    setup = ''.join(nb['cells'][1]['source'])
    setup = replace(setup, "OUTPUT_ROOT = Path('/kaggle/working/internvl_router_layer17')",
                    "OUTPUT_ROOT = Path('/kaggle/working/router_train_qcts')")
    setup = setup.replace('router-layer17-', 'router-qcts-').replace('layer17_overlay=', 'qcts_overlay=')
    setup = setup.replace("'internvl_online_pruning', 'internvl_router')",
                          "'internvl_online_pruning', 'internvl_router', 'internvl_router_reg')")
    setup = replace(setup, "SOURCE/'internvl_router/requirements.txt'", "SOURCE/'internvl_router_reg/requirements.txt'")
    nb['cells'] = []
    for i, text in enumerate([INTRO, setup, CONFIG, DATA, TEACHER, PREPARE, MEASURE, VERIFY]):
        value = dedent(text).strip() + '\n'
        cell = dict(cell_type='markdown', id=f'qcts-train-{i}', metadata={}, source=value.splitlines(True))
        if i:
            compile(value, f'cell {i}', 'exec')
            cell.update(cell_type='code', outputs=[], execution_count=None)
        nb['cells'].append(cell)
    return nb


MEASURE = """
references = run_generation(OUTPUT_ROOT / 'full_answers', rows, receipt, base, merged,
                            target_dir, devices, batch_size=GENERATION_BATCH)
generation_path = generation_nll(OUTPUT_ROOT / 'generation_targets', rows, source, receipt,
                                 base, merged, target_dir, devices, references=references, policy=nll_policy,
                                 options=dict(chunk_rows=CHUNK_ROWS, batch_sizes=BATCH_SIZES))
"""


if __name__ == '__main__':
    path = ROOT / 'notebooks/kaggle_router_train_qcts_generation_nll.ipynb'
    path.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
