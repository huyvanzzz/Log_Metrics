"""Build the official test notebook using the exact generation workers from training."""
import json
from textwrap import dedent

from build_router_reference_experiment_notebook import ROOT, build as training_notebook

OUTPUT = ROOT / 'notebooks/kaggle_router_layer17_test_generation_nll.ipynb'

INTRO = """
# DriveLM official test · Generation NLL · Layer 17

Bật Internet và T4 ×2 trên Kaggle. Gắn hai thư mục đã giải nén rồi chọn Run All.

- [Projected cache](https://www.kaggle.com/datasets/huynguyn12123/internvl-cache-connector) chứa đủ 189 frame test.
- [Prompt attention](https://www.kaggle.com/datasets/huynguyn12123/attention-internvl) của 16.817 QA.
  Có thể dùng bản đầy đủ hoặc thư mục layer 17 đã tách bằng Layer17Reader, gồm
  attention.npy, samples.jsonl, metadata.json, manifest.json và README.md.

Notebook tải model và dữ liệu official theo phiên bản cố định. Không cần NLL train hay checkpoint router.
Full model sinh một lần cho mỗi QA. Tất cả K dùng chung token IDs đó, bỏ EOS cuối trừ trường hợp
sinh rỗng. Trường A vẫn giữ đáp án gốc như bảng train. Chạy lại với cùng cấu hình trong cùng
phiên để tiếp tục từ các batch đã lưu.

Kết quả nằm trong generation_targets/nll/ gồm router_nll.json, router_nll.jsonl, manifest.json
và export.json. File full_answers/predictions.jsonl lưu câu trả lời sinh và token IDs.
"""

CONFIG = """
PROJECTED_CACHE_INPUT = ''   # thư mục chứa projected.npy và manifest.json
PROMPT_ATTENTION_INPUT = ''  # thư mục chứa attention.npy và metadata.json
BASE_INPUT = ''
MERGED_MODEL_INPUT = ''
PREPARED_INPUT = ''          # test.jsonl
RAW_TEST_INPUT = ''          # multi_frame_test.json
WORK = Path('/kaggle/tmp/official_generation_nll')
WORK.mkdir(parents=True, exist_ok=True)
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
"""

PREPARE = """
import shutil
import numpy as np
from huggingface_hub import hf_hub_download
from internvl_analysis.cache import cache_identity, validate_analysis_cache
from internvl_analysis.inputs import prepare_test_inputs
from internvl_analysis.runtime import find_cache
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json
from internvl_router.config import TEST_COUNT
from internvl_router.layer17_prompt import Layer17Reader, PROMPT_SCHEMA, prepare_prompt
from internvl_router.prepare import align_export_rows
from internvl_topk_benchmark.data import find_export
from internvl_topk_benchmark.runtime import _model_for_export
from router_reference_experiment import generation_nll, run_generation
import router_kaggle as rk

devices = rk.gpu_devices(2)
folder = find_export(PROMPT_ATTENTION_INPUT)
if read_json(folder / 'metadata.json').get('schema') != PROMPT_SCHEMA:
    folder = prepare_prompt(str(folder), WORK / 'prompt')
reader = Layer17Reader(folder)
measurement = reader.metadata['measurement']
receipt = validate_analysis_cache(find_cache(PROJECTED_CACHE_INPUT),
                                  model_identity=measurement['model']['base'])
same_cache = cache_identity(receipt) == measurement['cache']
if not same_cache:
    # The official export was originally measured with a test-only projected cache.
    known_pair = ('03835122cd684d04315eda33ca0364c06dda12923851956799d20a733df96f93',
                  'f5ca5e96ffefb2f98b0fdf0c266337f1752acd363261010ad643f483d95cc69b')
    if (reader.manifest['fingerprint'], cache_identity(receipt)) != known_pair:
        raise ValueError('Use the projected cache from this attention export or the official all-splits pair')
    print('Using the official all-splits cache. Aligning by frame key instead of cache index.')

artifact, artifacts = _model_for_export(reader, WORK, MERGED_MODEL_INPUT, BASE_INPUT, PREPARED_INPUT)
base = artifacts['model_dir']  # merged artifact includes native tokenizer and conversation template
merged, model_id = artifact['path'], artifact['identity']
if (model_id['adapter']['repo'], model_id['adapter']['revision']) != (rk.ADAPTER, rk.ADAPTER_REVISION):
    raise ValueError('Attention checkpoint differs from the training LoRA')
official = prepare_test_inputs(artifacts, receipt)
align_export_rows(official, reader.samples, same_cache=same_cache)
raw = Path(RAW_TEST_INPUT or hf_hub_download(rk.IMAGE_ID, 'multi_frame/multi_frame_test.json',
                                             repo_type='dataset', revision=rk.IMAGE_REVISION))
if digest(raw) != '7ef5fbf8a390b4b4206cb62138358cd5179119f091fa9780d1fa513e886f546c':
    raise ValueError('Expected the original DriveLM multi_frame_test.json')
source = read_json(raw)
"""

MAPPING = """
def official_rows(official, source):
    if len(official) != TEST_COUNT or len(source) != TEST_COUNT:
        raise ValueError('Expected all 16,817 official QA')
    rows = []
    for i, (item, (qa, cameras)) in enumerate(zip(official, source, strict=True)):
        paths = {'CAM_' + name.upper().replace('-', '_'): item['camera_paths'][name]
                 for name in rk.CAMERAS}
        if (item['sample_id'] != f'test-{i}' or item['eval_id'] != i or item['split'] != 'test'
                or item['question'] != qa['Q'] or item['answer'] != qa['A'] or paths != cameras):
            raise ValueError(f'Official QA or camera mapping differs at row {i}')
        rows.append(dict(sample_id=item['sample_id'], frame_key=item['feature_key'],
                         question=qa['Q'], answer=qa['A'], task=qa['question_type']))
    return rows

rows = official_rows(official, source)
del official
# Preserve exact FP32 scores and original test order. Workers expect targets.npy.
target_dir = WORK / rk.TARGET_DIRECTORY
target_dir.mkdir(exist_ok=True)
shutil.copyfile(folder / 'attention.npy', target_dir / 'targets.npy')
target_sha = digest(target_dir / 'targets.npy')
if target_sha != reader.manifest['files']['attention.npy']:
    raise ValueError('Layer 17 copy differs from the validated attention')
base_policy = dict(subset_id=identity(rows), cache_id=rk.cache_id(receipt), model=model_id,
                   dependency_revision=SOURCE_REVISION)
atomic_jsonl(target_dir / 'samples.jsonl', rk.mapping_for(rows))
atomic_json(target_dir / 'manifest.json', dict(policy=rk.target_spec(len(rows), base_policy),
            targets_sha256=target_sha, samples_sha256=digest(target_dir / 'samples.jsonl')))
rk.open_target(target_dir, rows, base_policy)
nll_policy = dict(base_policy, targets_sha256=target_sha, target_schema=rk.TARGET_POLICY['schema'],
                  target_layers=[17])
print(len(rows), 'official QA, layer 17, K =', rk.LEVELS[1:])
"""

VERIFY = """
table = read_json(generation_path)
if len(table) != TEST_COUNT or digest(generation_path) != read_json(generation_path.with_name('export.json'))['sha256']:
    raise ValueError('Export count or checksum mismatch')
scores = rk.read_nll(generation_path.parent, rows, rk.nll_spec(
    dict(nll_policy, references_sha256=digest(references), reference_source='full_generation'),
    CHUNK_ROWS, BATCH_SIZES))
for i, ((qa, cameras), (original, paths), record) in enumerate(zip(table, source, scores, strict=True)):
    expected = {key: value for key, value in original.items() if key != 'id'}
    expected.update({key: record[key] for key in rk.COLUMNS})
    if qa != expected or cameras != paths:
        raise ValueError(f'Export mismatch at row {i}')
print('Verified', len(table), 'QA in', generation_path)
for key in rk.COLUMNS:
    print(key, np.mean([r[key] for r in scores]))
"""


def build():
    nb = training_notebook()
    _, setup, config, _, measure, *_ = [''.join(c['source']) for c in nb['cells']]
    setup = setup.split('\nimport shutil\nif shutil.which("java")')[0].replace(
        'router_layer17_reference_comparison', 'official_test_generation_nll')
    config = (CONFIG + config[config.index('GENERATION_BATCH'):config.index('ORACLE_BATCH')]
              + config[config.index('CHUNK_ROWS'):config.index('RUN_ORACLE')]
              + config[config.index('if not os.environ'):])
    measure = measure.split('generated_table =')[0]
    nb['cells'] = []
    for index, text in enumerate([INTRO, setup, config, PREPARE, MAPPING, measure, VERIFY]):
        text = dedent(text).strip() + '\n'
        cell = dict(cell_type='markdown', id=f'test-nll-{index}', metadata={}, source=text.splitlines(True))
        if index:
            compile(text, f'cell {index}', 'exec')
            cell.update(cell_type='code', execution_count=None, outputs=[])
        nb['cells'].append(cell)
    return nb


if __name__ == '__main__':
    OUTPUT.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
