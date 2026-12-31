"""Build a self-contained Kaggle notebook; no repository imports at runtime."""
from pathlib import Path
import hashlib
import json
import textwrap


ROOT = Path(__file__).resolve().parents[1]
cells = []


def add(kind, source):
    source = textwrap.dedent(source).strip() + "\n"
    cell = {"cell_type": kind, "id": hashlib.sha256(source.encode()).hexdigest()[:12],
            "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
        compile(source, "<notebook-cell>", "exec")
    cells.append(cell)


add("markdown", """
# Tạo training subset MAPLM và DriveLMM-o1 trên Kaggle

Một notebook độc lập, chạy CPU. Seed cố định, chỉ lấy **train**, giữ cấu trúc JSON train gốc.

| Bộ dữ liệu | Mặc định | Sampling |
|---|---:|---|
| MAPLM v1.5 | 10% số frame train (753 frames = 3.012 QA với nguồn hiện tại) | Scene quota cân bằng có giới hạn capacity → uniform frame → giữ SCN, QLT, LAN, INT |
| DriveLMM-o1 | 10% số QA train (1.850 QA với nguồn hiện tại) | Quota tỷ lệ gốc → scene coverage → uniform frame → random QA ưu tiên câu ít lặp |

Quota được tính từ số record train thực tế, **làm tròn xuống**: MAPLM `floor(7.536 × 10%) = 753` frames; Drive `floor(18.507 × 10%) = 1.850` QA. Với MAPLM, 10% áp dụng theo frame, sau đó giữ đúng bốn task/frame.

**Giới hạn đã xác minh từ annotation:** MAPLM chỉ có `frame_id`, `conversations`, `images`, không có scene/timestamp. Mặc định dùng **đáp án SCN làm nhóm loại cảnh và số FR làm proxy thứ tự**, không khẳng định đây là scene liên tục hay thời gian thật. Không dùng SCN answer index trực tiếp vì options có thể khác nhau. Có thể cung cấp CSV mapping thật ở cell cấu hình. Train có cả CAP/OBJ/DES; subset chỉ giữ bốn task bạn yêu cầu, không flatten frame thành các dòng QA.

DriveLMM-o1 TRAIN có `idx`, `image`, `question`, `answer`, `lidar`, **không có nhãn task**. Mặc định stratify theo **10 question templates** đã kiểm tra (không lấy số thứ tự QA làm task). Đây là strata suy ra từ câu hỏi. Bảng mapping bên dưới cũng gán ba nhóm perception/prediction/planning để thống kê; các nhãn này do notebook suy ra, không phải ground truth. Chọn `DRIVE_STRATIFY='task'` nếu muốn quota trực tiếp theo ba nhóm đó.

**Cách chạy:**
1. Tạo Kaggle Notebook, bật Internet. Add Input dataset [MAPLM](https://www.kaggle.com/datasets/cunmincut/maplm-v1-5/data). Không cần GPU.
2. Điền cấu hình. Drive train được tải riêng từ [Hugging Face](https://huggingface.co/datasets/ayeshaishaq/DriveLMMo1/tree/main) ở revision cố định nếu chưa có trong Input.
3. Run đến cell kiểm tra và export. MAPLM mặc định copy đủ bốn ảnh/frame. Hugging Face Drive chỉ chứa annotation, nên Drive mặc định **annotation-only**; đường dẫn ảnh/LiDAR vẫn nguyên gốc. Để tạo subset có ảnh, attach nuScenes tương ứng rồi điền `DRIVE_MEDIA_ROOTS` và bật `DRIVE_COPY_IMAGES`.
4. Cell cuối tạo **hai Kaggle datasets riêng**, mặc định private. Điền owner/slugs, thêm Secrets, bật `RUN_UPLOAD=True` rồi chạy cell đó. Không upload từ máy hiện tại.

Uniform sampling là heuristic giãn thời gian, không có hard minimum gap. Coverage tối đa được ưu tiên trong từng stratum; không tuyên bố tối ưu toàn cục về nội dung ảnh. Notebook không dùng embedding/perceptual hash để chứng minh ảnh khác nhau về thị giác. Question dedup chỉ bỏ bản sao exact trên cùng frame, không xóa câu hỏi cùng template trên các frame khác.

Nguồn định dạng: [MAPLM loader trên Kaggle](https://www.kaggle.com/datasets/cunmincut/maplm-v1-5/data), [MAPLM chính thức](https://github.com/LLVM-AD/MAPLM), [Drive TRAIN](https://huggingface.co/datasets/ayeshaishaq/DriveLMMo1/blob/main/DriveLMMo1_TRAIN.json), [Kaggle API](https://github.com/Kaggle/kaggle-cli/blob/main/src/kaggle/api/kaggle_api_extended.py).
""")

add("code", """
# 1. Cấu hình — chỉnh tại đây
from pathlib import Path
from datetime import datetime, timezone
import os
import sys

SEED = 42
TRAIN_FRACTION = 0.10  # cả hai bộ: 10% train, làm tròn xuống
MAP_TARGET_FRAMES = None  # tự tính sau khi đọc train; không đặt quota cố định
DRIVE_TARGET_QA = None

MAP_TRAIN_JSON = ''  # để trống: tự tìm đúng */data/train/train.json trong /kaggle/input
DRIVE_TRAIN_JSON = ''  # để trống: tìm trong Input, nếu thiếu thì tải riêng TRAIN từ HF
HF_REPO = 'ayeshaishaq/DriveLMMo1'
HF_REVISION = 'fd48e82cef057d4ed2cd439ac67cd13adb01c406'
HF_TRAIN_SHA256 = 'e6aa45cfb5e8f10c794102fc7b7dc80f41accfd1d12363ad1ca57b939973d8c0'

MAP_METADATA_CSV = ''  # CSV: frame_id,scene_id,time_value; time_value là số, dùng cùng đơn vị
MAP_TIME_UNIT = 'seconds'  # đổi thành frame_index nếu CSV dùng thứ tự frame
MAP_REQUIRE_TRUE_METADATA = False  # True: dừng nếu chưa có CSV; False: proxy được ghi rõ

DRIVE_STRATIFY = 'template'  # 'template': 10 strata; 'task': 3 nhóm suy ra
DRIVE_TASK_OVERRIDES = {}  # ví dụ {'moving_direction': 'prediction'} nếu taxonomy của bạn khác

MAP_COPY_IMAGES = True
MAP_MEDIA_ROOTS = []  # để trống: lấy dataset root từ đường dẫn train.json
MAP_MISSING_MEDIA_POLICY = 'exclude_frames'  # 'exclude_frames' hoặc 'error'; kiểm tra trước sampling
DRIVE_COPY_IMAGES = False  # True cần attach ảnh nuScenes; HF repo không chứa ảnh
DRIVE_INCLUDE_LIDAR = False  # nếu True, DRIVE_COPY_IMAGES cũng phải True
DRIVE_MEDIA_ROOTS = []  # root /kaggle/input/... có samples/CAM_FRONT/...; lidar ở đúng relative path

RUN_ID = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
OUTPUT_BASE = Path('/kaggle/working/training_subsets') / RUN_ID
RUN_UPLOAD = False
KAGGLE_OWNER = 'YOUR_KAGGLE_USERNAME'
MAP_DATASET_SLUG = 'maplm-train-subset-10-percent'
DRIVE_DATASET_SLUG = 'drivelmmo1-train-subset-10-percent'
UPLOAD_MODE = 'create'  # 'create' hoặc 'version' nếu dataset đã tồn tại
UPLOAD_PUBLIC = False
KAGGLE_LICENSE = 'other'  # không tự đổi giấy phép nguồn thành CC0

INPUT_ROOT = Path('/kaggle/input')
print('Output run:', OUTPUT_BASE)
""")

add("markdown", """
## Metadata và định nghĩa quota

CSV MAPLM tùy chọn (phải bao phủ **toàn bộ frame hợp lệ trong train**; không trộn metadata thật với proxy):
```csv
frame_id,scene_id,time_value
FR6722,drive_001,12.5
FR720,drive_002,3.0
```
Ví dụ chỉ minh họa, không phải mapping thật. Không tạo scene giả từ nhóm `FR // N`. Với proxy, coverage là coverage **loại cảnh SCN** và gap tính bằng **số FR**, không phải số giây.

MAPLM: quota scene chia đều có bù capacity cho scene nhỏ. Nếu quota nhỏ hơn số scene, chọn scene bằng seed. Chỉ lấy frame có đúng một QA cho mỗi task SCN/QLT/LAN/INT; ghi lại frame thiếu/trùng task trong report.

Drive: Hamilton rounding đảm bảo tổng quota bằng target, sai số mỗi stratum so với tỷ lệ gốc <1 QA. Mặc định 10 templates nên tổng ba nhóm suy ra có sai số cộng dồn do làm tròn; report ghi chênh lệch điểm phần trăm. Nếu dùng `task`, ràng buộc <1 QA áp dụng trực tiếp cho ba nhóm, không cho từng template. Task có quota 0 khi subset quá nhỏ sẽ được báo rõ, không ép minimum làm đổi phân phối.
""")

add("code", (ROOT / "scripts/training_subset_core.py").read_text(encoding="utf-8"))

add("code", """
# 2. Xem taxonomy suy ra — chỉnh DRIVE_TASK_OVERRIDES ở cell cấu hình nếu cần
import pandas as pd
display(pd.DataFrame([
    {'template': template, 'inferred_task': DRIVE_TASK_OVERRIDES.get(template, task),
     'question_pattern': pattern}
    for template, task, pattern in DRIVE_RULES
]))
""")

add("code", """
# 3. Chỉ tìm/tải annotation TRAIN, không dùng load_dataset() gom train/test khác schema
import requests
from urllib.parse import quote

def resolve_one(explicit, candidates, label):
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    candidates = sorted(set(candidates))
    if len(candidates) > 1:
        raise ValueError(f'{label}: có nhiều file; điền đường dẫn cụ thể: {candidates}')
    return candidates[0] if candidates else None

map_path = resolve_one(MAP_TRAIN_JSON, [
    p for p in INPUT_ROOT.rglob('train.json')
    if p.as_posix().endswith('/data/train/train.json')
], 'MAP TRAIN')
if map_path is None:
    raise FileNotFoundError('Add Input cunmincut/maplm-v1-5 hoặc điền MAP_TRAIN_JSON. Không dùng val/test.')
drive_path = resolve_one(DRIVE_TRAIN_JSON,
                         list(INPUT_ROOT.rglob('DriveLMMo1_TRAIN.json')), 'Drive TRAIN')
drive_source_hf = drive_path is None
if drive_path is None:
    cache = Path('/kaggle/working/subset_source_cache') / HF_REVISION
    cache.mkdir(parents=True, exist_ok=True)
    drive_path = cache / 'DriveLMMo1_TRAIN.json'
    if not drive_path.exists():
        url = f'https://huggingface.co/datasets/{HF_REPO}/resolve/{quote(HF_REVISION, safe="")}/DriveLMMo1_TRAIN.json'
        temporary = drive_path.with_suffix('.download')
        with requests.get(url, stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            with temporary.open('wb') as f:
                for chunk in response.iter_content(1024 * 1024):
                    f.write(chunk)
        temporary.replace(drive_path)
    if digest(drive_path) != HF_TRAIN_SHA256:
        raise ValueError('HF TRAIN SHA256 mismatch; kiểm tra revision/cache trước khi tiếp tục')

map_records = load_records(map_path)
drive_records = load_records(drive_path)
if not 0 < TRAIN_FRACTION <= 1:
    raise ValueError('TRAIN_FRACTION phải trong (0, 1]')
MAP_TARGET_FRAMES = math.floor(len(map_records) * TRAIN_FRACTION)
DRIVE_TARGET_QA = math.floor(len(drive_records) * TRAIN_FRACTION)
if not MAP_TARGET_FRAMES or not DRIVE_TARGET_QA:
    raise ValueError('Tỷ lệ quá nhỏ: quota sau làm tròn xuống bằng 0')
# Explicit overrides still need train schemas; no test-to-train field conversion.
assert all({'frame_id', 'conversations', 'images'} <= r.keys() for r in map_records)
assert all({'idx', 'image', 'question', 'answer', 'lidar'} <= r.keys() for r in drive_records)
assert not any('/test/' in p or '/val/' in p for r in map_records for p in r['images'])
print('MAP train:', map_path, '|', len(map_records), 'frames')
print('Drive train:', drive_path, '|', len(drive_records), 'QA')
print(f'Target {TRAIN_FRACTION:.0%}: MAP {MAP_TARGET_FRAMES:,} frames; Drive {DRIVE_TARGET_QA:,} QA (floor)')
print('MAP source tasks:', dict(Counter(c['question_type'] for r in map_records for c in r['conversations'])))
print('Drive source fields:', list(drive_records[0]))
""")

add("code", """
# 4. Chọn subset — không sửa bản ghi gốc
map_metadata = read_map_metadata(MAP_METADATA_CSV)
map_roots = MAP_MEDIA_ROOTS or [map_path.parents[2]]
map_eligible_frames = None
map_media_audit = {'mode': 'not_checked_annotations_only'}
if MAP_MISSING_MEDIA_POLICY not in {'exclude_frames', 'error'}:
    raise ValueError('MAP_MISSING_MEDIA_POLICY phải là exclude_frames hoặc error')
if MAP_COPY_IMAGES:
    map_eligible_frames, map_media_audit = map_media_eligibility(map_records, map_roots)
    print('MAP media preflight:',
          map_media_audit['frames_with_all_images'], 'frames đủ ảnh;',
          map_media_audit['frames_with_missing_images'], 'frames thiếu ảnh;',
          map_media_audit['missing_images'], 'files thiếu')
    if map_media_audit['frames_with_missing_images']:
        print('Ví dụ frame bị loại:', map_media_audit['excluded_frames'][:3])
        if MAP_MISSING_MEDIA_POLICY == 'error':
            raise FileNotFoundError('MAP thiếu ảnh. Kiểm tra MAP_MEDIA_ROOTS, attach ảnh hoặc chọn exclude_frames.')
        print('Lấy quota 10% của train GỐC từ pool đủ ảnh; không giảm quota theo pool còn lại.')
if not map_metadata:
    print('MAP PROXY: scene = SCN answer text; order = numeric FR. Không phải scene/time thật.')
map_subset, map_selected, map_all, map_audit = select_map(
    map_records, MAP_TARGET_FRAMES, SEED, map_metadata, MAP_REQUIRE_TRUE_METADATA,
    eligible_frames=map_eligible_frames)
drive_subset, drive_selected, drive_all, drive_audit = select_drive(
    drive_records, DRIVE_TARGET_QA, SEED, DRIVE_STRATIFY, DRIVE_TASK_OVERRIDES)

map_source_index, _ = map_index(map_records, map_metadata, MAP_REQUIRE_TRUE_METADATA)
map_report = sampling_report(map_source_index, map_selected)
map_report['eligible_pool'] = sampling_report(map_all, map_selected)['original']
map_report['media_preflight'] = map_media_audit
map_report['missing_media_policy'] = MAP_MISSING_MEDIA_POLICY
map_report['time_unit'] = MAP_TIME_UNIT if map_metadata else 'FR_number_PROXY'
map_report['scene_definition'] = 'CSV scene_id' if map_metadata else 'SCN_answer_category_PROXY'
map_report['source_frames'] = len(map_records)
map_report['qa_selected'] = sum(len(r['conversations']) for r in map_subset)
map_report['task_selected'] = dict(Counter(c['question_type'] for r in map_subset for c in r['conversations']))
map_report['audit'] = map_audit
drive_report = sampling_report(drive_all, drive_selected)
drive_report['time_unit'] = 'seconds_from_LiDAR_microsecond_timestamp'
drive_report['task_labels'] = 'question_template_inferred_not_ground_truth'
drive_report['stratify'] = DRIVE_STRATIFY
drive_report['audit'] = drive_audit

assert map_report['qa_selected'] == MAP_TARGET_FRAMES * 4
assert map_report['selected']['scenes'] == min(MAP_TARGET_FRAMES, map_report['eligible_pool']['scenes'])
for row in drive_report['coverage_by_stratum'].values():
    assert row['selected_scenes'] == row['max_possible_scenes']
print(f'MAP: {len(map_subset):,} frames x 4 = {map_report["qa_selected"]:,} QA')
print(f'Drive: {len(drive_subset):,} QA / {drive_report["selected"]["frames"]:,} frames')
print('Drive quotas:', drive_audit['stratum_quota'])
""")

add("code", """
# 5. Kiểm tra phân phối, coverage và độ lặp; gap MAP proxy không đo bằng giây
display(pd.DataFrame([
    {'dataset': name, 'split': split, **report[split]}
    for name, report in [('MAPLM', map_report), ('DriveLMM-o1', drive_report)]
    for split in ('original', 'selected')
]))
display(pd.DataFrame(drive_report['stratum_distribution']))
display(pd.DataFrame(drive_report['task_distribution']))
display(pd.DataFrame(drive_report['coverage_by_stratum']).T)
map_available_scenes = Counter(x['scene'] for x in map_all)
display(pd.DataFrame([
    {'scene_or_PROXY_category': s, 'source_frames': n,
     'eligible_frames_with_media': map_available_scenes[s],
     'selected_frames': map_audit['scene_quota'].get(s, 0)}
    for s, n in sorted(Counter(x['scene'] for x in map_source_index).items())
]))

import matplotlib.pyplot as plt
dist = pd.DataFrame(drive_report['stratum_distribution']).set_index('label')
ax = (100 * dist[['original_fraction', 'selected_fraction']]).plot.bar(figsize=(12, 4))
ax.set_ylabel('% QA')
ax.set_title('DriveLMM-o1: phân phối train và subset theo strata suy ra')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()
print('Lưu ý: câu hỏi cùng template trên các frame khác nhau là hợp lệ; không dedup toàn bộ template.')
""")

add("markdown", """
## Export giữ schema và relative paths

Hai thư mục output độc lập:
```text
maplm_subset/
  data/train/train.json            # JSON array; mỗi frame vẫn chứa conversations, images
  data/train/images/FR.../*.jpg    # nếu MAP_COPY_IMAGES=True
  selection_manifest.csv
  sampling_report.json
  README.md
drive_subset/
  DriveLMMo1_TRAIN.json             # JSON array; giữ nguyên mọi field và answer reasoning
  samples/...                      # nếu DRIVE_COPY_IMAGES=True và attach ảnh nguồn
  selection_manifest.csv
  sampling_report.json
  README.md
```
Không đổi tên ảnh, không chuyển answer index sang text, không thêm cột sampling vào training JSON. `selection_manifest.csv` chứa source index và metadata suy ra riêng. Annotation-only vẫn cần ảnh từ nguồn khi train; bật copy nếu muốn dataset có ảnh.

**Ảnh MAPLM bị thiếu trong Input:** mặc định kiểm tra toàn bộ train trước sampling và loại toàn bộ frame thiếu bất kỳ ảnh nào khỏi pool. Quota vẫn là **10% số frame train gốc** (753 với nguồn hiện tại), không tính lại 10% trên pool nhỏ hơn. Các frame bị loại, file thiếu và thay đổi coverage được ghi trong `sampling_report.json`. Không thay ảnh từ val/test. Nếu không còn đủ frame để đáp ứng quota, cell dừng và yêu cầu bổ sung ảnh hoặc đổi tỷ lệ rõ ràng. Đặt `MAP_MISSING_MEDIA_POLICY='error'` nếu muốn dừng ngay khi phát hiện ảnh thiếu. Nếu ảnh bị mất sau preflight, bước copy vẫn dừng. Các lần chạy mới có RUN_ID riêng để tránh ảnh cũ lẫn vào subset.
""")

add("code", """
# 6. Export hai dataset folders; kiểm tra đọc lại bằng đúng cấu trúc JSON gốc
if DRIVE_INCLUDE_LIDAR and not DRIVE_COPY_IMAGES:
    raise ValueError('DRIVE_INCLUDE_LIDAR yêu cầu DRIVE_COPY_IMAGES=True')
if OUTPUT_BASE.exists():
    raise FileExistsError('Output run đã tồn tại. Chạy lại cell cấu hình để tạo RUN_ID mới.')
OUTPUT_BASE.mkdir(parents=True)
map_out = OUTPUT_BASE / 'maplm_subset'
drive_out = OUTPUT_BASE / 'drive_subset'
map_out.mkdir()
drive_out.mkdir()
map_report['media'] = media_plan(map_subset, 'maplm', map_roots, map_out, MAP_COPY_IMAGES)
drive_report['media'] = media_plan(drive_subset, 'drive', DRIVE_MEDIA_ROOTS, drive_out,
                                    DRIVE_COPY_IMAGES, DRIVE_INCLUDE_LIDAR)
map_json_out = map_out / 'data/train/train.json'
drive_json_out = drive_out / 'DriveLMMo1_TRAIN.json'
dump_json(map_json_out, map_subset)
dump_json(drive_json_out, drive_subset)

map_report['export'] = verify_roundtrip(map_json_out, map_subset)
drive_report['export'] = verify_roundtrip(drive_json_out, drive_subset)
assert all(r == drive_records[x['source_index']] for r, x in zip(drive_subset, drive_selected))
for result, meta in zip(map_subset, map_selected):
    source = map_records[meta['source_index']]
    assert result.keys() == source.keys()
    assert all(result[k] == source[k] for k in source if k != 'conversations')
    assert result['conversations'] == [c for c in source['conversations'] if c['question_type'] in MAP_TASKS]

source_urls = {
    'MAPLM': 'https://www.kaggle.com/datasets/cunmincut/maplm-v1-5/data',
    'DriveLMM-o1': 'https://huggingface.co/datasets/ayeshaishaq/DriveLMMo1',
}
for name, folder, source, selected, report in [
    ('MAPLM', map_out, map_path, map_selected, map_report),
    ('DriveLMM-o1', drive_out, drive_path, drive_selected, drive_report),
]:
    report['provenance'] = {
        'source_url': source_urls[name], 'source_file': str(source),
        'source_sha256': digest(source), 'seed': SEED, 'run_id': RUN_ID, 'train_only': True,
        'hf_revision': HF_REVISION if name == 'DriveLMM-o1' and drive_source_hf else None,
        'requested_frames': MAP_TARGET_FRAMES if name == 'MAPLM' else None,
        'requested_train_fraction': TRAIN_FRACTION, 'quota_rounding': 'floor',
        'requested_qa': MAP_TARGET_FRAMES * 4 if name == 'MAPLM' else DRIVE_TARGET_QA,
        'drive_task_overrides': DRIVE_TASK_OVERRIDES if name == 'DriveLMM-o1' else None,
        'map_metadata_sha256': digest(MAP_METADATA_CSV) if name == 'MAPLM' and MAP_METADATA_CSV else None,
    }
    dump_json(folder / 'sampling_report.json', report)
    write_manifest(folder / 'selection_manifest.csv', selected)
    lines = [f'# {name} training subset', '', f'Source: {source_urls[name]}',
             f'Seed: {SEED}. Train only. Original training JSON schema retained.',
             f'Media mode: {report["media"]["mode"]}. Original relative references retained.',
             'See sampling_report.json for quotas, source SHA256, units, coverage and limitations.',
             'See selection_manifest.csv for original record indices. Derived metadata is outside the training JSON.']
    if name == 'MAPLM':
        lines.append('Only SCN, QLT, LAN, INT conversations retained: exactly four QA per selected frame.')
        lines.append('Scene/order: ' + report['scene_definition'] + '; unit: ' + report['time_unit'])
        lines.append('Frames missing any image are excluded before sampling when copying images; quota uses original train size. See media_preflight in the report.')
    else:
        lines.append('Task/template labels are inferred from question rules, not source ground-truth labels.')
        lines.append('Image and LiDAR binaries are not supplied by the Hugging Face annotation repository.')
    (folder / 'README.md').write_text('\\n'.join(lines) + '\\n', encoding='utf-8')
    print(name, folder, report['export'])

EXPORT_VERIFIED = True
EXPORT_SETTINGS = (SEED, TRAIN_FRACTION, MAP_TARGET_FRAMES, DRIVE_TARGET_QA, DRIVE_STRATIFY,
                   dict(DRIVE_TASK_OVERRIDES), MAP_METADATA_CSV,
                   MAP_COPY_IMAGES, MAP_MISSING_MEDIA_POLICY, DRIVE_COPY_IMAGES, DRIVE_INCLUDE_LIDAR)
print('Export hoàn tất. File train giữ schema gốc; xem report trước khi upload.')
""")

add("markdown", """
## Upload vào hai Kaggle datasets riêng

Thêm Secrets `KAGGLE_USERNAME` và `KAGGLE_KEY` (API credentials legacy), hoặc `KAGGLE_API_TOKEN` nếu dùng token mới. Không điền key trực tiếp vào code. Điền `KAGGLE_OWNER`, hai slugs khác nhau ở cell cấu hình. Đặt `RUN_UPLOAD=True` khi muốn upload; giữ `UPLOAD_PUBLIC=False` để tạo private datasets. Giấy phép Drive trên Hub ghi `unknown`, metadata xuất dùng `other`, không tự gán CC0.

`UPLOAD_MODE='create'` tạo dataset mới. Nếu dataset đã có, chủ động chọn `'version'`; cell không tự đổi lỗi tạo dataset thành update. Kaggle API `dir_mode='zip'` upload cả subfolders; tùy cách tải về, giải nén `data.zip` (MAPLM) hoặc `samples.zip` (Drive) tại dataset root để giữ nguyên relative paths. `convert_to_csv=False` giữ JSON. Secrets không được đưa vào file output.
""")

add("code", """
# 7. CELL CUỐI — upload hai dataset độc lập khi bạn bật RUN_UPLOAD
if not RUN_UPLOAD:
    print('Chưa upload. Điền owner/slugs, thêm Kaggle Secrets và đặt RUN_UPLOAD=True.')
else:
    assert globals().get('EXPORT_VERIFIED'), 'Chạy export và kiểm tra trước'
    current_settings = (SEED, TRAIN_FRACTION, MAP_TARGET_FRAMES, DRIVE_TARGET_QA, DRIVE_STRATIFY,
                        dict(DRIVE_TASK_OVERRIDES), MAP_METADATA_CSV,
                        MAP_COPY_IMAGES, MAP_MISSING_MEDIA_POLICY, DRIVE_COPY_IMAGES, DRIVE_INCLUDE_LIDAR)
    if current_settings != EXPORT_SETTINGS:
        raise ValueError('Cấu hình sampling/media đã đổi sau export. Chạy lại sampling và export trước khi upload.')
    if KAGGLE_OWNER == 'YOUR_KAGGLE_USERNAME' or not KAGGLE_OWNER:
        raise ValueError('Điền KAGGLE_OWNER ở cell cấu hình')
    if MAP_DATASET_SLUG == DRIVE_DATASET_SLUG:
        raise ValueError('Hai dataset phải dùng hai slug khác nhau')
    if UPLOAD_MODE not in {'create', 'version'}:
        raise ValueError('UPLOAD_MODE phải là create hoặc version')
    for slug in (MAP_DATASET_SLUG, DRIVE_DATASET_SLUG):
        if not re.fullmatch(r'[a-z0-9][a-z0-9-]{5,49}', slug):
            raise ValueError(f'Slug cần 6–50 ký tự a-z, 0-9, dấu gạch: {slug}')
    # Authenticate via environment or Kaggle Secrets. Never print secret values.
    if not os.environ.get('KAGGLE_API_TOKEN') and not (
        os.environ.get('KAGGLE_USERNAME') and os.environ.get('KAGGLE_KEY')
    ):
        from kaggle_secrets import UserSecretsClient
        secrets = UserSecretsClient()
        try:
            os.environ['KAGGLE_API_TOKEN'] = secrets.get_secret('KAGGLE_API_TOKEN')
        except Exception:
            os.environ['KAGGLE_USERNAME'] = secrets.get_secret('KAGGLE_USERNAME')
            os.environ['KAGGLE_KEY'] = secrets.get_secret('KAGGLE_KEY')

    import importlib.util
    import subprocess
    if importlib.util.find_spec('kaggle') is None:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'kaggle'])
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    uploads = [
        (map_out, MAP_DATASET_SLUG, 'MAPLM train subset', map_json_out, map_subset),
        (drive_out, DRIVE_DATASET_SLUG, 'DriveLMM o1 train subset', drive_json_out, drive_subset),
    ]
    # Preflight both before the first upload; reject edits after verified export.
    for folder, slug, title, training_file, expected in uploads:
        verify_roundtrip(training_file, expected)
        if not (folder / 'sampling_report.json').is_file():
            raise FileNotFoundError('Missing sampling report')
        description = (folder / 'README.md').read_text(encoding='utf-8')
        dump_json(folder / 'dataset-metadata.json', {
            'title': title, 'id': f'{KAGGLE_OWNER}/{slug}',
            'licenses': [{'name': KAGGLE_LICENSE}], 'description': description,
        })
    for folder, slug, title, training_file, expected in uploads:
        if UPLOAD_MODE == 'create':
            result = api.dataset_create_new(str(folder), public=UPLOAD_PUBLIC,
                quiet=False, convert_to_csv=False, dir_mode='zip')
        else:
            result = api.dataset_create_version(str(folder),
                version_notes=f'Train subset seed={SEED}; run={map_report["provenance"]["run_id"]}',
                quiet=False, convert_to_csv=False, delete_old_versions=False, dir_mode='zip')
        error = result.get('error') if isinstance(result, dict) else getattr(result, 'error', None)
        status = result.get('status') if isinstance(result, dict) else getattr(result, 'status', None)
        if error or str(status).lower() == 'error':
            raise RuntimeError(f'Upload {slug} failed: {error or status}')
        print('Upload submitted:', f'https://www.kaggle.com/datasets/{KAGGLE_OWNER}/{slug}')
    print('Đã gửi hai yêu cầu upload. Kaggle có thể cần thời gian xử lý dataset.')
""")

notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
    "kaggle": {"accelerator": "none", "isInternetEnabled": True},
}, "cells": cells}
target = ROOT / "notebooks/kaggle_maplm_drivelmmo1_training_subsets.ipynb"
target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(target)
