"""Generate a CPU report from the synced smoke test or full DriveLM run."""
import argparse
import os
from pathlib import Path

import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / 'notebooks' / 'drivemm_attention_report_smoke8.ipynb'


def build(full=False):
    book = nb.v4.new_notebook(metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'}
    })
    scope = {}
    count = 0

    def note(text):
        book.cells.append(nb.v4.new_markdown_cell(text.strip()))

    def code(text):
        nonlocal count
        count += 1
        cell = nb.v4.new_code_cell(text.strip(), execution_count=count)
        def capture(payload, *, raw):
            assert raw
            cell.outputs.append(nb.v4.new_output('display_data', data=payload))
        scope['display'] = capture
        exec(compile(cell.source, f'<report cell {count}>', 'exec'), scope)
        if not cell.outputs:
            raise ValueError('Missing output')
        book.cells.append(cell)

    note("""
# DriveMM-7B · Báo cáo attention trên L4

**DriveLM test · 16.817 câu · 189 frame · 6 camera · không pruning**

Mở trực tiếp để xem các đầu ra đã lưu. Chạy lại trong repo bằng CPU với NumPy, Matplotlib
và dữ liệu trong `attention_outputs/drivemm_full`. Bảng minh họa hiển thị 8 câu đầu,
các thống kê và biểu đồ tổng hợp dùng toàn bộ tập test.
""" if full else """
# DriveMM-7B · Báo cáo thử nghiệm attention trên L4

**DriveLM test · 8 câu đầu tiên · 8 frame · 6 camera · không pruning**

Cả 8 câu đã sinh câu trả lời và lưu đủ hai loại attention ở 32 layer. Batch 2 qua bước hiệu chỉnh,
batch 4 hết VRAM. Khi sinh thực tế, mỗi batch chỉ có một câu vì worker gom câu hỏi theo frame.

Các cell dưới đây đọc dữ liệu từ lần chạy qua SSH. Đầu ra đã được lưu trong notebook để xem trực tiếp.
Muốn tính lại, mở notebook trong repo với Python, NumPy và Matplotlib. Dữ liệu nằm trong
`attention_outputs/drivemm_smoke8_synced` và `attention_outputs/drivemm_smoke8/test8.jsonl`.
Không cần kết nối Colab hoặc nạp model. Mẫu nhỏ này chỉ dùng để kiểm tra quy trình.
""")
    code(f"full = {full!r}\n" + r'''
from pathlib import Path
from html import escape
from collections import Counter
from contextlib import closing
import base64, io, json, sqlite3
import numpy as np
from matplotlib.figure import Figure
from matplotlib.colors import LogNorm
from matplotlib.ticker import PercentFormatter

if 'display' not in globals():
    from IPython.display import display

relative = Path('attention_outputs') / ('drivemm_full' if full else 'drivemm_smoke8_synced')
folder = next(p / relative for p in (Path.cwd(), *Path.cwd().parents) if (p / relative / 'run.json').exists())
read = lambda name: json.loads((folder / name).read_bytes())
run, cal, res, metrics = map(read, ['run.json', 'calibration.json', 'resources.json', 'metrics.json'])
env = res['environment']
stages = res['stages']
pred = [json.loads(line) for line in (folder / 'predictions.jsonl').read_bytes().splitlines()]
test = pred if full else [json.loads(line) for line in (folder.parent / 'drivemm_smoke8/test8.jsonl').read_bytes().splitlines()]
assert len(pred) == len(test) == len(run['sample_ids']) == (16817 if full else 8)
assert cal['fingerprint'] == run['fingerprint'] and run['layers'] == 32
assert all(p['eval_id'] == t['eval_id'] == i and p['sample_id'] == t['sample_id'] == run['sample_ids'][i]
           and (full or p['reference'] == t['answer']) for i,(p,t) in enumerate(zip(pred,test)))

def table(headers, rows):
    rows = [list(map(str, r)) for r in rows]
    def line(values, tag, bg, fg):
        return '<tr>' + ''.join(f'<{tag} style="background:{bg};color:{fg};padding:8px 12px;text-align:left;'
            f'vertical-align:top;border-bottom:1px solid #dbe5eb">{escape(v)}</{tag}>' for v in values) + '</tr>'
    body = ''.join(line(r, 'td', '#f1f6f8' if i%2 else '#ffffff', '#163345') for i,r in enumerate(rows))
    html = '<table style="font:14px/1.5 sans-serif;border-collapse:collapse">' + line(headers,'th','#14374a','#fff') + body + '</table>'
    display({'text/html': html, 'text/plain': '\n'.join(' | '.join(r) for r in [headers]+rows)}, raw=True)

def plot(fig, alt):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=130, facecolor='white', bbox_inches='tight', pad_inches=.18)
    display({'image/png': base64.b64encode(buf.getvalue()).decode(), 'text/plain': alt}, raw=True)

def gib(value):
    return '—' if value is None else f'{value / 2**30:.2f}'

table(['Cấu hình', 'Giá trị'], [
    ['Checkpoint', run['identity']['model']['id'] + ' @ ' + run['identity']['model']['revision']],
    ['GPU', env['gpu'] + ' · ' + gib(env['gpu_vram_total']) + ' GiB khả dụng theo PyTorch'],
    ['Môi trường', f"Python {env['python']} · PyTorch {env['torch']} · CUDA {env['cuda']}"],
    ['Thư viện', f"Transformers {env['transformers']} · Tokenizers {env['tokenizers']}"],
    ['Suy luận', 'FP16 · SDPA · greedy · tối đa 1.024 token mới'],
    ['Đầu vào', f"{len(test)} câu · {len(set(run['frame_of'].values()))} frame · feature cache sau projector"],
    ['Mã lần chạy', run['fingerprint']]])
''')
    note("""
## 1 · Chọn batch size

Worker thử các batch trên những prompt dài nhất, ép sinh cùng số token ở mỗi lần đo.
Cột tốc độ chỉ áp dụng cho bài thử này. Dấu gạch ngang biểu thị giá trị không đo được.
""")
    code(r'''
selected = cal['selected']['batch_size']
trials = []
for t in cal['trials']:
    size = t['batch_size']
    result = ('Đã chọn' if size == selected else 'Đạt') if t['passed'] else t['error']
    trials.append([size, result, t['prompt_tokens_max'], t['new_tokens'],
                   f"{t['seconds']:.2f}" if t['passed'] else '—',
                   f"{t['questions_per_second']:.3f}" if t['passed'] else '—',
                   gib(t.get('gpu_device_used_peak')), gib(t.get('torch_allocated_peak')),
                   gib(t.get('torch_reserved_peak'))])
table(['Batch', 'Kết quả', 'Prompt¹', 'Token mới', 'Giây', 'Câu/s', 'GPU (GiB)', 'Allocated', 'Reserved'], trials)
''')
    note("""
¹ Số token của prompt dài nhất trước khi mở rộng sáu vị trí ảnh. Hai cột cuối là đỉnh bộ nhớ PyTorch,
đơn vị GiB. Worker chọn batch nhanh nhất trong các lần thử thành công.

## 2 · Thời gian và tài nguyên

Các đỉnh theo giai đoạn bao gồm chi phí thu attention. RAM và ổ đĩa là tổng mức sử dụng của hệ thống.
RSS là bộ nhớ thường trú của tiến trình. Thời gian tải model phụ thuộc vào cache của phiên.
""" + ("" if full else """
Trong lần thử 8 câu, checkpoint được tải song song với cache. Thời gian mở lại model không bao gồm lần tải đó.
"""))
    code(r'''
names = {'download_cache':'Tải cache', 'download_model':'Tải hoặc mở lại model', 'verify_model':'Kiểm tra model',
         'validate_cache':'Kiểm tra cache', 'tokenize':'Tách token', 'load_model':'Nạp lên GPU',
         **{f"calibration_b{t['batch_size']}": f"Thử batch {t['batch_size']}" for t in cal['trials'] if t['passed']},
         'generation':'Sinh câu trả lời'}
rows = []
for key, name in names.items():
    s = stages[key]
    rows.append([name, f"{s['seconds']:.2f}", gib(s.get('gpu_device_used_peak')) if 'torch_allocated_peak' in s else '—',
                 gib(s.get('ram_used_peak')), gib(s.get('rss_peak')), gib(max(s.get('disk_used_peak',{}).values(),default=None))])
table(['Giai đoạn', 'Giây', 'VRAM (GiB)', 'RAM (GiB)', 'RSS (GiB)', 'Ổ đĩa (GiB)'], rows)
''')
    note("""
## 3 · Điểm và câu trả lời

Các điểm dùng thang hiển thị của bộ chấm trong repo (giá trị gốc × 100). CIDEr có thể vượt 100.
Đối chiếu tám ví dụ đầu với đáp án tham chiếu trong bảng cuối.
""")
    code(r'''
keys = ['BLEU-1','BLEU-2','BLEU-3','BLEU-4','METEOR','ROUGE-L','CIDEr']
table(keys, [[f"{metrics['metrics_display'][k]:.3f}" for k in keys]])
g = metrics['generation']
table(['Câu/s khi sinh', 'Token mới TB', 'Dài nhất', 'Chạm giới hạn', 'Khớp chuỗi tuyệt đối'], [[
    f"{len(pred)/stages['generation']['seconds']:.3f}", g['mean_new_tokens'], g['max_new_tokens'],
    g['unfinished_at_1024_tokens'], f"{sum(p['reference']==p['prediction'] for p in pred)}/{len(pred)}"]])
table(['ID', 'Câu hỏi', 'Đáp án tham chiếu', 'DriveMM'], [
    [p['eval_id'], t['question'], p['reference'], p['prediction']] for p,t in zip(pred[:8],test[:8])])
''')
    note("""
## 4 · Attention qua 32 layer

**Last** lấy hàng attention của token cuối prompt ở bước prefill. **Mean** lấy trung bình các hàng
thuộc nội dung câu hỏi, theo cách đánh dấu của MVPruner. Cả hai đã được lấy trung bình trên các head.
Mỗi giá trị dưới đây là tổng trọng số trên 4.374 patch ảnh, sau đó lấy trung bình các câu.
Mẫu số của softmax vẫn bao gồm các key văn bản hợp lệ. Layer được đánh số từ 0.
""")
    code(r'''
from hashlib import sha256

methods = ['last', 'mean']
totals = {k: np.zeros((32, 6, 729), dtype=np.float64) for k in methods}
seen, sizes = set(), Counter()
with closing(sqlite3.connect((folder / 'attention.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
    assert db.execute('SELECT fingerprint, total FROM run').fetchone() == (run['fingerprint'],len(pred))
    for receipt, blob in db.execute('SELECT receipt,npz FROM batches'):
        batch = json.loads(receipt)
        assert batch['fingerprint'] == run['fingerprint']
        assert sha256(blob).hexdigest() == batch['records'][0]['attention']['sha256']
        sizes[len(batch['records'])] += 1
        with np.load(io.BytesIO(blob), allow_pickle=False) as z:
            assert z['fingerprint'].item() == run['fingerprint']
            ids = z['eval_id'].tolist()
            assert ids == [r['eval_id'] for r in batch['records']]
            assert all(pred[r['eval_id']]['prediction'] == r['prediction'] for r in batch['records'])
            assert not seen.intersection(ids)
            seen.update(ids)
            for k in methods:
                x = z[k]
                assert x.shape == (len(ids),32,6,729) and x.dtype == np.float16
                assert np.isfinite(x).all() and x.min() >= 0
                totals[k] += x.sum(axis=0, dtype=np.float64)

assert seen == set(range(len(pred)))
avg = {k: totals[k] / len(pred) for k in methods}
mass = {k: avg[k].sum(axis=(1,2)) for k in methods}
table(['Đã xác minh', 'Batch thực tế', 'Mỗi câu và mỗi cách đo', 'Kiểu lưu'], [[
    f'{len(seen)} câu · {2*len(seen)} tensor', ', '.join(f'{n} batch × {s} câu' for s,n in sizes.items()),
    '32 layer × 6 camera × 729 patch', 'FP16']])
''')
    code(r'''
layer = 15
fig = Figure(figsize=(11,3.8))
ax = fig.subplots()
ax.set_title('Tỷ trọng attention dành cho các patch ảnh', loc='left', fontsize=15, color='#14374a', pad=15)
ax.axvline(layer, color='#8499a3', ls='--', lw=1)
for k, color in zip(methods, ['#006e83','#ba4d21']):
    ax.plot(range(32), mass[k], color=color, label=k.capitalize(), marker='o', markersize=4, lw=2)
    ax.scatter([layer], [mass[k][layer]], s=65, edgecolors='white', color=color, zorder=4)
ax.set(xlim=(-.4,31.4), ylim=(0,max(v.max() for v in mass.values())*1.1), xlabel='Layer')
ax.set_xticks([0,4,8,12,15,18,22,26,31])
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.spines[:].set_visible(False)
ax.grid(axis='y',color='#dfe8eb')
ax.set_axisbelow(True)
ax.legend(frameon=False,ncol=2,loc='upper right')
plot(fig, 'Tổng attention vào các patch ảnh theo layer, trung bình trên các câu.')
table(['Cách đo', 'Layer 0', 'Layer 13', f'Layer {layer}', 'Layer 31'],
      [[k.capitalize()] + [f'{mass[k][l]:.2%}' for l in [0,13,layer,31]] for k in methods])
''')
    note(("" if full else """
Trong mẫu này, Last đạt đỉnh ở layer 0 và Mean đạt đỉnh ở layer 13. Ở layer 15, Mean dành
khoảng 12,63% attention cho các patch ảnh, còn Last dành 8,53%. Phần còn lại bao gồm văn bản
và các token đặc biệt, kể cả token xuống dòng của ảnh.
""") + """

## 5 · So sánh sáu camera tại layer 15

Câu có `eval_id=1` nhắc đến một vật thể ở camera trước bên phải.
Đổi `example_id` trong cell dưới hoặc `layer` trong cell trước để xem trường hợp khác.
Mỗi ô là một patch của lưới 27 × 27. Màu dùng chung thang logarit trên cả 12 bản đồ.
Số dưới từng camera là tổng attention của 729 patch, tính trên toàn bộ key hợp lệ.
""")
    code(r'''
example_id = 1
cameras = ['Trước','Trước trái','Trước phải','Sau','Sau trái','Sau phải']
table(['ID', 'Câu hỏi', 'Tham chiếu', 'DriveMM'], [[example_id, test[example_id]['question'],
      pred[example_id]['reference'], pred[example_id]['prediction']]])
with closing(sqlite3.connect((folder / 'attention.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
    pos, raw = db.execute('SELECT position,npz FROM questions JOIN batches ON batch=name WHERE eval_id=?',
                          (example_id,)).fetchone()
with np.load(io.BytesIO(raw), allow_pickle=False) as z:
    assert z['eval_id'][pos] == example_id
    grid = np.stack([z[k][pos,layer] for k in methods]).astype(np.float32).reshape(2,6,27,27)
positive = grid[grid>0]
norm = LogNorm(vmin=positive.min(), vmax=positive.max())
fig = Figure(figsize=(12,5.65))
axes = fig.subplots(2,6)
fig.subplots_adjust(left=.074, right=.99, bottom=.205, top=.815, wspace=.12, hspace=.42)
fig.text(.074,.954,f'Attention trên từng patch ảnh  ·  Câu {example_id}  /  Layer {layer}',
         color='#14374a',weight='bold',fontsize=15)
for i,k in enumerate(methods):
    for j,cam in enumerate(cameras):
        ax = axes[i,j]
        image = ax.imshow(np.ma.masked_equal(grid[i,j],0), cmap='magma', norm=norm, interpolation='nearest')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        if i == 0:
            ax.set_title(cam, fontsize=11, color='#14374a', pad=9)
        if j == 0:
            ax.set_ylabel(k.capitalize(), fontsize=12, weight='bold', labelpad=10, color='#14374a')
        ax.set_xlabel(f'{grid[i,j].sum():.2%}', fontsize=10, labelpad=6)
bar = fig.colorbar(image, cax=fig.add_axes([.235,.082,.57,.025]), orientation='horizontal')
bar.set_label('Trọng số attention trên mỗi patch · thang logarit', fontsize=10)
bar.outline.set_visible(False)
plot(fig, 'So sánh attention Last và Mean theo camera, dùng chung thang màu.')
''')
    if not full:
        note("""
Ở ví dụ mặc định, camera trước bên phải nhận **3,02%** attention theo Mean và **1,64%** theo Last.
Camera có tổng trọng số lớn nhất theo Last là camera trước. Theo Mean, camera trước bên phải đứng đầu.
Sự khác biệt này mô tả phân bố attention ở một layer. Nó không xác định nguyên nhân model trả lời sai.
""")
    note("""
## 6 · Ba cách xem attention trung bình

Với mỗi layer, mỗi vị trí của từng camera được lấy trung bình trên các câu **trước** khi vẽ.
Mỗi câu có trọng số như nhau. Last và Mean dùng chung các khoảng histogram, giới hạn trục
và thang màu theo từng loại hình. Không chuẩn hóa lại trên các patch ảnh.

Cell dưới kiểm tra số vị trí và thiết lập thang đo. Các cell tiếp theo lưu PNG và PDF trong
`figures/last/` và `figures/mean/` bên cạnh file SQLite. Phóng to các file này để xem chi tiết.
""")
    code(r'''
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable

flat = {k: avg[k].reshape(32, 4374) for k in methods}
for k in methods:
    np.testing.assert_allclose(flat[k].sum(axis=1), mass[k], atol=1e-10)
vmax = max(a.max() for a in flat.values())
vmin = 10.0 ** np.floor(np.log10(min(a[a>0].min() for a in flat.values())))
atlas_norm = LogNorm(vmin, vmax)
atlas_cmap = colormaps['viridis'].with_extremes(bad='#d2d9df')
edges = np.linspace(0, vmax, 101)
hist = {k: np.stack([np.histogram(row, bins=edges)[0] for row in flat[k]]) for k in methods}
assert all((h.sum(axis=1) == 4374).all() for h in hist.values())
count_norm = LogNorm(1, max(h.max() for h in hist.values()))
ink = '#14374a'

def export(fig, method, name, description):
    target = folder / 'figures' / method
    target.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(target / f'{name}.{ext}', dpi=210, facecolor='white', bbox_inches='tight', pad_inches=.18)
    plot(fig, f'{method.capitalize()} · {description}')
    fig.clear()

def heading(fig, method, title, detail):
    fig.text(.05, .985, f'{title}   /   {method.capitalize()}', color=ink, weight='bold', fontsize=17, va='top')
    fig.text(.05, .985 - .32/fig.get_figheight(), f'DriveMM-7B   ·   {len(pred)} câu   ·   {detail}',
             color='#456576', fontsize=11, va='top')

table(['Cách đo','Layer','Vị trí mỗi layer','Trọng số nhỏ nhất','Trọng số lớn nhất'],
      [[k.capitalize(), *flat[k].shape, f'{flat[k].min():.3e}', f'{flat[k].max():.3e}'] for k in methods])
''')
    note("""
### 6.1 · Layer Histogram

Mỗi cột đếm 4.374 vị trí ảnh theo 100 khoảng trọng số có độ rộng bằng nhau.
Màu sáng biểu thị nhiều vị trí, màu trắng là khoảng không có vị trí nào.
Trục dọc hiển thị trọng số nhân 1.000 để dễ đọc.
""")
    code(r'''
def layer_histogram(k):
    fig = Figure(figsize=(12,5.6))
    heading(fig, k, 'Layer Histogram', '100 khoảng tuyến tính   ·   số vị trí theo thang logarit')
    ax = fig.add_axes([.076,.13,.805,.695])
    im = ax.imshow(np.ma.masked_equal(hist[k].T, 0), origin='lower', aspect='auto',
                   extent=(-.5,31.5,0,1000*vmax), interpolation='nearest', cmap='magma', norm=count_norm)
    ax.set(xticks=np.arange(32), xlabel='Layer', ylabel='Trọng số trung bình × 1.000')
    ax.spines[['top','right']].set_visible(False)
    fig.colorbar(im, cax=fig.add_axes([.904,.13,.018,.695]), label='Số vị trí')
    export(fig, k, 'layer_histogram', 'Phân bố trọng số trung bình theo layer')

for k in methods:
    layer_histogram(k)
''')
    note("""
### 6.2 · Spatial Atlas

Mỗi layer có sáu bản đồ 27 × 27. Đọc từ trái sang phải rồi từ trên xuống dưới.
Các patch giữ nguyên thứ tự hàng và cột của encoder. Trọng số bằng 0 hiển thị màu xám.
""")
    code(r'''
def atlas_grid(k, title, detail, height):
    fig = Figure(figsize=(15.5, height))
    heading(fig, k, title, detail)
    axes = fig.subplots(16,2)
    top_margin = 1.70 if title == 'Token Atlas' else 1.21
    fig.subplots_adjust(left=.052, right=.981, top=1-top_margin/height, bottom=1.24/height,
                        wspace=.105, hspace=.60 if title == 'Token Atlas' else .47)
    fig.colorbar(ScalarMappable(norm=atlas_norm, cmap=atlas_cmap),
                 cax=fig.add_axes([.24,.66/height,.54,.16/height]), orientation='horizontal',
                 label='Trọng số attention trung bình · thang logarit')
    return fig, axes

def spatial_atlas(k):
    fig, axes = atlas_grid(k, 'Spatial Atlas', '6 camera   ·   27 × 27 patch mỗi camera', 27)
    for idx, ax in enumerate(axes.flat):
        tiles = avg[k][idx].reshape(6,27,27)
        ax.imshow(np.ma.masked_equal(np.hstack(tiles),0), interpolation='nearest',
                  cmap=atlas_cmap, norm=atlas_norm, origin='upper')
        ax.set_title(f'Layer {idx:02d}', loc='left', color=ink, fontsize=11, weight='bold', pad=5)
        ax.set_xticks(13 + np.arange(6)*27, cameras, fontsize=9)
        ax.tick_params(length=0, pad=3)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        for boundary in np.arange(1,6)*27-.5:
            ax.axvline(boundary, color='white', lw=2.0)
    export(fig, k, 'spatial_atlas', 'Bản đồ 32 layer và 6 camera')

for k in methods:
    spatial_atlas(k)
''')
    note("""
### 6.3 · Token Atlas

Mỗi biểu đồ xếp 4.374 patch theo thứ tự token. Mỗi đoạn tương ứng với 729 patch của một camera.
Chiều cao và màu của vạch cùng biểu diễn trọng số trung bình trên thang logarit.
Token có trọng số bằng 0 không có vạch. Dùng bản PDF hoặc PNG để xem từng layer ở kích thước lớn.
""")
    code(r'''
def token_atlas(k):
    fig, axes = atlas_grid(k, 'Token Atlas', '4.374 vị trí mỗi layer   ·   729 vị trí mỗi camera', 36)
    ticks = [0,729,1458,2187,2916,3645,4373]
    for idx, ax in enumerate(axes.flat):
        row = flat[k][idx]
        x = np.flatnonzero(row > 0)
        ax.set(yscale='log', ylim=(vmin,vmax), xlim=(-.5,4373.5))
        ax.vlines(x, vmin, row[x], colors=atlas_cmap(atlas_norm(row[x])),
                  linewidth=.29, rasterized=True, antialiased=False)
        for boundary in ticks[1:-1]:
            ax.axvline(boundary-.5, color='#e4ebee', lw=.85)
        ax.set_xticks(ticks, [str(t) for t in ticks], fontsize=8)
        ax.set_yticks([1e-7,1e-5,1e-3])
        ax.tick_params(axis='both', labelsize=8, length=2, colors=ink)
        ax.spines[['top','right']].set_visible(False)
        ax.set_title(f'Layer {idx:02d}', loc='left', fontsize=11, weight='bold', color=ink, pad=21)
        for j,cam in enumerate(cameras):
            ax.text((j+.5)/6, 1.035, cam, ha='center', va='bottom', transform=ax.transAxes,
                    fontsize=8.5, color=ink)
    export(fig, k, 'token_atlas', 'Trọng số của từng token trên 32 layer')

for k in methods:
    token_atlas(k)
''')
    for i, cell in enumerate(book.cells):
        cell.id = f'drivemm-smoke-{i:02d}'
    nb.validate(book)
    return book


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    result = build(full=args.full)
    target = TARGET.with_name('drivemm_attention_report_full.ipynb') if args.full else TARGET
    temp = target.with_suffix('.ipynb.tmp')
    nb.write(result, temp)
    nb.validate(nb.read(temp, as_version=4))
    temp.replace(target)
    print(target)

