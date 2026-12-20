"""Derive the attention notebook from the unmodified baseline notebook builder."""
import ast
import json

if __package__:
    from . import build_drivemm_baseline_notebook as baseline
else:
    import build_drivemm_baseline_notebook as baseline

ROOT = baseline.ROOT
NOTEBOOK = 'colab_drivemm_attention.ipynb'

INTRO = """# DriveMM-7B on Colab with prefill attention

Use an L4 to measure the 24 GB configuration. Run cells 1–9 in order. The attention worker is bundled
with this notebook. The setup cell fetches the existing cache and scoring libraries from the repository.

- **Last** uses the final valid prompt token before decoding.
- **Mean** averages only the question tokens between MVPruner's two markers. It excludes the assistant header and trailing newlines.
- Both average all heads in every decoder layer after causal softmax over the full context. The six sets of 729 patches exclude image newlines.
- **Storage** is about 8.8 GiB for both FP16 maps at 32 layers across 16,817 questions, plus receipts and predictions.
  Use a separate Drive folder. Calibration and generation include attention extraction, so use the original notebook for baseline resource measurements.
- **Resume** by rerunning cells 1–7 with the same Drive folder. Cell 9 checks all saved batches and builds the lookup index.
"""

REPORT = """
# Verify every batch, then inspect one example by eval_id.
from drivemm_baseline.attention import verify
import numpy as np
print('Verified attention for', verify(DRIVE_RUN), 'questions')
ATTENTION = DRIVE_RUN / 'attention'
INDEX = json.loads((ATTENTION / 'index.json').read_text())

def load_attention(eval_id):
    record = INDEX['records'][str(eval_id)]
    with np.load(ATTENTION / record['file'], allow_pickle=False) as batch:
        return {name: batch[name][record['row']].copy() for name in ('last', 'mean')}

example = load_attention(0)
print(INDEX['cameras'])
for name, values in example.items():
    print(name, values.shape, values.dtype, '(layer, camera, patch)')
"""


def make_notebook():
    book = baseline.make_notebook()
    cells = book['cells']
    source = [''.join(cell['source']) for cell in cells]
    source[0] = INTRO + '\n- **Input:**' + baseline.INTRO.split('- **Input:**', 1)[1]
    # Use a private runtime directory so the local worker is available before any Git push.
    bundle = """# Use a fresh worker snapshot without modifying the Git checkout.
RUNTIME = Path(tempfile.mkdtemp(prefix='drivemm-attention-', dir='/content'))
for name in ('internvl_benchmark', 'drivemm_cache'):
    (RUNTIME / name).symlink_to(SOURCE / name, target_is_directory=True)
worker_dir = RUNTIME / 'drivemm_baseline'
worker_dir.mkdir()
"""
    for path in sorted((ROOT / 'drivemm_baseline').glob('*.py')):
        body = path.read_text(encoding='utf-8')
        bundle += f"(worker_dir / {path.name!r}).write_text({body!r}, encoding='utf-8')\n"
    source[1] = (source[1].replace('Push the `drivemm-7b` branch first.', 'Set up the capture worker.')
                 .replace('/content/visualize-drivemm-source', '/content/drivemm-attention-source')
                 .replace('/content/drivemm_baseline', '/content/drivemm_attention')
                 .replace('activate_source(SOURCE, packages=PACKAGES)', bundle + 'activate_source(RUNTIME, packages=PACKAGES)'))
    source[2] = (source[2].replace('drivemm_baseline_run', 'drivemm_attention_run')
                 .replace("CACHE_DATASET = ''", "CACHE_DATASET = 'huyhuy12334/cache-drivemm-test/versions/1'"))
    source[5] = source[5].replace('batch_size=BATCH_SIZE)', 'batch_size=BATCH_SIZE, attention=True)')
    source[9] += REPORT
    for i, (cell, code) in enumerate(zip(cells, source)):
        if i:
            ast.parse(code)
        cell['id'] = f'drivemm-attention-{i}'
        cell['source'] = code.splitlines(keepends=True)
    return book


if __name__ == '__main__':
    (ROOT / 'notebooks' / NOTEBOOK).write_text(json.dumps(make_notebook(), ensure_ascii=False, indent=1) + '\n',
                                              encoding='utf-8')
