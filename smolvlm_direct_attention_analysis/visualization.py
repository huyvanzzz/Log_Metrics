"""CPU-only summary of full-test last-prompt attention at a selected layer index."""
import json
from pathlib import Path
import zipfile

import numpy as np

from smolvlm_attention.sample_store import open_prompt_attention, atomic_json, digest

CAMERAS = ('Front', 'Front-Left', 'Front-Right', 'Back', 'Back-Left', 'Back-Right')
QUERY_POLICY = 'last_valid_prompt_position_softmax_over_all_valid_keys_v1'
# Public pinned-revision LFS metadata (no weights or network needed at runtime):
# https://huggingface.co/api/models/huyvanzzz/smolvlm256M_base/revision/f9d4e9a4d704078f9e7f39f061d13602cf251c78?blobs=true
CHECKPOINT_SHA256 = '9a5d487676762d2649a755fa0d969f4313a3f36e4eabf267045e7fe5b681f348'
_QUERY = 'last valid native prompt token including assistant suffix'
_NORMALIZATION = 'softmax over all valid prompt keys including self, then select image keys'
_REDUCTION = 'mean heads only; retain every sample and layer'
DEFAULT_LAYER_INDEX = 23


def _method_name(layer_index):
    return f'direct_prompt_attention_index{layer_index}_full_test_mean_v1'


def _figure_names(layer_index):
    return (
        f'token_attention_index{layer_index}',
        f'camera_heatmaps_index{layer_index}',
        f'mean_histogram_index{layer_index}',
    )


def _check_output(output, export, source_manifest_sha256, layer_index):
    """Allow redraw of the same measurement, never overwrite another analysis."""
    method = _method_name(layer_index)
    figure_names = _figure_names(layer_index)
    metadata_path = output/'metadata.json'
    if metadata_path.exists():
        try:
            previous = json.loads(metadata_path.read_text(encoding='utf-8'))
        except (ValueError, OSError) as exc:
            raise ValueError('Orphan analysis output has invalid metadata; choose a new output') from exc
        if (not isinstance(previous, dict) or previous.get('method') != method
                or previous.get('score_layer_index') != layer_index
                or previous.get('score_layer_number') != layer_index + 1
                or previous.get('source_fingerprint') != export.metadata['fingerprint']
                or previous.get('source_manifest_sha256') != source_manifest_sha256):
            raise ValueError('Analysis output is incompatible with a different input; choose a new output')
    else:
        reserved = ('mean.npy', 'mean.json', f'direct_attention_index{layer_index}.zip',
                    *(f'{name}.{ext}' for name in figure_names for ext in ('png','pdf')))
        if any((output/name).exists() for name in reserved):
            raise ValueError('Orphan analysis artifacts without valid metadata; choose a new output')


def _validate(export, count):
    m = export.metadata
    identity = m['identity']
    if (export.attention.shape != (count, 30, 384)
            or m.get('axes') != ['sample', 'layer', 'visual_token']
            or m.get('dtype') != '<f4' or m.get('grid') != [8, 8]
            or m.get('tokens_per_camera') != 64
            or m.get('layer_ids', list(range(30))) != list(range(30))
            or m.get('camera_order') != list(CAMERAS)
            or m.get('query') != _QUERY or m.get('normalization') != _NORMALIZATION
            or m.get('reduction') != _REDUCTION
            or identity.get('model') != 'huyvanzzz/smolvlm256M_base'
            or identity.get('revision') != 'f9d4e9a4d704078f9e7f39f061d13602cf251c78'
            or identity.get('camera_order') != list(CAMERAS)
            or identity.get('policy') != QUERY_POLICY
            or identity.get('reduction') != 'mean_heads_only_per_sample_v1'
            or identity.get('precision') != 'float32_no_tf32'
            or identity.get('checkpoint_sha256') != CHECKPOINT_SHA256):
        raise ValueError('Expected pinned base FP32 direct full-test prompt-attention export [sample,30,384]')


def _figures(mean, output, layer_index=DEFAULT_LAYER_INDEX):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm
    from smolvlm_attention.plotting import _STYLE
    positive = mean[mean > 0]
    vmax = float(positive.max()) if positive.size else 1.
    vmin = float(positive.min()) if positive.size else 1e-6
    if vmin >= vmax: vmin = vmax / 10
    norm = LogNorm(vmin=vmin, vmax=vmax)
    files = []
    token_fig, heatmap_fig, hist_fig = _figure_names(layer_index)
    title = f'Index {layer_index} (layer {layer_index + 1}): last native-prompt query; mean heads and all test questions'
    def save(fig, name):
        try:
            for ext in ('png', 'pdf'):
                path = output / f'{name}.{ext}'
                fig.savefig(path, dpi=180, facecolor='white')
                files.append(path)
        finally:
            plt.close(fig)
    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(15, 5), layout='constrained')
        ax.bar(np.arange(384), mean, width=1, linewidth=0,
               color=plt.colormaps['viridis'](norm(np.ma.masked_equal(mean, 0))))
        for boundary in range(64, 384, 64):
            ax.axvline(boundary-.5, color='gray', linewidth=.8)
        ax.set(xlabel='Original visual-token index', ylabel='Mean attention (raw probability)',
               xlim=(-.5,383.5), title=title)
        secondary = ax.secondary_xaxis('top')
        secondary.set_xticks(np.arange(6)*64+31.5, CAMERAS, fontsize=9)
        save(fig, token_fig)

        fig, axes = plt.subplots(1, 6, figsize=(16, 4), layout='constrained')
        cmap = plt.colormaps['viridis'].with_extremes(bad='lightgray')
        for camera, (ax, name) in enumerate(zip(axes, CAMERAS)):
            image = ax.imshow(np.ma.masked_equal(mean[camera*64:(camera+1)*64].reshape(8,8),0),
                origin='upper', interpolation='none', cmap=cmap, norm=norm)
            ax.set_title(name, fontsize=10)
            ax.set_xticks([0,7]); ax.set_yticks([0,7])
        fig.suptitle(title)
        fig.colorbar(image, ax=list(axes), shrink=.7, label='Mean attention (log color; zero = gray)')
        save(fig, heatmap_fig)

        fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
        counts, _, _ = ax.hist(mean, bins=40, color=plt.colormaps['viridis'](.6))
        if int(counts.sum()) != 384: raise ValueError('Histogram must contain all 384 means')
        ax.set(xlabel='Mean attention per visual token (raw probability)', ylabel='Visual-token count',
               title=title+'\nHistogram of 384 aggregated means')
        save(fig, hist_fig)
    return files


def visualize_export(attention_input, output, expected_count=16817, chunk_size=256, layer_index=DEFAULT_LAYER_INDEX):
    """Validate an existing direct export and summarize a layer index without inference."""
    if type(expected_count) is not int or expected_count < 1 or type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('Counts and chunk size must be positive integers')
    if type(layer_index) is not int or not 0 <= layer_index < 30:
        raise ValueError('layer_index must be an integer in [0, 29]')
    source, output = Path(attention_input).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Analysis output must be separate from the input export')
    export = open_prompt_attention(source)
    _validate(export, expected_count)
    source_manifest_sha256 = digest(source/'manifest.json')
    _check_output(output, export, source_manifest_sha256, layer_index)
    total = np.zeros(384, dtype=np.float64)
    from tqdm.auto import tqdm
    for start in tqdm(range(0, expected_count, chunk_size), desc=f'Mean direct attention index {layer_index}', unit='chunk'):
        block = export.attention[start:start+chunk_size, layer_index, :]
        if (not np.isfinite(block).all() or np.any(block < 0)
                or np.any(block.sum(axis=1,dtype=np.float64) > 1+1e-6)):
            raise ValueError('Invalid visual attention probabilities')
        total += block.sum(axis=0, dtype=np.float64)
    mean = total / expected_count
    output.mkdir(parents=True, exist_ok=True)
    mean_path = output/'mean.npy'
    np.save(mean_path, mean, allow_pickle=False)
    atomic_json(output/'mean.json',dict(values=mean.tolist(), count=expected_count))
    figures = _figures(mean, output, layer_index=layer_index)
    metadata = dict(version=1, method=_method_name(layer_index),
        score_layer_index=layer_index, score_layer_number=layer_index + 1, count=expected_count,
        sample_weighting='equal per question, not deduplicated by image group',
        query=export.metadata['query'], reduction=export.metadata['reduction'],
        normalization=export.metadata['normalization'], aggregation_dtype='float64',
        camera_order=list(CAMERAS), grid=[8,8], histogram_entries=384,
        heatmap=dict(origin='upper',interpolation='none',normalization='shared log color only; raw values unchanged'),
        identity=export.metadata['identity'], source_fingerprint=export.metadata['fingerprint'],
        source_manifest_sha256=source_manifest_sha256,
        sha256={p.name:digest(p) for p in [mean_path,output/'mean.json',*figures]})
    metadata_path = atomic_json(output/'metadata.json', metadata)
    archive_path = output/f'direct_attention_index{layer_index}.zip'
    with zipfile.ZipFile(archive_path,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in [mean_path,output/'mean.json',metadata_path,*figures]:
            archive.write(path,path.name)
    return dict(mean=mean_path,metadata=metadata_path,figures=figures,archive=archive_path)
