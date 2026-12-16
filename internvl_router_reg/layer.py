"""Layer-17 last-prompt-query attention as the only token ranking of the regression router.

The router labels (router/router_nll.json) were measured with the Top-K visual tokens ranked by the attention that the last
prompt query pays to the 1536 visual tokens at ONE decoder layer (index 17 of 0..23). The complete 24-layer export already holds
that vector, so the ranking is a slice of it: `attention.npy[:, 17, :]`. It is copied once into OUTPUT/prompt (FP32 [N,1536],
~100 MB, re-creatable, excluded from the ZIP) with the same receipt/checksum discipline as the other prepared artifacts."""
import os
from pathlib import Path
import tempfile
import numpy as np
from filelock import FileLock
from tqdm.auto import tqdm
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl

LAYER = 17                                     # index in the export's layer_ids (0..23)
SCHEMA = 'internvl-router-layer-prompt-v1'
LABEL_TARGET_SCHEMA = 'internvl-router-last-single-layer-v1'
QUERY = 'last_valid_native_prompt_or_generated_content_including_self'
SELECTION = 'layer17_last_query_stable_global_prefix_v1'
VISUAL_TOKENS = 1536
TEST_COUNT = 16817


def check_label_ranking(manifest):
    """The labels must have been measured with the same ranking this package benchmarks with."""
    policy = manifest.get('policy', {})
    if policy.get('target_layers') != [LAYER] or policy.get('target_schema') != LABEL_TARGET_SCHEMA:
        raise ValueError(f'router/manifest.json is not a layer-{LAYER} last-query label set '
                         f'(target_layers={policy.get("target_layers")}, target_schema={policy.get("target_schema")})')


def validate_scores(values):
    values = np.asarray(values)
    if (values.ndim != 2 or values.shape[1] != VISUAL_TOKENS or values.dtype != np.float32 or not np.isfinite(values).all()
            or (values < 0).any() or (values.sum(-1, dtype=np.float64) > 1 + 1e-5).any()):
        raise ValueError('Expected finite nonnegative FP32 [N,1536] visual attention probabilities')
    return values


def topk_indices(values, k):
    """Sorted positions of the K best tokens (stable descending score, ties to the source order); reference for tests."""
    values = validate_scores(values)
    return np.sort(np.argsort(-values, axis=1, kind='stable')[:, :k], axis=1).astype(np.uint16)


class LayerReader:
    """Verified view of OUTPUT/prompt. Same attributes the router code reads from a ranking source."""

    def __init__(self, path, *, layer=LAYER):
        self.path = Path(path).resolve()
        self.manifest = read_json(self.path / 'manifest.json')
        required = {'attention.npy', 'samples.jsonl', 'metadata.json', 'README.md'}
        if self.manifest.get('schema') != SCHEMA or not self.manifest.get('complete') or not required.issubset(self.manifest.get('files', {})):
            raise ValueError('Not a complete layer-17 prompt ranking')
        for name, checksum in self.manifest['files'].items():
            file = (self.path / name).resolve()
            if not file.is_relative_to(self.path) or digest(file, progress=name == 'attention.npy') != checksum:
                raise ValueError('Layer ranking checksum mismatch: ' + name)
        self.metadata = read_json(self.path / 'metadata.json')
        self.samples = read_jsonl(self.path / 'samples.jsonl')
        if identity(self.metadata) != self.manifest['fingerprint'] or self.metadata.get('layer') != layer or self.metadata.get('query') != QUERY:
            raise ValueError(f'Layer ranking policy/fingerprint mismatch (expected layer {layer})')
        self.array = np.load(self.path / 'attention.npy', mmap_mode='r', allow_pickle=False)
        if self.array.dtype != np.float32 or self.array.shape != (len(self.samples), VISUAL_TOKENS) or list(self.array.shape) != self.manifest['shape']:
            raise ValueError('Layer ranking geometry mismatch')
        self.index = {r['sample_id']: i for i, r in enumerate(self.samples)}
        if len(self.index) != len(self.samples) or any(r.get('row_index') != i or r.get('eval_id') != i for i, r in enumerate(self.samples)):
            raise ValueError('Layer ranking sample IDs/order invalid')
        if identity(self.samples) != self.metadata['measurement']['mapping']:
            raise ValueError('Layer ranking mapping differs from the source export')
        for start in tqdm(range(0, len(self.samples), 256), desc='Validate layer-17 ranking', unit='block'):
            validate_scores(self.array[start:start + 256])

    def lookup(self, sample_id):
        return self.array[self.index[sample_id]]


def prepare_layer_prompt(source_input, output, *, layer=LAYER, mode='auto', expected_count=TEST_COUNT):
    """Validate the complete 24-layer export once and store its layer-`layer` slice. Idempotent and resumable."""
    root = Path(output).resolve()
    if mode not in ('auto', 'measure', 'resume', 'report'):
        raise ValueError('Unknown RUN_MODE')
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / 'reduce.lock')):
        if (root / 'manifest.json').exists():
            if mode == 'measure':
                raise FileExistsError('Layer ranking already exists; use auto/resume or a new OUTPUT')
            reader = LayerReader(root, layer=layer)
            if source_input:
                from internvl_topk_benchmark.data import find_export
                source = read_json(find_export(source_input) / 'manifest.json')
                if source != reader.metadata['source_manifest']:
                    raise ValueError('Source attention differs from the completed layer ranking')
            return root
        if mode == 'report':
            raise ValueError('Report requires a complete layer ranking')
        from internvl_topk_benchmark.data import find_export, open_export
        with tqdm(total=1, desc='Validate source export and hashes', unit='export') as progress:
            source = open_export(find_export(source_input), expected_count=expected_count)
            progress.update(1)
        if layer not in source.metadata['layer_ids']:
            raise ValueError(f'Layer {layer} is not in the export')
        axis = source.metadata['layer_ids'].index(layer)
        policy = dict(source_manifest=source.manifest, layer=layer, layer_axis=axis, query=QUERY, reduction='single_layer_slice',
                      attention=source.metadata['measurement']['policy']['attention'])
        pending = root / 'reduction_identity.json'
        if pending.exists() and read_json(pending) != policy:
            raise ValueError('Partial layer ranking identity differs; choose new OUTPUT')
        atomic_json(pending, policy)
        fd, name = tempfile.mkstemp(dir=root, suffix='.npy')
        os.close(fd)
        out = None
        try:
            out = np.lib.format.open_memmap(name, mode='w+', dtype=np.float32, shape=(len(source.samples), VISUAL_TOKENS))
            for start in tqdm(range(0, len(out), 128), desc=f'Layer {layer} slice', unit='block'):
                out[start:start + 128] = validate_scores(np.ascontiguousarray(source.array[start:start + 128, axis, :]))
            out.flush()
            del out
            with open(name, 'r+b') as stream:
                os.fsync(stream.fileno())
            os.replace(name, root / 'attention.npy')
        finally:
            out = None                                          # release the mapping first: Windows cannot delete a mapped file
            Path(name).unlink(missing_ok=True)
        atomic_jsonl(root / 'samples.jsonl', source.samples)
        metadata = dict(schema=SCHEMA, **policy, measurement=source.metadata['measurement'], shape=[len(source.samples), VISUAL_TOKENS], dtype='float32')
        atomic_json(root / 'metadata.json', metadata)
        (root / 'README.md').write_text(f'Layer-{layer} (index in 0..23) mean-head last-native-prompt-query visual attention.\n'
                                        'FP32 [sample,1536], probabilities as exported (no renormalization). Camera order Front, Front-Left, '
                                        'Front-Right, Back, Back-Left, Back-Right; grid 16x16 per camera.\n'
                                        'Use numpy.load("attention.npy", mmap_mode="r", allow_pickle=False).\n', encoding='utf-8')
        files = {n: digest(root / n, progress=n == 'attention.npy') for n in ('attention.npy', 'samples.jsonl', 'metadata.json', 'README.md')}
        atomic_json(root / 'manifest.json', dict(schema=SCHEMA, complete=True, fingerprint=identity(metadata), shape=metadata['shape'], files=files))
        return root
