"""Pinned checkpoint, and what to download for each part."""
import json
from pathlib import Path

REPO = 'ayeshaishaq/DriveLMMo1'
REVISION = 'b3a76fe56fdebc858023e45b15dbbe9e007db983'
META_FILES = ['config.json', 'generation_config.json', 'model.safetensors.index.json', 'tokenizer.model', 'tokenizer_config.json',
              'special_tokens_map.json', 'added_tokens.json']
SHARD = 'model-{:05d}-of-00004.safetensors'
VISION_PREFIXES = ('vision_model.', 'mlp1.')


def download(local_dir, files=None, patterns=None):
    """Download `files` (exact names) or `patterns` of the pinned revision into `local_dir`. Returns the folder."""
    from huggingface_hub import snapshot_download
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(REPO, revision=REVISION, local_dir=str(local_dir), allow_patterns=list(files or []) + list(patterns or []))
    return local_dir


def download_meta(local_dir):
    return download(local_dir, files=META_FILES)


def vision_shards(local_dir):
    """Shard file names that hold vision_model.* / mlp1.* tensors, from the index (shards 1 and 4 for this revision)."""
    weight_map = json.loads((Path(local_dir) / 'model.safetensors.index.json').read_text(encoding='utf-8'))['weight_map']
    return sorted({name for key, name in weight_map.items() if key.startswith(VISION_PREFIXES)})


def download_vision(local_dir):
    download_meta(local_dir)
    return download(local_dir, files=vision_shards(local_dir))


def download_full(local_dir):
    return download(local_dir, files=META_FILES, patterns=['model-*.safetensors'])


def locate_cache(root):
    """The Part A cache folder inside a downloaded dataset: the single folder holding both manifest.json and features.f16."""
    found = sorted(p.parent for p in Path(root).rglob('manifest.json') if (p.parent / 'features.f16').exists())
    if len(found) != 1:
        raise ValueError(f'expected exactly one cache folder (manifest.json + features.f16) below {root}, found {len(found)}: {found[:3]}')
    return found[0]


CACHE_FOLDER = 'drivelmm_o1_cache_full'
CACHE_FILES = ('manifest.json', 'features.f16', 'done.json', 'resources.json')


def fetch_cache(handle, sha256=None, write_path=None, folder=CACHE_FOLDER):
    """Download the Part A cache (a Kaggle dataset, via kagglehub), verify its sha256 (and the pinned one when given), return (folder, manifest).

    File by file: the anonymous whole-dataset download answers 404 for this public dataset, single files work without credentials."""
    import kagglehub
    from .vision_cache.cache import FeatureStore
    paths = {}
    for name in CACHE_FILES:
        try:
            paths[name] = Path(kagglehub.dataset_download(handle, path=f'{folder}/{name}'))
        except Exception:
            if name in ('manifest.json', 'features.f16'):
                raise
    cache = locate_cache(paths['manifest.json'].parent)
    store = FeatureStore.open(cache, verify=True)
    if sha256 and store.manifest['sha256'] != sha256:
        raise ValueError(f'cache sha256 {store.manifest["sha256"]} is not the pinned {sha256}')
    if write_path:
        Path(write_path).write_text(str(cache), encoding='utf-8')
    return cache, store.manifest
