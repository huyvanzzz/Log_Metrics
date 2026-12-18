"""Pinned sources: DriveMM checkpoint files, the official code the vision path is vendored from, and the test questions."""
import hashlib
import json
from pathlib import Path

from internvl_benchmark.cache import CAMERAS, _paths, frame_key
from internvl_benchmark.config import PREPARED_ID, PREPARED_REVISION, PREPARED_SHA256

MODEL_ID = 'DriveMM/DriveMM'
MODEL_REVISION = '9a1dee6854e5bf4384f37cd77a8806d340bb0940'
VISION_SHARD = 'model-00004-of-00004.safetensors'
# sha256 of the files at MODEL_REVISION (config/index from the files, the shard from its Git LFS oid).
MODEL_FILES = {
    'config.json': '50f3fba933bdfc417d38bba5a296504e677415df5fcaeb148381116be716cf93',
    'model.safetensors.index.json': '89b9311570f31c6c7fd2811bd9003d08a691923bced109a5666968c31752717f',
    VISION_SHARD: 'd38b5db526ba0636bc644307a96c08e4cf86a9fe1b3d0e21f1c438a77f68c4ea',
}
# Config values the vision path below relies on; anything else means the code path is not the one that was verified.
EXPECTED_CONFIG = {
    'mm_vision_tower': 'google/siglip-so400m-patch14-384',
    'mm_vision_select_layer': -2,
    'mm_vision_select_feature': 'patch',
    'mm_projector_type': 'mlp2x_gelu',
    'mm_hidden_size': 1152,
    'hidden_size': 4096,
    'image_aspect_ratio': 'square',
    'mm_patch_merge_type': 'spatial_unpad',
    'mm_newline_position': 'one_token',
}

OFFICIAL_REPOSITORY = 'https://github.com/zhijian11/RoboTron-Drive'
OFFICIAL_COMMIT = 'd384f4363f1a882c8e92e96eb60268c84f879eac'
# drivemm_cache/vendor/<name> is a byte-exact copy of <path> at OFFICIAL_COMMIT.
VENDORED = {
    'siglip_encoder.py': ('llava/model/multimodal_encoder/siglip_encoder.py',
                          '09b0e16ed6f0281d86f39fb2ad1c938cb684d8df5272f8b952c3f9e41156cfc3'),
    'builder.py': ('llava/model/multimodal_projector/builder.py',
                   'b0e019aa3f2031b028d6d35b71ef40e16b4b9566c26ad5947dceba1d53777964'),
    'pooler_projector.py': ('llava/model/multimodal_projector/pooler_projector.py',
                            '5d9ed31673b3a3ac157f5ebcc5695503ed3e01c44214a42db80a96f8184235ee'),
}

TEST_FRAMES = 189
TEST_QUESTIONS = 16817
# Prepared-data camera key -> nuScenes channel; the order is CAMERAS, the order DriveMM's prompt names the six views in.
CHANNELS = dict(zip(CAMERAS, ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resolve_model_files(model_input=''):
    """Paths of the three checkpoint files the cache needs, from a local folder or the pinned HF revision; hashes checked."""
    files = {}
    if model_input:
        root = Path(model_input)
        for name in MODEL_FILES:
            found = [root / name] if (root / name).is_file() else list(root.rglob(name))
            if len(found) != 1:
                raise FileNotFoundError(f'Expected exactly one {name} under {root}, found {len(found)}')
            files[name] = found[0]
    else:
        from huggingface_hub import hf_hub_download
        for name in MODEL_FILES:
            files[name] = Path(hf_hub_download(MODEL_ID, name, revision=MODEL_REVISION))
    for name, path in files.items():
        if sha256(path) != MODEL_FILES[name]:
            raise ValueError(f'{name} does not match DriveMM/DriveMM@{MODEL_REVISION}')
    config = json.loads(files['config.json'].read_text(encoding='utf-8'))
    wrong = {k: config.get(k) for k, v in EXPECTED_CONFIG.items() if config.get(k) != v}
    if wrong:
        raise ValueError(f'Unexpected DriveMM config values: {wrong}')
    return files


def resolve_prepared(prepared_input=''):
    if prepared_input:
        path = Path(prepared_input)
        if path.is_dir():
            found = list(path.rglob('test.jsonl'))
            if len(found) != 1:
                raise FileNotFoundError(f'Expected one test.jsonl under {path}')
            path = found[0]
    else:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(PREPARED_ID, 'test.jsonl', repo_type='dataset', revision=PREPARED_REVISION))
    if sha256(path) != PREPARED_SHA256:
        raise ValueError('Prepared test.jsonl does not match the pinned sha256')
    return path


def read_frames(prepared_file, expected_frames=TEST_FRAMES, expected_questions=TEST_QUESTIONS):
    """Unique six-camera frames in first-seen order, each a list of 6 paths in CAMERAS order."""
    frames, seen, questions = [], set(), 0
    with Path(prepared_file).open(encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            questions += 1
            paths = json.loads(line)['camera_paths']
            if set(paths) != set(CAMERAS):
                raise ValueError(f'Unexpected camera keys: {sorted(paths)}')
            for key, channel in CHANNELS.items():
                if f'__{channel}__' not in Path(paths[key]).name:
                    raise ValueError(f'Camera {key} path does not name {channel}: {paths[key]}')
            key = frame_key(paths)
            if key not in seen:
                seen.add(key)
                frames.append(_paths(paths))
    if expected_frames is not None and len(frames) != expected_frames:
        raise ValueError(f'Expected {expected_frames} frames, found {len(frames)}')
    if expected_questions is not None and questions != expected_questions:
        raise ValueError(f'Expected {expected_questions} questions, found {questions}')
    return frames
