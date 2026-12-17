"""DriveLM Official Val (`v1_1_val_nus_q_only.json`) parser and native tokenizer."""
import json
import os
from pathlib import Path
import re

from tqdm.auto import tqdm

CONFIG_NAMES = ('Full_1536', 'L15_priortr_s_base', 'L15_priortr_s_plus_bias102')
IMG_TOKEN_ID = 92546
IMG_END_TOKEN_ID = 92545
LAYERS = 24
VISUAL = 1536
CAMERAS = ('Front', 'Front-Left', 'Front-Right', 'Back', 'Back-Left', 'Back-Right')
CAM_KEY_MAP = {
    'CAM_FRONT': 'Front',
    'CAM_FRONT_LEFT': 'Front-Left',
    'CAM_FRONT_RIGHT': 'Front-Right',
    'CAM_BACK': 'Back',
    'CAM_BACK_LEFT': 'Back-Left',
    'CAM_BACK_RIGHT': 'Back-Right',
}
QA_CATEGORIES = ('perception', 'prediction', 'planning', 'behavior')
_VAL_JSON_NAME = 'v1_1_val_nus_q_only.json'
_LEADING_IMAGE_RE = re.compile(r'^(?:<image>\r?\n?)+')
_IMAGE_SUFFIXES = frozenset({'.jpg', '.jpeg', '.png', '.webp'})
_STRIP_PREFIXES = ('data', 'nuscenes', 'val_data', 'samples')


def find_val_json(val_dataset_input: str) -> Path:
    """Locate `v1_1_val_nus_q_only.json` under `val_dataset_input`."""
    if not val_dataset_input or not str(val_dataset_input).strip():
        raise FileNotFoundError('val_dataset_input is empty; provide path to DriveLM val dataset')
    root = Path(val_dataset_input)
    if not root.exists():
        raise FileNotFoundError(f'DriveLM val dataset path does not exist: {root}')
    if root.is_file():
        return root.resolve()
    direct = root / _VAL_JSON_NAME
    if direct.is_file():
        return direct.resolve()
    matches = sorted(root.rglob(_VAL_JSON_NAME), key=lambda p: (len(p.parts), str(p)))
    if matches:
        return matches[0].resolve()
    raise FileNotFoundError(f'Could not find {_VAL_JSON_NAME} under {root}')


def _build_filename_index(image_root: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    root = Path(image_root)
    if not root.exists():
        return index
    for dirpath, _, filenames in os.walk(root):
        base = Path(dirpath)
        for name in filenames:
            if Path(name).suffix.lower() in _IMAGE_SUFFIXES:
                index.setdefault(name, []).append(base / name)
    for matches in index.values():
        matches.sort()
    return index


def _candidate_rel_paths(norm_path: str) -> list[Path]:
    clean = norm_path.strip().replace('\\', '/')
    while clean.startswith('../') or clean.startswith('./') or clean.startswith('/'):
        if clean.startswith('../'):
            clean = clean[3:]
        elif clean.startswith('./'):
            clean = clean[2:]
        else:
            clean = clean[1:]
    if not clean:
        return []
    parts = [p for p in clean.split('/') if p and p != '.']
    if not parts:
        return []

    seen: set[tuple[str, ...]] = set()
    candidates: list[Path] = []

    def _add(seq: list[str]) -> None:
        if not seq:
            return
        key = tuple(seq)
        if key not in seen:
            seen.add(key)
            candidates.append(Path(*seq))

    _add(parts)
    # Progressive stripping of leading dataset wrapper directories.
    cur = list(parts)
    while len(cur) > 1 and cur[0].lower() in _STRIP_PREFIXES:
        cur = cur[1:]
        _add(cur)

    # Suffixes anchored at known directory markers anywhere in the path.
    for idx, part in enumerate(parts):
        if part.lower() in _STRIP_PREFIXES:
            _add(parts[idx:])
            if idx + 1 < len(parts):
                _add(parts[idx + 1:])

    # Common prefixes prepended onto stripped suffix.
    base_suffix = cur
    for prefix in (
        ('samples',),
        ('nuscenes',),
        ('val_data',),
        ('nuscenes', 'samples'),
        ('val_data', 'samples'),
        ('val_data', 'nuscenes', 'samples'),
    ):
        if tuple(base_suffix[:len(prefix)]) != prefix:
            _add(list(prefix) + base_suffix)

    return candidates


def _resolve_image_path(
    raw_path: str,
    image_root: Path,
    filename_index: dict[str, list[Path]],
) -> Path:
    """Resolve a DriveLM relative image path under `image_root` with unique filename fallback."""
    if not raw_path or not str(raw_path).strip():
        raise FileNotFoundError(f'Empty image path under {image_root}')
    raw_str = str(raw_path).strip()
    norm = raw_str.replace('\\', '/')

    direct = Path(raw_str)
    if direct.is_absolute() and direct.is_file():
        return direct.resolve()

    root = Path(image_root)
    for rel in _candidate_rel_paths(norm):
        candidate = root / rel
        if candidate.is_file():
            return candidate.resolve()

    filename = Path(norm).name
    matches = filename_index.get(filename, [])
    if len(matches) == 1 and matches[0].is_file():
        return matches[0].resolve()
    if len(matches) > 1:
        parent_hint = Path(norm).parent.name.lower()
        filtered = [m for m in matches if m.parent.name.lower() == parent_hint and m.is_file()]
        if len(filtered) == 1:
            return filtered[0].resolve()
        raise FileNotFoundError(
            f'Ambiguous image filename {filename!r} for raw path {raw_path!r} under {root}: '
            f'{len(matches)} matches'
        )
    raise FileNotFoundError(f'Image not found for raw path {raw_path!r} under {root}')


def _strip_leading_image_tag(raw_question: str) -> str:
    return _LEADING_IMAGE_RE.sub('', raw_question)


def _extract_canonical_raw_paths(image_paths_obj) -> dict[str, str]:
    if isinstance(image_paths_obj, dict):
        mapped: dict[str, str] = {}
        for key, value in image_paths_obj.items():
            if key in CAM_KEY_MAP:
                mapped[CAM_KEY_MAP[key]] = str(value)
            elif key in CAMERAS:
                mapped[key] = str(value)
        missing = [cam for cam in CAMERAS if cam not in mapped]
        if missing:
            raise ValueError(f'Missing required camera paths: {missing}')
        return {cam: mapped[cam] for cam in CAMERAS}
    if isinstance(image_paths_obj, (list, tuple)):
        if len(image_paths_obj) != len(CAMERAS):
            raise ValueError(f'Expected {len(CAMERAS)} camera paths, got {len(image_paths_obj)}')
        return {cam: str(path) for cam, path in zip(CAMERAS, image_paths_obj)}
    raise ValueError(f'Unsupported image_paths container: {type(image_paths_obj).__name__}')


def parse_val_questions(
    val_json_path: Path,
    image_root: Path,
) -> tuple[list[dict], list[list[str]]]:
    """Parse official DriveLM nested dict or flat list JSON into canonical rows and unique frames."""
    val_json_path = Path(val_json_path)
    image_root = Path(image_root)
    payload = json.loads(val_json_path.read_text(encoding='utf-8'))

    filename_index: dict[str, list[Path]] | None = None

    def resolve_cached(raw_p: str) -> str:
        nonlocal filename_index
        try:
            return str(_resolve_image_path(raw_p, image_root, filename_index or {}))
        except FileNotFoundError:
            if filename_index is None:
                filename_index = _build_filename_index(image_root)
                return str(_resolve_image_path(raw_p, image_root, filename_index))
            raise

    rows: list[dict] = []
    frame_to_index: dict[tuple[str, ...], int] = {}
    unique_frame_abs_paths: list[list[str]] = []
    seen_ids: set[str] = set()

    def register_frame(raw_cam_map: dict[str, str]) -> tuple[int, dict[str, str]]:
        resolved_map = {cam: resolve_cached(raw_cam_map[cam]) for cam in CAMERAS}
        frame_tuple = tuple(resolved_map[cam] for cam in CAMERAS)
        if frame_tuple not in frame_to_index:
            frame_to_index[frame_tuple] = len(unique_frame_abs_paths)
            unique_frame_abs_paths.append(list(frame_tuple))
        return frame_to_index[frame_tuple], resolved_map

    if isinstance(payload, dict):
        # Official DriveLM nested schema (OpenDriveLab/DriveLM/challenge/evaluation.py:166-178)
        for scene_id, scene_obj in payload.items():
            key_frames = scene_obj.get('key_frames', {}) if isinstance(scene_obj, dict) else {}
            for frame_id, frame_obj in key_frames.items():
                raw_cam_map = _extract_canonical_raw_paths(frame_obj['image_paths'])
                feature_index, resolved_map = register_frame(raw_cam_map)
                qa_block = frame_obj.get('QA', {})
                qa_items: list[tuple[str, dict]] = []
                for cat in QA_CATEGORIES:
                    for qa in qa_block.get(cat, []) or []:
                        qa_items.append((cat, qa))
                for i, (cat, qa) in enumerate(qa_items):
                    sample_id = f'{scene_id}_{frame_id}_{i}'
                    if sample_id in seen_ids:
                        raise ValueError(f'Duplicate sample id: {sample_id}')
                    seen_ids.add(sample_id)
                    raw_q = qa['Q'] if 'Q' in qa else qa['question']
                    raw_q = str(raw_q)
                    rows.append({
                        'row_index': len(rows),
                        'id': sample_id,
                        'scene_id': str(scene_id),
                        'frame_id': str(frame_id),
                        'category': cat,
                        'raw_question': raw_q,
                        'question': _strip_leading_image_tag(raw_q),
                        'feature_index': feature_index,
                        'camera_paths': resolved_map,
                    })
    elif isinstance(payload, list):
        # Flat list fallback: [{"id", "question", "image_paths"|"image"}]
        for idx, item in enumerate(payload):
            sample_id = str(item.get('id', idx))
            if sample_id in seen_ids:
                raise ValueError(f'Duplicate sample id: {sample_id}')
            seen_ids.add(sample_id)
            raw_img = item.get('image_paths')
            if raw_img is None:
                raw_img = item.get('image')
            if raw_img is None:
                raw_img = item.get('images')
            raw_cam_map = _extract_canonical_raw_paths(raw_img)
            feature_index, resolved_map = register_frame(raw_cam_map)
            raw_q = item['question'] if 'question' in item else item['Q']
            raw_q = str(raw_q)
            rows.append({
                'row_index': len(rows),
                'id': sample_id,
                'raw_question': raw_q,
                'question': _strip_leading_image_tag(raw_q),
                'feature_index': feature_index,
                'camera_paths': resolved_map,
            })
    else:
        raise ValueError(f'Unsupported DriveLM val JSON root type: {type(payload).__name__}')

    if not rows:
        raise ValueError(f'No questions parsed from {val_json_path}')
    return rows, unique_frame_abs_paths


def tokenize_val_rows(
    rows: list[dict],
    model_dir: str,
    *,
    tokenizer=None,
    conv_factory=None,
) -> list[dict]:
    """Tokenize DriveLM val rows with native InternVL2.5 prompt template and validate positions."""
    from internvl_benchmark.inputs import conversation_factory, render_prompt

    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir),
            trust_remote_code=True,
            use_fast=False,
            local_files_only=True,
        )
    if tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>') != IMG_TOKEN_ID:
        raise ValueError('Tokenizer <IMG_CONTEXT> ID mismatch')
    if tokenizer.convert_tokens_to_ids('</img>') != IMG_END_TOKEN_ID:
        raise ValueError('Tokenizer </img> ID mismatch')

    factory = conv_factory or conversation_factory(model_dir)
    tokenized: list[dict] = []
    for row in tqdm(rows, desc='Tokenize DriveLM val prompts', unit='q', disable=len(rows) < 64):
        prompt = render_prompt(row['question'], factory)
        ids = tokenizer(prompt, add_special_tokens=True, truncation=False)['input_ids']
        image_positions = [j for j, tok in enumerate(ids) if tok == IMG_TOKEN_ID]
        if len(image_positions) != VISUAL:
            raise ValueError(
                f'Row {row["id"]}: expected {VISUAL} visual tokens, got {len(image_positions)}'
            )
        img_end = image_positions[-1] + 1
        if img_end >= len(ids) or ids[img_end] != IMG_END_TOKEN_ID:
            raise ValueError(
                f'Row {row["id"]}: expected </img> ({IMG_END_TOKEN_ID}) at index {img_end}'
            )
        prior_pos = img_end + 1
        if prior_pos >= len(ids):
            raise ValueError(
                f'Row {row["id"]}: prior_pos ({prior_pos}) out of bounds for length {len(ids)}'
            )
        tokenized.append(
            dict(
                row,
                input_ids=ids,
                image_positions=image_positions,
                img_end=img_end,
                prior_pos=prior_pos,
                prompt_length=len(ids),
            )
        )
    return tokenized
