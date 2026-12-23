"""Read the pinned MAPLM annotation and resolve its selected views."""
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath

from drivemm_cache.sources import sha256


DATASET = 'LLVM-AD/maplm_v1_5'
REVISION = '339f0ba5eb01e051fa866cf1928c4b3af358b62a'
QUESTION_TYPES = ('SCN', 'QLT', 'LAN', 'INT')
VIEWS = {
    'photo_forward.jpg': 'Front camera',
    'photo_lef_back.jpg': 'Rear-left camera',
    'photo_rig_back.jpg': 'Rear-right camera',
    'point_cloud_bev.jpg': 'LiDAR bird’s-eye view',
}
VIEW_MODES = {'front-bev': ('photo_forward.jpg', 'point_cloud_bev.jpg'), 'all': tuple(VIEWS)}
SPLIT_FRAMES = {'val': 1500, 'test': 1500}
ANNOTATION_SHA256 = {
    'test': '1365708e77a68e40013a77ac4fd9638a3346a7fd8b8341cd270523725bb8e5ea',
    'val': 'cacfbac2d4f59f0f66264c957149245354b9e931d7c0e286c2b7a26017e789d8',
}


@dataclass(frozen=True)
class Question:
    kind: str
    text: str
    options: tuple[str, ...]
    answer: int


@dataclass(frozen=True)
class Frame:
    id: str
    images: tuple[str, ...]
    questions: tuple[Question, ...]


def resolve_file(name, root=None):
    if root is None:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(DATASET, name, repo_type='dataset', revision=REVISION))
    path = root / name
    if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
        raise FileNotFoundError(f'Expected {name} under {root}')
    return path


def load_frames(annotation, split, mode, *, limit=None):
    if sha256(annotation) != ANNOTATION_SHA256[split]:
        raise ValueError(f'The {split} annotation does not match MAPLM v1.5 revision {REVISION}')
    rows = json.loads(Path(annotation).read_text(encoding='utf-8-sig'))
    if not isinstance(rows, list) or len(rows) != SPLIT_FRAMES[split]:
        raise ValueError(f'Expected {SPLIT_FRAMES[split]} frames in the MAPLM v1.5 {split} annotation')
    frames = []
    seen = set()
    for row in rows:
        frame_id = row['frame_id']
        if (not isinstance(frame_id, str) or not frame_id.startswith('FR') or not frame_id[2:].isdigit()
                or frame_id in seen):
            raise ValueError(f'Invalid or repeated MAPLM frame ID: {frame_id!r}')
        seen.add(frame_id)
        image_paths = {}
        for raw in row['images']:
            name = PurePosixPath(raw).name
            if name in image_paths or raw != f'data/{split}/images/{frame_id}/{name}':
                raise ValueError(f'{frame_id}: duplicate or unexpected image path {raw!r}')
            image_paths[name] = raw
        if set(image_paths) != set(VIEWS):
            raise ValueError(f'{frame_id}: expected the three camera images and LiDAR BEV')

        questions = {}
        for item in row['conversations']:
            kind = item['question_type']
            if kind not in QUESTION_TYPES:
                continue
            text, options, answer = item['question'], item['options'], item['answer']
            if kind in questions or not isinstance(text, str) or not text.strip():
                raise ValueError(f'{frame_id}: invalid or duplicate {kind} question')
            if not isinstance(options, list) or len(options) < 2 or any(
                type(value) not in (int, str) or not str(value).strip() for value in options
            ):
                raise ValueError(f'{frame_id}: invalid {kind} choices')
            if type(answer) is not int or not 0 <= answer < len(options):
                raise ValueError(f'{frame_id}: invalid {kind} answer index {answer!r}')
            questions[kind] = Question(kind, text.strip(), tuple(str(value).strip() for value in options), answer)
        if set(questions) != set(QUESTION_TYPES):
            raise ValueError(f'{frame_id}: expected one question each for {QUESTION_TYPES}')
        frames.append(Frame(frame_id, tuple(image_paths[name] for name in VIEW_MODES[mode]),
                            tuple(questions[kind] for kind in QUESTION_TYPES)))
    return frames[:limit]
