"""Task-balanced, scene-diverse 500-QA sampling and fixed manifest I/O for MAPLM v1.5."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import re
from typing import Sequence

from maplm_drivemm.data import ANNOTATION_SHA256, DATASET, QUESTION_TYPES, REVISION, VIEWS, resolve_file
from maplm_drivemm.prompt_study import IMAGE_ORDER, build_question

from . import OPT_SAMPLES, OPT_SAMPLES_PER_TASK, RANDOM_SEED, TASK_ORDER

_SCENE_KEYS = ('scene_id', 'scene', 'scene_token', 'clip_id', 'sequence_id')


@dataclass(frozen=True)
class QASample:
    eval_id: int
    sample_id: str
    frame_id: str
    scene_id: str
    images: tuple[str, ...]  # Ordered in P1 IMAGE_ORDER
    question_type: str
    question: str
    options: tuple[str, ...]
    answer: int
    prompt: str
    question_template: str
    answer_class: str


def normalize_template(question_text: str) -> str:
    """Normalize question text into a canonical template key."""
    text = ' '.join(question_text.strip().lower().split())
    return re.sub(r'\s+', ' ', text)


def _extract_scene_id(row: dict) -> tuple[str, str]:
    for key in _SCENE_KEYS:
        val = row.get(key)
        if val is not None and str(val).strip():
            return str(val).strip(), key
    return str(row['frame_id']), 'frame_id'


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def load_raw_qa_pool(
    annotation_path: Path,
    split: str,
    *,
    verify_known_sha: bool = True,
) -> tuple[list[QASample], dict]:
    """Parse a MAPLM v1.5 annotation JSON (train, val, or test) into P1-ordered QASample records."""
    from maplm_drivemm.prompt_study import PREFIX

    annotation_path = Path(annotation_path)
    file_sha = _sha256_file(annotation_path)
    if verify_known_sha and split in ANNOTATION_SHA256 and file_sha != ANNOTATION_SHA256[split]:
        raise ValueError(f'The {split} annotation does not match MAPLM v1.5 revision {REVISION}')

    rows = json.loads(annotation_path.read_text(encoding='utf-8-sig'))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f'Expected non-empty list in {annotation_path}')

    samples: list[QASample] = []
    seen_frames = set()
    scene_sources = Counter()

    for row in rows:
        frame_id = row['frame_id']
        if not isinstance(frame_id, str) or frame_id in seen_frames:
            raise ValueError(f'Invalid or repeated frame_id: {frame_id!r}')
        seen_frames.add(frame_id)
        scene_id, scene_src = _extract_scene_id(row)
        scene_sources[scene_src] += 1

        image_by_name = {}
        for raw_path in row['images']:
            name = PurePosixPath(raw_path).name
            image_by_name[name] = raw_path
        if set(image_by_name) != set(VIEWS):
            raise ValueError(f'{frame_id}: expected the four MAPLM views {sorted(VIEWS)}, got {sorted(image_by_name)}')
        ordered_images = tuple(image_by_name[name] for name in IMAGE_ORDER)

        seen_kinds = set()
        for item in row['conversations']:
            kind = item['question_type']
            if kind not in QUESTION_TYPES or kind in seen_kinds:
                continue
            seen_kinds.add(kind)
            q_text = str(item['question']).strip()
            options = tuple(str(v).strip() for v in item['options'])
            answer = int(item['answer'])
            if not (0 <= answer < len(options)):
                raise ValueError(f'{frame_id}/{kind}: answer index {answer} out of range')
            prompt = PREFIX + build_question(q_text, options, kind, 'P1')
            samples.append(
                QASample(
                    eval_id=len(samples),
                    sample_id=f'{frame_id}/{kind}',
                    frame_id=frame_id,
                    scene_id=scene_id,
                    images=ordered_images,
                    question_type=kind,
                    question=q_text,
                    options=options,
                    answer=answer,
                    prompt=prompt,
                    question_template=normalize_template(q_text),
                    answer_class=options[answer].lower(),
                )
            )

    meta = {
        'dataset': DATASET,
        'revision': REVISION,
        'split': split,
        'annotation_sha256': file_sha,
        'total_frames_in_split': len(seen_frames),
        'total_qa_in_split': len(samples),
        'scene_sources': dict(scene_sources),
    }
    return samples, meta


def sample_balanced_diverse_qa(
    pool: Sequence[QASample],
    *,
    per_task: int = OPT_SAMPLES_PER_TASK,
    tasks: Sequence[str] = TASK_ORDER,
    seed: int = RANDOM_SEED,
) -> list[QASample]:
    """Select task-balanced QA samples maximizing unique scenes, then frames, templates, and answer classes.

    Algorithm:
    1. Deterministically shuffle each task's candidate pool with `random.Random(seed)`.
    2. Round-robin across tasks (`LAN`, `SCN`, `QLT`, `INT`) for `per_task` rounds.
    3. At each pick for task `t`, choose the remaining candidate minimizing:
       (global_scene_count, global_frame_count, task_scene_count, task_template_count, task_answer_count, rand_order)
    """
    rng = random.Random(seed)
    by_task: dict[str, list[tuple[int, QASample]]] = {task: [] for task in tasks}
    for sample in pool:
        if sample.question_type in by_task:
            by_task[sample.question_type].append((0, sample))

    for task in tasks:
        if len(by_task[task]) < per_task:
            raise ValueError(
                f'Task {task} has only {len(by_task[task])} QA candidates, need {per_task}'
            )
        items = [sample for _, sample in by_task[task]]
        rng.shuffle(items)
        by_task[task] = list(enumerate(items))

    global_scene = Counter()
    global_frame = Counter()
    task_scene: dict[str, Counter] = defaultdict(Counter)
    task_template: dict[str, Counter] = defaultdict(Counter)
    task_answer: dict[str, Counter] = defaultdict(Counter)

    selected: list[QASample] = []
    for _round in range(per_task):
        for task in tasks:
            candidates = by_task[task]
            best_pos = min(
                range(len(candidates)),
                key=lambda idx: (
                    global_scene[candidates[idx][1].scene_id],
                    global_frame[candidates[idx][1].frame_id],
                    task_scene[task][candidates[idx][1].scene_id],
                    task_template[task][candidates[idx][1].question_template],
                    task_answer[task][candidates[idx][1].answer_class],
                    candidates[idx][0],
                ),
            )
            _, chosen = candidates.pop(best_pos)
            global_scene[chosen.scene_id] += 1
            global_frame[chosen.frame_id] += 1
            task_scene[task][chosen.scene_id] += 1
            task_template[task][chosen.question_template] += 1
            task_answer[task][chosen.answer_class] += 1
            selected.append(chosen)

    # Re-index eval_id sequentially 0..len(selected)-1, grouping by frame_id for efficient shared encoding
    # while preserving deterministic ordering.
    selected.sort(key=lambda s: (s.frame_id, TASK_ORDER.index(s.question_type)))
    return [
        QASample(
            eval_id=idx,
            sample_id=s.sample_id,
            frame_id=s.frame_id,
            scene_id=s.scene_id,
            images=s.images,
            question_type=s.question_type,
            question=s.question,
            options=s.options,
            answer=s.answer,
            prompt=s.prompt,
            question_template=s.question_template,
            answer_class=s.answer_class,
        )
        for idx, s in enumerate(selected)
    ]


def summarize_manifest(samples: Sequence[QASample]) -> dict:
    per_task = Counter(s.question_type for s in samples)
    templates_by_task = {
        task: len({s.question_template for s in samples if s.question_type == task})
        for task in TASK_ORDER
    }
    answers_by_task = {
        task: dict(Counter(s.answer_class for s in samples if s.question_type == task))
        for task in TASK_ORDER
    }
    return {
        'total_qa': len(samples),
        'per_task_counts': {task: per_task[task] for task in TASK_ORDER},
        'unique_scenes': len({s.scene_id for s in samples}),
        'unique_frames': len({s.frame_id for s in samples}),
        'unique_templates_by_task': templates_by_task,
        'answer_distribution_by_task': answers_by_task,
    }


def save_manifest(path: Path, samples: Sequence[QASample], metadata: dict) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(s) for s in samples]
    summary = summarize_manifest(samples)
    payload = {
        'schema': 'maplm-prune2drive-manifest-v1',
        'metadata': dict(metadata),
        'summary': summary,
        'samples': rows,
    }
    payload['manifest_sha256'] = _canonical_sha256(rows)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)
    return payload


def load_manifest(path: Path) -> tuple[list[QASample], dict]:
    path = Path(path)
    payload = json.loads(path.read_text(encoding='utf-8'))
    rows = payload['samples']
    expected = payload.get('manifest_sha256')
    if expected is not None and _canonical_sha256(rows) != expected:
        raise ValueError(f'Manifest checksum mismatch in {path}')
    samples = [
        QASample(
            eval_id=int(r['eval_id']),
            sample_id=str(r['sample_id']),
            frame_id=str(r['frame_id']),
            scene_id=str(r['scene_id']),
            images=tuple(r['images']),
            question_type=str(r['question_type']),
            question=str(r['question']),
            options=tuple(r['options']),
            answer=int(r['answer']),
            prompt=str(r['prompt']),
            question_template=str(r['question_template']),
            answer_class=str(r['answer_class']),
        )
        for r in rows
    ]
    return samples, payload


def create_opt_manifest(
    output_path: Path,
    *,
    dataset_dir: Path | None = None,
    split: str = 'train',
    per_task: int = OPT_SAMPLES_PER_TASK,
    seed: int = RANDOM_SEED,
) -> dict:
    """Resolve MAPLM train annotation, sample 500 diverse task-balanced QAs, and save manifest."""
    annotation = resolve_file(f'data/{split}/{split}.json', dataset_dir)
    pool, meta = load_raw_qa_pool(annotation, split, verify_known_sha=(split in ANNOTATION_SHA256))
    selected = sample_balanced_diverse_qa(pool, per_task=per_task, tasks=TASK_ORDER, seed=seed)
    if len(selected) != per_task * len(TASK_ORDER):
        raise ValueError(f'Expected {per_task * len(TASK_ORDER)} QAs, got {len(selected)}')
    meta.update(seed=seed, per_task=per_task, opt_samples=OPT_SAMPLES)
    return save_manifest(output_path, selected, meta)
