"""DriveLMM-o1 test split: MVPruner's annotation files (pinned by sha256), image lookup, sample selection."""
import json
import os
from pathlib import Path

from .files import sha256_file

DATA_DIR = Path(__file__).resolve().parent / 'data'
JSONL_NAME, META_NAME = 'DriveLMMo1_TEST.jsonl', 'DriveLMMo1_TEST.json'
SHA256 = {
    JSONL_NAME: 'f3b32a14c36424f6b7681afb094653aab4791d952f3238cd389feae8edf5fc12',
    META_NAME: '8e8a90e53a32319240ba1bf70d907059cd00718fd5b1e68d3e0c385211d2f794',
}
EXPECTED_SAMPLES, EXPECTED_FRAMES, EXPECTED_IMAGES, EXPECTED_MCQ = 4634, 539, 3234, 2391
MCQ_SUFFIXES = frozenset({2, 3, 4, 5, 8})  # same set as MVPruner evaluation_script.py MCQ_QUESTION_SUFFIXES
CAMERAS = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT')
IMAGE_SUFFIXES = frozenset({'.jpg', '.jpeg', '.png'})

# MVPruner drivelmm-o1/evaluation/inference.py:256-261, verbatim.
PROMPT_PREFIX = (
    'When answering the question based on the provided image, follow a structured and logical reasoning process. '
    'Organize your response using the format, ensuring each step builds upon the previous one and clearly explains '
    'how the image(s) contribute to the solution. Your answer should be structured as Reasoning Steps: '
    '(step by step reasoning) Final Answer: (final answer) \n Question: '
)


def load_samples(data_dir=DATA_DIR, verify_hash=True, full=True):
    """All 4634 samples in file order. Each: id, images (6 relative jpg paths), question, answer (jsonl gpt text),
    final_answer (GT of TEST.json), qtype (id suffix), is_mcq, frame (id without suffix)."""
    data_dir = Path(data_dir)
    if verify_hash:
        for name, expected in SHA256.items():
            actual = sha256_file(data_dir / name)
            if actual != expected:
                raise ValueError(f'{name} differs from the MVPruner release (sha256 {actual} != {expected})')
    with open(data_dir / JSONL_NAME, 'r', encoding='utf-8') as handle:
        rows = [json.loads(line) for line in handle]
    with open(data_dir / META_NAME, 'r', encoding='utf-8') as handle:
        meta = json.load(handle)
    if len(rows) != len(meta):
        raise ValueError(f'jsonl/json length mismatch: {len(rows)} vs {len(meta)}')
    samples = []
    for index, (row, info) in enumerate(zip(rows, meta)):
        if row['id'] != info['idx']:
            raise ValueError(f'id mismatch at row {index}: {row["id"]} vs {info["idx"]}')
        frame, _, suffix = row['id'].rpartition('_')
        qtype = int(suffix)
        if [p.split('/')[1] for p in info['image']] != list(CAMERAS):
            raise ValueError(f'unexpected camera order for {row["id"]}: {info["image"]}')
        samples.append(dict(id=row['id'], images=list(info['image']), question=row['conversations'][0]['value'].strip(),
                            answer=row['conversations'][1]['value'].strip(), final_answer=info['final_answer'],
                            qtype=qtype, is_mcq=qtype in MCQ_SUFFIXES, frame=frame))
    if full:
        frames = {s['frame'] for s in samples}
        images = {p for s in samples for p in s['images']}
        counts = (len(samples), len(frames), len(images), sum(s['is_mcq'] for s in samples))
        if counts != (EXPECTED_SAMPLES, EXPECTED_FRAMES, EXPECTED_IMAGES, EXPECTED_MCQ):
            raise ValueError(f'unexpected split sizes (samples, frames, images, mcq) = {counts}')
    return samples


def frames_of(samples):
    """Ordered unique frames: [(frame_id, [6 image paths])] in first-seen order."""
    seen = {}
    for sample in samples:
        seen.setdefault(sample['frame'], sample['images'])
    return list(seen.items())


def stratified_subset(samples, per_type, seed=0):
    """`per_type` samples of every question type (id suffix), spread over frames; order follows the file."""
    import random
    rng = random.Random(seed)
    chosen = set()
    for qtype in sorted({s['qtype'] for s in samples}):
        ids = [s['id'] for s in samples if s['qtype'] == qtype]
        chosen.update(rng.sample(ids, min(per_type, len(ids))))
    return [s for s in samples if s['id'] in chosen]


class ImageResolver:
    """Finds `samples/CAM_X/name.jpg` below any root: by relative path, with leading folders stripped, then by unique filename."""

    def __init__(self, root):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f'image root does not exist: {self.root}')
        self._by_name = None

    def _index(self):
        if self._by_name is None:
            self._by_name = {}
            for dirpath, _, names in os.walk(self.root):
                for name in names:
                    if Path(name).suffix.lower() in IMAGE_SUFFIXES:
                        self._by_name.setdefault(name, []).append(Path(dirpath) / name)
        return self._by_name

    def resolve(self, rel):
        parts = rel.replace('\\', '/').split('/')
        for start in range(len(parts)):
            candidate = self.root.joinpath(*parts[start:])
            if candidate.is_file():
                return candidate
        matches = self._index().get(parts[-1], [])
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise FileNotFoundError(f'{rel} not found under {self.root}')
        camera = parts[-2] if len(parts) > 1 else None
        narrowed = [m for m in matches if camera and m.parent.name == camera]
        if len(narrowed) == 1:
            return narrowed[0]
        raise FileNotFoundError(f'{rel} is ambiguous under {self.root}: {[str(m) for m in matches[:3]]}')

    def check(self, samples):
        """Resolve every image of `samples`; returns (mapping rel -> path, list of problems). Never raises on one bad file."""
        mapping, problems = {}, []
        for rel in sorted({p for s in samples for p in s['images']}):
            try:
                mapping[rel] = self.resolve(rel)
            except FileNotFoundError as error:
                problems.append(str(error))
        return mapping, problems
