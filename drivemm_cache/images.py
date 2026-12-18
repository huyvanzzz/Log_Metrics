"""Test images come only from a local folder (a Kaggle input); nothing is downloaded."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .sources import sha256


def resolve_images(frames, image_input):
    """Map every raw camera path to one file under image_input: by relative path first, then by unique file name.

    A missing or ambiguous image is an error; the folder is never written to.
    """
    if not image_input:
        raise ValueError('IMAGE_INPUT is required: images are read only from a local/Kaggle input folder')
    root = Path(image_input)
    if not root.is_dir():
        raise FileNotFoundError(f'IMAGE_INPUT is not a folder: {root}')
    by_name = None
    resolved, missing = {}, []
    for raw in dict.fromkeys(p for frame in frames for p in frame):
        relative = raw[5:] if raw.startswith('data/') else raw
        found = next((p for p in (root / raw, root / relative) if p.is_file()), None)
        if found is None:
            if by_name is None:
                by_name = defaultdict(list)
                for candidate in root.rglob('*'):
                    if candidate.is_file():
                        by_name[candidate.name].append(candidate)
            matches = by_name.get(Path(raw).name, [])
            if len(matches) > 1:
                raise ValueError(f'Ambiguous image {raw}: {len(matches)} files named {Path(raw).name}')
            found = matches[0] if matches else None
        if found is None:
            missing.append(raw)
        else:
            resolved[raw] = found.resolve()
    if missing:
        raise FileNotFoundError(f'{len(missing)} test images are missing under {root}, e.g. {missing[:3]}')
    return resolved


def hash_images(resolved, workers=8):
    """sha256 of every resolved image, keyed by the raw path (recorded in the manifest)."""
    keys = list(resolved)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        digests = list(pool.map(lambda k: sha256(resolved[k]), keys))
    return dict(zip(keys, digests))


def load_frame(paths, resolved):
    """The official loading step: PIL.Image.open(path).convert('RGB'), in CAMERAS order."""
    from PIL import Image
    images = []
    for raw in paths:
        with Image.open(resolved[raw]) as image:
            images.append(image.convert('RGB'))
    return images
