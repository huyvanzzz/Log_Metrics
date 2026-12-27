"""Controlled DriveMM prompt study on MAPLM v1.5 test."""

from dataclasses import replace
from pathlib import PurePosixPath

from ..data import VIEWS


VARIANTS = ('P1',)
IMAGE_ORDER = (tuple(VIEWS)[-1], *tuple(VIEWS)[:3])
PREFIX = (
    '1: <image> 2: <image> 3: <image> 4: <image>. '
    'These four images are the point cloud bev, camera front view, camera back left view, '
    'camera right view of the ego vehicle. '
)
BATCH_SIZE = 4
MAX_NEW_TOKENS = 48


def build_question(question, options, question_type, variant):
    if variant not in VARIANTS:
        raise ValueError(f'Unknown variant: {variant}')
    question_type = question_type.strip().upper()
    if question_type == 'LAN':
        return question
    if not options:
        raise ValueError('Missing answer options')
    choices = ' '.join(f'({i + 1}) {option}' for i, option in enumerate(options))
    return f'{question}\nYour potential choice is: {choices}'


def order_views(frame):
    """Move the image data, not just its label. The last view is the rear-right camera in Fig. S4."""
    paths = {PurePosixPath(name).name: name for name in frame.images}
    if len(frame.images) != 4 or set(paths) != set(IMAGE_ORDER):
        raise ValueError(f'{frame.id}: expected the four MAPLM source images')
    return replace(frame, images=tuple(paths[key] for key in IMAGE_ORDER))


def build_prompt(question, variant):
    return PREFIX + build_question(question.text, question.options, question.kind, variant)
