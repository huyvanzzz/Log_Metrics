"""MVPruner image preprocessing (evaluation/inference.py build_transform, pad2square off) without a torchvision dependency.

PIL bicubic resize to 448x448 -> /255 -> ImageNet mean/std, 6 camera images stacked to [6,3,448,448]."""
import numpy as np
import torch
from PIL import Image

MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32).reshape(3, 1, 1)
STD = np.array((0.229, 0.224, 0.225), dtype=np.float32).reshape(3, 1, 1)
RESAMPLE = Image.Resampling.BICUBIC


def preprocess(image, size=448):
    """One PIL image -> float32 tensor [3,size,size]."""
    image = image.convert('RGB').resize((size, size), RESAMPLE)
    array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / np.float32(255.0)
    return torch.from_numpy(np.ascontiguousarray((array - MEAN) / STD))


def load_pixel_values(paths, size=448):
    """Six image files -> [6,3,size,size] float32 (callers cast to the model dtype)."""
    tensors = []
    for path in paths:
        with Image.open(path) as image:
            tensors.append(preprocess(image, size))
    return torch.stack(tensors)
