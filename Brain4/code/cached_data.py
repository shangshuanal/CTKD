"""In-memory cache for the deterministic 200x200 Bone-colormap preprocessing.

The full 7,023-image dataset does the same OpenCV pipeline on every access,
which made one epoch take ~110 s with workers=0.  Preprocess once into a
uint8 array and reuse it across methods, folds and seeds.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

SIZE = 200


def preprocess(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Unable to read {path}")
    image = cv2.bilateralFilter(image, 2, 50, 50)
    image = cv2.applyColorMap(image, cv2.COLORMAP_BONE)
    image = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return image


class CachedFourClassDataset(Dataset):
    def __init__(self, records, image_npy: Path, index_json: Path):
        self.records = records
        # File-backed so the ~843 MB is reclaimable page cache instead of
        # anonymous memory (the in-RAM version tripped the memory guard).
        self.images = np.load(image_npy, mmap_mode="r")
        index = json.loads(Path(index_json).read_text(encoding="utf-8"))
        self.index = [index[str(Path(path).resolve())] for path, _ in records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int):
        image = self.images[self.index[i]]
        return torch.from_numpy(image.transpose(2, 0, 1).copy()).float().div_(255.0), self.records[i][1]
