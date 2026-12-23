from __future__ import annotations
import os
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import cv2
import torch
from torch import Tensor
from torch.utils.data import Dataset
cv2.setNumThreads(1)

class FourClassDataset(Dataset):
    """TensorFlow notebook preprocessing; its defined augmentation is not used in training."""

    def __init__(self, records: list[tuple[Path, int]], augment: bool=False):
        self.records, self.augment = (records, augment)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        path, label = self.records[index]
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f'Unable to read {path}')
        image = cv2.bilateralFilter(image, 2, 50, 50)
        image = cv2.applyColorMap(image, cv2.COLORMAP_BONE)
        image = cv2.resize(image, (200, 200), interpolation=cv2.INTER_AREA)
        return (torch.from_numpy(image.transpose(2, 0, 1).copy()).float().div_(255.0), label)
