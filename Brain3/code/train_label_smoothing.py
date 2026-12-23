from __future__ import annotations
import os
import random
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
THREE_CLASS_ROOT = Path('data')

def original_three_lr_step(optimizer, val_losses, loss, patience=8):
    """Original notebook: after ceil(patience/2), decay each non-improving epoch."""
    val_losses.append(float(loss))
    if len(val_losses) - val_losses.index(min(val_losses)) >= (patience + 1) // 2 and val_losses[-1] >= min(val_losses):
        for group in optimizer.param_groups:
            group['lr'] *= 0.3
        print(f"Learning rate decreased to {optimizer.param_groups[0]['lr']:.12g}", flush=True)

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class ThreeClassMatDataset(Dataset):

    def __init__(self, records: list[tuple[Path, int]], augment: bool=False):
        self.records, self.augment = (records, augment)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        path, label = self.records[index]
        with h5py.File(path, 'r') as handle:
            image = np.asarray(handle['cjdata/image'][()], dtype=np.float32)
        image = image.T
        image = torch.from_numpy(image[None, None].copy())
        image = F.interpolate(image, size=(256, 256), mode='bilinear', align_corners=False)
        return (image[0], label)

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, channels: int, stride: int=1):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(in_channels, channels, 3, stride, 1, bias=False), nn.BatchNorm2d(channels), nn.ReLU(inplace=True), nn.Conv2d(channels, channels, 3, 1, 1, bias=False), nn.BatchNorm2d(channels))
        self.skip = nn.Identity() if stride == 1 and in_channels == channels else nn.Sequential(nn.Conv2d(in_channels, channels, 1, stride, bias=False), nn.BatchNorm2d(channels))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.relu(self.body(x) + self.skip(x))

class ResNet18Student(nn.Module):
    """ResNet-18 backbone used by the three-class TA assistant."""

    def __init__(self, classes: int=3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2, 1))
        self.in_channels = 64
        self.layer1 = self._layer(64, 2)
        self.layer2 = self._layer(128, 2, 2)
        self.layer3 = self._layer(256, 2, 2)
        self.layer4 = self._layer(512, 2, 2)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4), nn.Linear(512, classes))

    def _layer(self, channels: int, blocks: int, stride: int=1) -> nn.Sequential:
        layers: list[nn.Module] = [BasicBlock(self.in_channels, channels, stride)]
        self.in_channels = channels
        layers.extend((BasicBlock(channels, channels) for _ in range(blocks - 1)))
        return nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        return self.head(self.layer4(self.layer3(self.layer2(self.layer1(x)))))

class KerasBatchNorm2d(nn.Module):
    """BatchNormalization with TensorFlow/Keras running-statistics semantics."""

    def __init__(self, channels: int, epsilon: float=0.001, momentum: float=0.99):
        super().__init__()
        self.epsilon, self.momentum = (epsilon, momentum)
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.register_buffer('running_mean', torch.zeros(channels))
        self.register_buffer('running_var', torch.ones(channels))

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            mean = x.mean(dim=(0, 2, 3))
            var = x.var(dim=(0, 2, 3), unbiased=False)
            self.running_mean.mul_(self.momentum).add_(mean.detach(), alpha=1.0 - self.momentum)
            self.running_var.mul_(self.momentum).add_(var.detach(), alpha=1.0 - self.momentum)
        else:
            mean, var = (self.running_mean, self.running_var)
        return (x - mean[None, :, None, None]) / torch.sqrt(var[None, :, None, None] + self.epsilon) * self.weight[None, :, None, None] + self.bias[None, :, None, None]

class ThreeClassStudent(nn.Module):
    """Structural PyTorch replica of the TensorFlow 16-32-64 CNN student."""

    def __init__(self, width: int=16, attention: bool=True):
        super().__init__()
        if width < 8 or width % 8:
            raise ValueError('Student width must be a positive multiple of 8')
        self.student_width = width
        self.student_attention = attention
        bn = KerasBatchNorm2d
        self.block1 = nn.Sequential(nn.Conv2d(1, width, 3, padding=1), bn(width), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.attention = SimplifiedChannelAttention(width, ratio=8) if attention else nn.Identity()
        self.features = nn.Sequential(nn.Conv2d(width, width * 2, 3, padding=1), bn(width * 2), nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.Conv2d(width * 2, width * 4, 3, padding=1), bn(width * 4), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(width * 4, width * 4), nn.ReLU(inplace=True), nn.Linear(width * 4, 3))

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.features(self.attention(self.block1(x))))

class SimplifiedChannelAttention(nn.Module):
    """Matches SimplifiedChannelAttention in the original TensorFlow CNN."""

    def __init__(self, channels: int, ratio: int=8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(channels, channels // ratio), nn.ReLU(inplace=True), nn.Linear(channels // ratio, channels), nn.Sigmoid())

    def forward(self, x: Tensor) -> Tensor:
        weights = self.fc(x.mean(dim=(2, 3))).unsqueeze(-1).unsqueeze(-1)
        return x * weights

def initialize_like_keras(module: nn.Module) -> None:
    """Keras Conv2D/Dense defaults: Glorot-uniform kernel, zero bias."""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    if isinstance(module, SimplifiedChannelAttention):
        for layer in module.fc:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, mean=0.0, std=(2.0 / layer.in_features) ** 0.5)
                nn.init.zeros_(layer.bias)

def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> dict[str, object]:
    model.eval()
    truth: list[int] = []
    predictions: list[int] = []
    losses: list[float] = []
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = (images.to(device, non_blocking=True), labels.to(device, non_blocking=True))
            logits = model(images)
            losses.append(criterion(logits, labels).item())
            truth.extend(labels.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return {'loss': float(np.mean(losses)), 'accuracy': accuracy_score(truth, predictions), 'macro_precision': precision_score(truth, predictions, average='macro', zero_division=0), 'macro_recall': recall_score(truth, predictions, average='macro', zero_division=0), 'macro_f1': f1_score(truth, predictions, average='macro', zero_division=0), 'confusion_matrix': confusion_matrix(truth, predictions).tolist(), 'classification_report': classification_report(truth, predictions, digits=4, zero_division=0)}

def create_run_directory(base_dir: Path) -> Path:
    """Never overwrite a completed or partial run when rerunning the same seed."""
    if not base_dir.exists():
        base_dir.mkdir(parents=True)
        return base_dir
    attempt = 2
    while True:
        candidate = base_dir.with_name(f'{base_dir.name}_rerun_{attempt}')
        if not candidate.exists():
            candidate.mkdir(parents=True)
            return candidate
        attempt += 1

def three_class_splits(*args, **kwargs):
    raise RuntimeError("Use run_patient_entry.py with the archived split")
