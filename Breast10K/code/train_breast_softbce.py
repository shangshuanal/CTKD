"""Breast10K SoftConf/CTKD formal profile.

The adopted runs use unweighted hard BCE for every method, alpha_hard=0.5
for Teacher/Student and alpha_hard=0.7 for all distillation and baseline
methods. These values are fixed here to match the archived per-run metrics.
"""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
import argparse
import csv
import hashlib
import ast
import json
import random
import warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import torchvision
from torchvision.models import ResNet101_Weights

class ResNet18Binary(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = torchvision.models.resnet18(weights=None)
        self.net.fc = nn.Linear(self.net.fc.in_features, 1)

    def forward(self, x):
        return self.net(x)

class ResNet101Binary(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = torchvision.models.resnet101(weights=ResNet101_Weights.DEFAULT)
        self.net.fc = nn.Linear(self.net.fc.in_features, 1)

    def forward(self, x):
        return self.net(x)
ROOT = Path(os.environ.get('BREAST_DATA_ROOT', 'data')).resolve()
SOURCE = Path(__file__).resolve().parent / 'ct_distiallation.py'
with warnings.catch_warnings():
    warnings.filterwarnings('ignore', message='invalid escape sequence', category=SyntaxWarning)
    source_tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
wanted = {'SmallCNN50x50', 'get_advanced_transform', 'get_basic_transform'}
definitions = [node for node in source_tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in wanted]
if {node.name for node in definitions} != wanted:
    raise RuntimeError('Original model or transform definitions are missing')
namespace = {'nn': nn, 'transforms': transforms}
exec(compile(ast.Module(body=definitions, type_ignores=[]), str(SOURCE), 'exec'), namespace)

class Original:
    pass
original = Original()
for name in wanted:
    setattr(original, name, namespace[name])

class AssistantCNN(nn.Module):
    """Intermediate capacity CNN for teacher-assistant distillation."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(48, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(96, 192, 3, padding=1), nn.BatchNorm2d(192), nn.ReLU(), nn.MaxPool2d(2), nn.AdaptiveAvgPool2d((4, 4)))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(192 * 4 * 4, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 1))
        original.SmallCNN50x50._initialize_weights(self)

    def forward(self, x):
        return self.classifier(self.features(x))

class Images(Dataset):

    def __init__(self, records, training):
        self.records = records
        self.transform = original.get_advanced_transform() if training else original.get_basic_transform()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, label = self.records[index]
        with Image.open(ROOT / path) as image:
            return (self.transform(image.convert('RGB')), torch.tensor([label], dtype=torch.float32))

def read_split(path):
    groups = {'train': [], 'val': [], 'test': []}
    if path.suffix.lower() == '.json':
        data = json.loads(path.read_text(encoding='utf-8'))
        for group in groups:
            paths, labels = (data[group + '_paths'], data[group + '_labels'])
            if len(paths) != len(labels):
                raise ValueError(f'{group} paths/labels length mismatch')
            groups[group] = [(name, int(label)) for name, label in zip(paths, labels)]
    else:
        for line in path.read_text(encoding='utf-8').splitlines():
            name, label, group = line.rsplit(maxsplit=2)
            groups[group].append((name, int(label)))
    names = [name.lower().replace('/', '\\') for records in groups.values() for name, _ in records]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate image in split manifest')
    return groups

def evaluate(model, loader, device):
    model.eval()
    labels = []
    probabilities = []
    with torch.inference_mode():
        for x, y in loader:
            probabilities.extend(torch.sigmoid(model(x.to(device))).flatten().cpu().tolist())
            labels.extend(y.flatten().tolist())
    predicted = [int(p >= 0.5) for p in probabilities]
    return {'accuracy': accuracy_score(labels, predicted), 'precision': precision_score(labels, predicted, zero_division=0), 'recall': recall_score(labels, predicted, zero_division=0), 'f1': f1_score(labels, predicted, zero_division=0), 'auc': roc_auc_score(labels, probabilities), 'confusion_matrix': confusion_matrix(labels, predicted).tolist()}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--method', required=True, choices=['teacher', 'student', 'label', 'kd', 'ctkd', 'robust', 'takd'])
    p.add_argument('--split', type=Path, required=True)
    p.add_argument('--teacher-checkpoint', type=Path, default=None)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=None)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--seed', type=int, required=True, choices=(62, 72, 82))
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--alpha', type=float, default=None, help='Optional compatibility value; must match the fixed formal profile')
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--soft-loss', choices=['bce'], default='bce', help='soft-target loss for kd/ctkd')
    p.add_argument('--unweighted-hard', default=True, action='store_true', help='Compatibility flag; unweighted hard BCE is fixed in the formal profile')
    p.add_argument('--output', type=Path, default=Path('results'))
    a = p.parse_args()
    fixed_alpha = 0.5 if a.method in ('teacher', 'student') else 0.7
    if a.alpha is not None and a.alpha != fixed_alpha:
        p.error(f'Adopted formal profile fixes alpha={fixed_alpha} for {a.method}')
    a.alpha = fixed_alpha
    if a.batch_size is None:
        a.batch_size = 64 if a.method in ('teacher', 'student') else 32
    if a.lr is None:
        a.lr = 0.0005 if a.method == 'teacher' else 0.001
    if not 0 <= a.alpha <= 1 or a.temperature <= 0 or a.epochs < 1:
        p.error('alpha must be in [0,1]; temperature and epochs must be positive')
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    groups = read_split(a.split)
    all_labels = [label for records in groups.values() for _, label in records]
    class_counts = np.bincount(all_labels, minlength=2)
    if min(class_counts) == 0:
        raise ValueError('Both classes are required')
    digest = hashlib.sha256(a.split.read_bytes()).hexdigest()
    for name, records in groups.items():
        print(f'{name}: {len(records)}')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'device: {device}', flush=True)
    teacher = None
    teacher_provenance = None
    if a.method in ('kd', 'ctkd', 'robust', 'takd'):
        if not a.teacher_checkpoint:
            p.error('--teacher-checkpoint is required')
        ck = torch.load(a.teacher_checkpoint, map_location='cpu', weights_only=False)
        if ck.get('split_sha256') == digest and ck.get('method') == 'teacher':
            teacher_provenance = 'checkpoint_split_sha256_matched'
            state_dict = ck['state_dict']
        else:
            raise ValueError('Teacher checkpoint lacks matching split provenance.')
        teacher = ResNet101Binary().to(device)
        teacher.load_state_dict(state_dict)
        teacher.eval()
        teacher.requires_grad_(False)
    model = (ResNet101Binary() if a.method == 'teacher' else ResNet18Binary()).to(device)
    options = dict(batch_size=a.batch_size, num_workers=a.workers, pin_memory=device.type == 'cuda')
    if a.workers:
        options['persistent_workers'] = True
    loaders = {name: DataLoader(Images(records, name == 'train'), shuffle=name == 'train', **options) for name, records in groups.items()}
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=10, T_mult=2, eta_min=1e-06)
    out = a.output / a.method / f'seed_{a.seed}'
    out.mkdir(parents=True, exist_ok=False)
    if a.method == 'takd':
        assistant = AssistantCNN().to(device)
        print('assistant parameters:', sum((p.numel() for p in assistant.parameters())), flush=True)
        assistant_opt = torch.optim.AdamW(assistant.parameters(), lr=a.lr, weight_decay=0.0001)
        assistant_sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(assistant_opt, T_0=10, T_mult=2, eta_min=1e-06)
        assistant_history = []
        assistant_best = -1.0
        assistant_best_epoch = 0
        for epoch in range(1, a.epochs + 1):
            assistant.train()
            losses = []
            for x, y in loaders['train']:
                x, y = (x.to(device), y.to(device))
                assistant_opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    target = torch.sigmoid(teacher(x) / a.temperature)
                logits = assistant(x)
                loss = a.alpha * F.binary_cross_entropy_with_logits(logits, y) + (1 - a.alpha) * F.mse_loss(torch.sigmoid(logits / a.temperature), target)
                loss.backward()
                assistant_opt.step()
                losses.append(loss.item())
            assistant_sched.step(epoch)
            val = evaluate(assistant, loaders['val'], device)
            assistant_history.append({'epoch': epoch, 'train_loss': float(np.mean(losses)), 'val_auc': val['auc'], 'val_accuracy': val['accuracy']})
            if val['auc'] > assistant_best:
                assistant_best, assistant_best_epoch = (val['auc'], epoch)
                torch.save({'state_dict': assistant.state_dict(), 'best_epoch': epoch, 'split_sha256': digest}, out / 'assistant_best.pt')
            print(f"assistant epoch {epoch}/{a.epochs} val_auc={val['auc']:.4f}", flush=True)
        with (out / 'assistant_history.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=assistant_history[0])
            writer.writeheader()
            writer.writerows(assistant_history)
        assistant.load_state_dict(torch.load(out / 'assistant_best.pt', map_location=device, weights_only=False)['state_dict'])
        assistant.eval()
        assistant.requires_grad_(False)
        teacher = assistant
    history = []
    best = -1.0
    best_epoch = 0
    for epoch in range(1, a.epochs + 1):
        model.train()
        losses = []
        _epoch_flips = 0
        _epoch_teacher_total = 0
        for x, y in loaders['train']:
            x, y = (x.to(device), y.to(device))
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            targets = y * 0.9 + 0.05 if a.method == 'label' else y
            hard = F.binary_cross_entropy_with_logits(logits, targets)
            loss = hard
            if teacher is not None:
                with torch.no_grad():
                    target = torch.sigmoid(teacher(x) / a.temperature)
                if a.method == 'ctkd':
                    _disagree = (target > 0.5) != y.bool()
                    _epoch_flips += int(_disagree.sum())
                    _epoch_teacher_total += y.numel()
                    target = torch.where(_disagree, 1 - target, target)
                squared_error = (torch.sigmoid(logits / a.temperature) - target).square()
                if a.method in ('kd', 'ctkd'):
                    soft = F.binary_cross_entropy_with_logits(logits / a.temperature, target) * a.temperature ** 2
                elif a.method == 'robust':
                    confidence = torch.where(y.bool(), target, 1 - target)
                    soft = (confidence * squared_error).mean()
                else:
                    soft = squared_error.mean()
                loss = a.alpha * hard + (1 - a.alpha) * soft
            loss.backward()
            opt.step()
            losses.append(loss.item())
        scheduler.step(epoch)
        val = evaluate(model, loaders['val'], device)
        history.append({'epoch': epoch, 'train_loss': float(np.mean(losses)), 'ctkd_flip_fraction': _epoch_flips / max(1, _epoch_teacher_total) if a.method == 'ctkd' else '', **{f'val_{k}': v for k, v in val.items() if k != 'confusion_matrix'}})
        if val['auc'] > best:
            best, best_epoch = (val['auc'], epoch)
            checkpoint = {'state_dict': model.state_dict(), 'method': a.method, 'split_sha256': digest, 'args': vars(a), 'best_epoch': epoch}
            torch.save(checkpoint, out / 'best.pt')
        flip_text = f' flips={_epoch_flips}/{_epoch_teacher_total}({_epoch_flips / max(1, _epoch_teacher_total):.3f})' if a.method == 'ctkd' else ''
        print(f"epoch {epoch}/{a.epochs} val_auc={val['auc']:.4f} val_acc={val['accuracy']:.4f}{flip_text}", flush=True)
    model.load_state_dict(torch.load(out / 'best.pt', map_location=device, weights_only=False)['state_dict'])
    result = evaluate(model, loaders['test'], device)
    result.update({'method': a.method, 'seed': a.seed, 'best_epoch': best_epoch, 'best_val_auc': best, 'split_sha256': digest, 'temperature': a.temperature, 'alpha_hard': a.alpha, 'teacher_checkpoint': str(a.teacher_checkpoint) if teacher is not None else None, 'teacher_provenance': teacher_provenance})
    result.update({'training_profile': 'source_matched_hyperparameters', 'batch_size': a.batch_size, 'learning_rate': a.lr, 'pos_weight': None, 'unweighted_hard': True})
    if a.method == 'takd':
        result.update({'assistant_best_epoch': assistant_best_epoch, 'assistant_best_val_auc': assistant_best})
    if a.method == 'robust':
        result['robust_loss'] = 'ground_truth_teacher_confidence_weighted_probability_mse'
    if a.method in ('kd', 'ctkd'):
        result['distillation_loss'] = 'soft_binary_cross_entropy_with_logits_temperature_squared'
        result['soft_loss'] = a.soft_loss
    if a.method == 'ctkd':
        result['ctkd_flip_fraction_last_epoch'] = _epoch_flips / max(1, _epoch_teacher_total)
    with (out / 'history.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    (out / 'test_metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
if __name__ == '__main__':
    main()
