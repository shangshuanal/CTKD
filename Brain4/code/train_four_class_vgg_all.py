from __future__ import annotations
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, ResNet50_Weights, ResNet101_Weights, resnet18, resnet50, resnet101
from tqdm.auto import tqdm
import train_label_smoothing as data_module
import cached_data

class TorchvisionResNet(nn.Module):
    """Standard torchvision ResNet with a 4-class dropout head.

    The teacher uses ImageNet weights (``pretrained=True``); the student is
    trained from scratch with the plain torchvision architecture.
    """

    def __init__(self, kind: str, num_classes: int=4, pretrained: bool=False):
        super().__init__()
        builders = {'resnet18': (resnet18, ResNet18_Weights.DEFAULT), 'resnet50': (resnet50, ResNet50_Weights.DEFAULT), 'resnet101': (resnet101, ResNet101_Weights.DEFAULT)}
        fn, weights = builders[kind]
        backbone = fn(weights=weights if pretrained else None)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(in_features, num_classes))
        self.kind = 'ResNet' + kind[len('resnet'):]
        self.initialization = f'torchvision_{kind}_imagenet1k' if pretrained else 'scratch'

    def forward(self, x):
        return self.head(self.backbone(x))

def build_classifier(kind: str, pretrained: bool=False) -> nn.Module:
    return TorchvisionResNet(kind, pretrained=pretrained)

class NoisyLabelDataset(Dataset):
    """Return pre-generated labels for the teacher's training set only.

    The class wraps the clean cached dataset. Validation and test always use
    the clean dataset, so checkpoint selection and reporting stay clean.
    """

    def __init__(self, base: Dataset, labels):
        self.base = base
        self.labels = labels

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        image, _ = self.base[index]
        return (image, int(self.labels[index]))

def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def read_split(manifest_path: Path, data_root: Path):
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    groups = tuple(([(data_root / rel, int(label)) for rel, label in manifest['splits'][key]] for key in ('train', 'valid', 'test')))
    paths = [str(path.resolve()) for group in groups for path, _ in group]
    if len(paths) != len(set(paths)):
        raise ValueError('An image occurs more than once in this fold')
    digest = hashlib.sha256('\n'.join(paths).encode()).hexdigest()
    if digest != manifest['split_sha256']:
        raise ValueError('Split digest mismatch')
    return (groups, digest)

def evaluate(model, loader, device):
    model.eval()
    truth = []
    pred = []
    losses = []
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            losses.append(F.cross_entropy(logits, y).item())
            truth.extend(y.cpu().tolist())
            pred.extend(logits.argmax(1).cpu().tolist())
    return {'loss': float(np.mean(losses)), 'accuracy': float(accuracy_score(truth, pred)), 'macro_precision': float(precision_score(truth, pred, average='macro', zero_division=0)), 'macro_recall': float(recall_score(truth, pred, average='macro', zero_division=0)), 'macro_f1': float(f1_score(truth, pred, average='macro', zero_division=0)), 'confusion_matrix': confusion_matrix(truth, pred).tolist(), 'classification_report': classification_report(truth, pred, digits=4, zero_division=0)}

def kd_loss(student, teacher, labels, alpha, temperature):
    hard = F.cross_entropy(student, labels)
    soft = F.kl_div(F.log_softmax(student / temperature, dim=1), F.softmax(teacher / temperature, dim=1), reduction='batchmean') * temperature ** 2
    return alpha * hard + (1 - alpha) * soft

def ctkd_loss(student, teacher_logits, labels, alpha):
    target = F.softmax(teacher_logits, dim=1).detach().clone()
    pred = target.argmax(dim=1)
    wrong = pred.ne(labels)
    rows = torch.arange(labels.shape[0], device=labels.device)[wrong]
    gt, p = (labels[wrong], pred[wrong])
    target[rows, gt], target[rows, p] = (target[rows, p].clone(), target[rows, gt].clone())
    hard = F.cross_entropy(student, labels)
    soft = -(target * F.log_softmax(student, dim=1)).sum(dim=1).mean()
    return alpha * hard + (1 - alpha) * soft

def dkd_loss(student, teacher, labels, t, tckd_weight, nckd_weight):
    gt = torch.zeros_like(student).scatter_(1, labels[:, None], 1.0)
    student_log = F.log_softmax(student / t, 1)
    teacher_log = F.log_softmax(teacher / t, 1)
    selected = gt.bool()
    student_two_log = torch.cat((student_log.gather(1, labels[:, None]), torch.logsumexp(student_log.masked_fill(selected, float('-inf')), dim=1, keepdim=True)), 1)
    teacher_two_log = torch.cat((teacher_log.gather(1, labels[:, None]), torch.logsumexp(teacher_log.masked_fill(selected, float('-inf')), dim=1, keepdim=True)), 1)
    tckd = F.kl_div(student_two_log, teacher_two_log, reduction='batchmean', log_target=True) * t * t
    mask_logits = 1000.0 * gt
    nckd = F.kl_div(F.log_softmax(student / t - mask_logits, 1), F.softmax(teacher / t - mask_logits, 1), reduction='batchmean') * t * t
    return F.cross_entropy(student, labels) + tckd_weight * tckd + nckd_weight * nckd

def train_stage(model, teacher, train, valid, device, a, title, out_dir, tag):
    optim = torch.optim.Adam(model.parameters(), lr=a.lr, eps=1e-07)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=a.epochs, eta_min=a.min_lr)
    best = -1.0
    best_epoch = 0
    history = []
    ckpt = out_dir / ('best.pt' if tag in ('student', 'teacher') else f'{tag}_best.pt')
    for epoch in tqdm(range(1, a.epochs + 1), desc=f'{title} seed {a.seed} fold {a.fold}', unit='epoch'):
        model.train()
        train_losses = []
        train_correct = 0
        train_seen = 0
        for x, y in train:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            logits = model(x)
            if a.method == 'teacher':
                loss = F.cross_entropy(logits, y)
            elif a.method == 'student':
                loss = F.cross_entropy(logits, y)
            elif a.method == 'label':
                loss = F.cross_entropy(logits, y, label_smoothing=a.label_smoothing)
            else:
                with torch.no_grad():
                    tlog = teacher(x)
                if a.method == 'kd':
                    loss = kd_loss(logits, tlog, y, a.alpha, a.temperature)
                elif a.method == 'ctkd':
                    loss = ctkd_loss(logits, tlog, y, a.alpha)
                elif a.method == 'dkd':
                    loss = dkd_loss(logits, tlog, y, a.temperature, a.tckd_weight, a.nckd_weight)
                else:
                    loss = kd_loss(logits, tlog, y, a.alpha, a.temperature)
            loss.backward()
            optim.step()
            train_losses.append(float(loss.item()))
            train_correct += int(logits.argmax(1).eq(y).sum())
            train_seen += y.numel()
        val = evaluate(model, valid, device)
        scheduler.step()
        history.append({'epoch': epoch, 'train_loss': float(np.mean(train_losses)), 'train_accuracy': train_correct / max(train_seen, 1), 'val_loss': val['loss'], 'val_accuracy': val['accuracy'], 'lr': optim.param_groups[0]['lr']})
        print(f"epoch {epoch}/{a.epochs} train_acc={train_correct / max(train_seen, 1):.5f} val_accuracy={val['accuracy']:.5f} val_loss={val['loss']:.5f} lr={optim.param_groups[0]['lr']:.2e}", flush=True)
        if val['accuracy'] > best:
            best = val['accuracy']
            best_epoch = epoch
            torch.save({'state_dict': model.state_dict(), 'method': a.method, 'model': model.kind, 'seed': a.seed, 'fold': a.fold, 'split_sha256': a.split_sha256, 'best_epoch': epoch, 'stage': tag, 'initialization': f'torchvision_{a.teacher_model}_imagenet1k' if tag == 'teacher' else f'torchvision_{a.assistant_model}_imagenet1k' if tag == 'assistant' else 'scratch'}, ckpt)
    with (out_dir / ('history.csv' if tag in ('student', 'teacher') else f'{tag}_history.csv')).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=history[0].keys())
        w.writeheader()
        w.writerows(history)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)['state_dict'])
    return (best_epoch, best)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--method', required=True, choices=('teacher', 'student', 'kd', 'ctkd', 'dkd', 'takd', 'label'))
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--fold', type=int, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--teacher-checkpoint', type=Path)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--lr', type=float, default=0.0001)
    p.add_argument('--min-lr', type=float, default=1e-06)
    p.add_argument('--alpha', type=float, default=0.5)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--tckd-weight', type=float, default=1.0)
    p.add_argument('--nckd-weight', type=float, default=2.0)
    p.add_argument('--teacher-kind', choices=['resnet101'], default='resnet101', help='architecture used to load --teacher-checkpoint')
    p.add_argument('--teacher-model', choices=['resnet101'], default='resnet101', help='architecture trained by --method teacher')
    p.add_argument('--student-model', choices=['resnet18'], default='resnet18', help='student architecture')
    p.add_argument('--assistant-model', choices=['resnet50'], default='resnet50', help='TAKD assistant architecture')
    p.add_argument('--label-smoothing', type=float, default=0.1, help='label smoothing epsilon for --method label')
    p.add_argument('--label-noise', type=float, default=0.05, help="fraction of the teacher's training labels flipped to a random other class", choices=[0.05])
    p.add_argument('--noise-seed', type=int, default=42, help='deterministic seed for --label-noise')
    p.add_argument('--num-classes', type=int, default=4)
    p.add_argument('--cache-npy', type=Path, help='uint8 image cache built by build_cache.py')
    p.add_argument('--cache-index', type=Path, help='path->row JSON for --cache-npy')
    a = p.parse_args()
    seed_all(a.seed)
    splits, digest = read_split(a.manifest, a.data_root.resolve())
    a.split_sha256 = digest
    opts = {'batch_size': a.batch_size, 'num_workers': a.workers, 'pin_memory': True}
    if a.workers:
        opts.update(persistent_workers=True, prefetch_factor=2)

    def dataset(records):
        if a.cache_npy and a.cache_index:
            return cached_data.CachedFourClassDataset(records, a.cache_npy, a.cache_index)
        return data_module.FourClassDataset(records)
    clean_train_ds = dataset(splits[0])
    clean_labels = np.asarray([label for _, label in splits[0]], dtype=np.int64)
    noisy_labels = clean_labels.copy()
    noise_mask = np.zeros(len(clean_labels), dtype=bool)
    if a.method == 'teacher' and a.label_noise > 0:
        rng = np.random.RandomState(a.noise_seed)
        noise_mask = rng.rand(len(clean_labels)) < a.label_noise
        for i in np.where(noise_mask)[0]:
            choices = [c for c in range(a.num_classes) if c != int(clean_labels[i])]
            noisy_labels[i] = int(rng.choice(choices))
    train_ds = NoisyLabelDataset(clean_train_ds, noisy_labels) if a.method == 'teacher' and a.label_noise > 0 else clean_train_ds
    train = DataLoader(train_ds, shuffle=True, drop_last=True, **opts)
    valid = DataLoader(dataset(splits[1]), shuffle=False, **opts)
    test = DataLoader(dataset(splits[2]), shuffle=False, **opts)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        raise RuntimeError('CUDA is required for this experiment')
    out = a.output / f'seed_{a.seed}' / f'fold_{a.fold}' / a.method
    out.mkdir(parents=True, exist_ok=False)
    if a.method == 'teacher' and a.label_noise > 0:
        np.save(out / 'noise_mask.npy', noise_mask)
        np.save(out / 'noisy_labels.npy', noisy_labels)
    teacher = None
    if a.method in ('kd', 'ctkd', 'dkd', 'takd'):
        if not a.teacher_checkpoint or not a.teacher_checkpoint.is_file():
            raise FileNotFoundError("This method requires the fold's trained teacher checkpoint")
        state = torch.load(a.teacher_checkpoint, map_location='cpu', weights_only=False)
        if state.get('split_sha256') != digest:
            raise ValueError('Teacher checkpoint is from a different fold split')
        teacher = build_classifier(a.teacher_kind, pretrained=False).to(device)
        teacher.load_state_dict(state['state_dict'])
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad_(False)
    print(f'method={a.method} seed={a.seed} fold={a.fold} device={torch.cuda.get_device_name(0)}', flush=True)
    assistant_epoch = assistant_val = None
    if a.method == 'teacher':
        model = build_classifier(a.teacher_model, pretrained=True).to(device)
        best_epoch, best = train_stage(model, None, train, valid, device, a, 'teacher', out, 'teacher')
    elif a.method == 'takd':
        assistant = build_classifier(a.assistant_model, pretrained=True).to(device)
        assistant_epoch, assistant_val = train_stage(assistant, teacher, train, valid, device, a, 'teacher->assistant', out, 'assistant')
        assistant.eval()
        for param in assistant.parameters():
            param.requires_grad_(False)
        model = build_classifier(a.student_model, pretrained=False).to(device)
        best_epoch, best = train_stage(model, assistant, train, valid, device, a, 'assistant->student', out, 'student')
    else:
        model = build_classifier(a.student_model, pretrained=False).to(device)
        best_epoch, best = train_stage(model, teacher, train, valid, device, a, a.method, out, 'student')
    result = evaluate(model, test, device)
    if a.method == 'teacher' and a.label_noise > 0:
        clean_train_loader = DataLoader(clean_train_ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers, pin_memory=True)
        clean_train_eval = evaluate(model, clean_train_loader, device)
        result.update({'label_noise': a.label_noise, 'noise_seed': a.noise_seed, 'noise_flip_fraction': float(noise_mask.mean()), 'clean_train_accuracy': clean_train_eval['accuracy'], 'clean_train_error': 1.0 - clean_train_eval['accuracy']})
    result.update({'method': a.method, 'model': model.kind, 'seed': a.seed, 'fold': a.fold, 'best_epoch': best_epoch, 'best_val_accuracy': best, 'split_sha256': digest, 'teacher_checkpoint': str(a.teacher_checkpoint) if a.teacher_checkpoint else None, 'initialization': getattr(model, 'initialization', f'torchvision_{a.teacher_model}_imagenet1k' if a.method == 'teacher' else 'kaiming_from_scratch')})
    if a.method in ('kd', 'ctkd', 'dkd', 'takd'):
        result.update({'alpha': a.alpha, 'temperature': a.temperature})
    if a.method == 'label':
        result.update({'label_smoothing': a.label_smoothing})
    if a.method == 'dkd':
        result.update({'display_name': 'Robust KD', 'tckd_weight': a.tckd_weight, 'nckd_weight': a.nckd_weight})
    if a.method == 'takd':
        result.update({'assistant_model': a.assistant_model, 'assistant_initialization': f'torchvision_{a.assistant_model}_imagenet1k', 'assistant_best_epoch': assistant_epoch, 'assistant_best_val_accuracy': assistant_val})
    (out / 'test_metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f"DONE {a.method} seed={a.seed} fold={a.fold} acc={result['accuracy']:.4f} macro_f1={result['macro_f1']:.4f}", flush=True)
if __name__ == '__main__':
    main()
