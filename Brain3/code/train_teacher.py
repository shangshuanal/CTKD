import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse, csv, json, hashlib, math
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
import train_label_smoothing as base
from teacher_h5 import AttentionCNNGapTeacher

def split_hash(splits):
    return hashlib.sha256('\n'.join((str(path) for split in splits for path, _ in split)).encode()).hexdigest()

def initialize_three_teacher(model):
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    for module in (model.attention1, model.attention2):
        std = math.sqrt(2.0 / module.in_features) / 0.8796256610342398
        nn.init.trunc_normal_(module.weight, mean=0.0, std=std, a=-2 * std, b=2 * std)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True, choices=['three-class'])
    p.add_argument('--seed', type=int, required=True, choices=(62, 72, 82))
    p.add_argument('--split-seed', type=int, default=42)
    p.add_argument('--split-protocol', choices=['tf-reproduction', 'patient-disjoint'], default='tf-reproduction')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--learning-rate', type=float, default=0.0001)
    p.add_argument('--output', type=Path, default=Path('results_retrain'))
    p.add_argument('--teacher-arch', choices=['gap'], default='gap')
    a = p.parse_args()
    base.seed_everything(a.seed)
    splits = base.three_class_splits(a.split_seed, a.split_protocol)
    dataset = base.ThreeClassMatDataset
    options = {'batch_size': a.batch_size or 8, 'num_workers': a.workers, 'pin_memory': True}
    if a.workers:
        options.update(persistent_workers=True, prefetch_factor=2)
    loaders = [DataLoader(dataset(s), shuffle=i == 0, drop_last=i < 2, **options) for i, s in enumerate(splits)]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        raise RuntimeError('CUDA required')
    model = AttentionCNNGapTeacher()
    initialize_three_teacher(model)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.learning_rate, eps=1e-07)
    criterion = nn.CrossEntropyLoss()
    out = a.output / 'tf_matched' / a.task / 'teacher' / f'seed_{a.seed}'
    out.mkdir(parents=True, exist_ok=False)
    digest = split_hash(splits)
    best = -1.0
    history = []
    be = 0
    val_losses = []
    for epoch in range(1, a.epochs + 1):
        model.train()
        losses = []
        for x, y in loaders[0]:
            x, y = (x.to(device), y.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        val = base.evaluate(model, loaders[1], criterion, device)
        base.original_three_lr_step(optimizer, val_losses, val['loss'], patience=5)
        history.append({'epoch': epoch, 'train_loss': sum(losses) / len(losses), 'val_accuracy': val['accuracy'], 'val_loss': val['loss'], 'lr': optimizer.param_groups[0]['lr']})
        if val['accuracy'] > best:
            best = val['accuracy']
            be = epoch
            torch.save({'state_dict': model.state_dict(), 'task': a.task, 'arch': a.teacher_arch, 'split_sha256': digest, 'args': vars(a), 'best_epoch': epoch, 'initialization': 'keras_glorot_attention_he_normal'}, out / 'best.pt')
        print(f"epoch {epoch}/{a.epochs} val_accuracy={val['accuracy']:.5f}", flush=True)
    model.load_state_dict(torch.load(out / 'best.pt', map_location=device, weights_only=False)['state_dict'])
    result = base.evaluate(model, loaders[2], criterion, device)
    result.update({'task': a.task, 'seed': a.seed, 'split_seed': a.split_seed, 'split_protocol': a.split_protocol, 'split_sha256': digest, 'best_epoch': be, 'best_val_accuracy': best, 'initialization': 'keras_glorot_attention_he_normal'})
    with (out / 'history.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=history[0])
        w.writeheader()
        w.writerows(history)
    (out / 'test_metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
if __name__ == '__main__':
    main()
