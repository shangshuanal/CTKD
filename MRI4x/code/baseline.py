import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse, ast, csv, hashlib, json, random
from pathlib import Path
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split, KFold
from skimage.metrics import structural_similarity
SOURCE = Path(__file__).resolve().parent / 'CTKD.py'
tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
names = {'DoubleConv', 'Down', 'Up', 'OutConv', 'TeacherUNet', 'StudentUNet_VeryLight', 'StudentUNet_VeryLight4', 'CTKDDiscriminator', 'CTKDFusion'}
nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in names]
if {n.name for n in nodes} != names:
    raise RuntimeError('Original model definitions missing')

class HalfChannels(ast.NodeTransformer):

    def visit_Constant(self, node):
        if type(node.value) is int and node.value >= 16:
            return ast.copy_location(ast.Constant(value=node.value // 2), node)
        return node
for node in nodes:
    if node.name in ('TeacherUNet', 'StudentUNet_VeryLight4'):
        for method in node.body:
            if isinstance(method, ast.FunctionDef) and method.name == '__init__':
                HalfChannels().visit(method)
for node in nodes:
    ast.fix_missing_locations(node)
ns = {'nn': nn, 'torch': torch, 'F': F, 'np': np}
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), 'exec'), ns)

class CachedImages(Dataset):

    def __init__(self, cache, indices):
        self.cache = cache
        self.indices = indices
        self.handle = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        if self.handle is None:
            self.handle = h5py.File(self.cache / 'images.h5', 'r')
        idx = self.indices[i]
        return (torch.from_numpy(self.handle['input'][idx][None]), torch.from_numpy(self.handle['target'][idx][None]))

class RandomPatchImages(CachedImages):

    def __len__(self):
        return len(self.indices) * 4

    def __getitem__(self, i):
        x, y = super().__getitem__(i // 4)
        yy = random.randrange(x.shape[-2] - 64 + 1)
        xx = random.randrange(x.shape[-1] - 64 + 1)
        return (x[:, yy:yy + 64, xx:xx + 64].contiguous(), y[:, yy:yy + 64, xx:xx + 64].contiguous())

@torch.no_grad()
def predict_sliding(model, x, patch=64, stride=32):
    b, c, h, w = x.shape
    if (h - patch) % stride or (w - patch) % stride:
        raise ValueError('Non-covering sliding grid')
    tiles = F.unfold(x, kernel_size=patch, stride=stride)
    count = tiles.shape[-1]
    tiles = tiles.transpose(1, 2).reshape(b * count, c, patch, patch)
    pred = torch.cat([model(tiles[i:i + 32]) for i in range(0, len(tiles), 32)])
    pred = pred.reshape(b, count, c * patch * patch).transpose(1, 2)
    result = F.fold(pred, output_size=(h, w), kernel_size=patch, stride=stride)
    norm = F.fold(torch.ones_like(pred), output_size=(h, w), kernel_size=patch, stride=stride)
    return result / norm.clamp_min(1)

def evaluate(model, loader, device):
    model.eval()
    losses = []
    psnr = []
    ssim = []
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            pred = predict_sliding(model, x)
            mse = (pred - y).square().flatten(1).mean(1)
            losses.extend(mse.cpu().tolist())
            psnr.extend((-10 * torch.log10(mse.clamp_min(1e-12))).cpu().tolist())
            for a, b in zip(pred.cpu().numpy(), y.cpu().numpy()):
                ssim.append(structural_similarity(a[0], b[0], data_range=1.0))
    return {'mse': float(np.mean(losses)), 'psnr': float(np.mean(psnr)), 'ssim': float(np.mean(ssim))}

def main():
    import os
    p = argparse.ArgumentParser()
    p.add_argument('--method', required=True, choices=['label', 'takd', 'robust'])
    p.add_argument('--student-arch', choices=['verylight4'], default='verylight4', help='Formal student architecture: StudentUNet_VeryLight4')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--label-smoothing', type=float, default=0.1, help='For method=label, shrink normalized reconstruction targets toward neutral intensity 0.5.', choices=[0.1])
    p.add_argument('--cache', type=Path)
    p.add_argument('--output', type=Path, default=Path('results_self_reconstruction'))
    p.add_argument('--teacher-checkpoint', type=Path, default=None)
    p.add_argument('--fold', type=int, choices=[1, 2, 3])
    p.add_argument('--patient-count', type=int, default=0, choices=[0])
    p.add_argument('--patient-sampling-seed', type=int, default=20261202)
    p.add_argument('--alpha', type=float, default=0.5, help='Compatibility option; formal profile fixes this at 0.5')
    p.add_argument('--topk', type=float, default=0.0, help='Keep top-k fraction of voxels by w (0 disables)')
    p.add_argument('--residual-blur', action='store_true', help='Smooth the correction residual before fusion')
    a = p.parse_args()
    try:
        variant = os.environ['CTKD_GROUP']
    except KeyError:
        p.error('Set CTKD_GROUP to the formal output group name')
    if a.cache is None or a.fold is None or a.student_arch != 'verylight4' or (a.method not in ('label', 'takd', 'robust')):
        p.error('Half-patch experiment requires cache, fold, verylight4 and label/takd/robust')
    if a.alpha != 0.5:
        p.error('Formal profile requires alpha=0.5')
    if not 0.0 <= a.label_smoothing < 1.0:
        p.error('--label-smoothing must be in [0, 1).')
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    manifest = json.loads((a.cache / 'manifest.json').read_text(encoding='utf-8'))
    records = manifest['records']
    pids = sorted({str(r['patient_id']) for r in records})
    if a.patient_count and len(pids) < a.patient_count:
        raise ValueError(f'Need {a.patient_count} patients, found {len(pids)}')
    chosen = sorted(np.random.RandomState(a.patient_sampling_seed).choice(pids, a.patient_count, replace=False).tolist()) if a.patient_count else pids
    fold_ids = list(KFold(n_splits=3, shuffle=True, random_state=a.seed).split(chosen))
    train_pos, test_pos = fold_ids[a.fold - 1]
    train_pids = [chosen[i] for i in train_pos]
    test_pids = [chosen[i] for i in test_pos]
    fit_pids, val_pids = train_test_split(train_pids, test_size=0.2, random_state=a.seed + a.fold)
    train = [r['index'] for r in records if str(r['patient_id']) in set(fit_pids)]
    val = [r['index'] for r in records if str(r['patient_id']) in set(val_pids)]
    test = [r['index'] for r in records if str(r['patient_id']) in set(test_pids)]
    split_payload = {'fold': a.fold, 'fold_seed': a.seed, 'patient_sampling_seed': a.patient_sampling_seed, 'selected_patients': chosen, 'train_patients': sorted(fit_pids), 'validation_patients': sorted(val_pids), 'test_patients': sorted(test_pids)}
    split_hash = hashlib.sha256(json.dumps(split_payload, sort_keys=True).encode()).hexdigest()
    print(f'patients selected/train/val/test: {len(chosen)}/{len(fit_pids)}/{len(val_pids)}/{len(test_pids)}', flush=True)
    loaders = [DataLoader((RandomPatchImages if i == 0 else CachedImages)(a.cache, s), batch_size=a.batch_size, shuffle=i == 0, num_workers=a.workers, pin_memory=True, generator=torch.Generator().manual_seed(a.seed + i)) for i, s in enumerate((train, val, test))]
    print('split images:', len(train), len(val), len(test), 'train patches/epoch', len(loaders[0].dataset), flush=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device:', dev, flush=True)
    arch_name = 'StudentUNet_VeryLight4'
    student = ns[arch_name]().to(dev)
    teacher = None
    disc = None
    print('Half-width network parameters:', sum((p.numel() for p in student.parameters())), flush=True)
    if a.method in ('takd', 'robust'):
        ck = torch.load(a.teacher_checkpoint, map_location='cpu', weights_only=False)
        print('teacher checkpoint keys:', list(ck)[:10], flush=True)
        if ck.get('experiment') != 'halfwidth_2d_patch64_stride32':
            raise ValueError('Need a freshly trained halfwidth patch Teacher')
        teacher_args = ck.get('args', {})
        if teacher_args.get('method') != 'teacher' or teacher_args.get('noise_std', 0) != 0:
            raise ValueError('A teacher trained on clean inputs is required.')
        if ck.get('split_sha256') != split_hash:
            raise ValueError('Teacher split does not match current split.')
        if bool(teacher_args.get('cache')) != bool(a.cache):
            raise ValueError('Teacher reconstruction task does not match current task.')
        teacher = ns['TeacherUNet']().to(dev)
        teacher.load_state_dict(ck.get('model_state_dict', ck.get('state_dict', ck)))
        teacher.eval().requires_grad_(False)
    opt = torch.optim.Adam(list(student.parameters()) + [], lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs - 1, eta_min=1e-05)
    a.variant = variant
    out = a.output / variant / f'fold_{a.fold}' / f'seed_{a.seed}'
    out.mkdir(parents=True, exist_ok=False)
    hist = []
    best = float('inf')
    best_epoch = 0
    if a.method == 'takd':
        assistant = ns['StudentUNet_VeryLight']().to(dev)
        aopt = torch.optim.Adam(assistant.parameters(), lr=a.lr)
        asched = torch.optim.lr_scheduler.CosineAnnealingLR(aopt, T_max=a.epochs - 1, eta_min=1e-05)
        ah = []
        abest = float('inf')
        assistant_best_epoch = 0
        for e in range(1, a.epochs + 1):
            assistant.train()
            al = []
            for x, y in loaders[0]:
                x = x.to(dev)
                y = y.to(dev)
                aopt.zero_grad()
                with torch.no_grad():
                    t = teacher(x)
                z = assistant(x)
                value = 0.5 * F.mse_loss(z, y) + 0.5 * F.mse_loss(z, t)
                value.backward()
                aopt.step()
                al.append(value.item())
            am = evaluate(assistant, loaders[1], dev)
            asched.step()
            ah.append({'epoch': e, 'train_loss': float(np.mean(al)), **{'val_' + k: v for k, v in am.items()}})
            if am['mse'] < abest:
                abest = am['mse']
                assistant_best_epoch = e
                torch.save({'state_dict': assistant.state_dict(), 'epoch': e}, out / 'assistant_best.pt')
            print(f"assistant epoch {e}/{a.epochs} val_mse={am['mse']:.6f}", flush=True)
        with (out / 'assistant_history.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=ah[0])
            w.writeheader()
            w.writerows(ah)
        assistant.load_state_dict(torch.load(out / 'assistant_best.pt', map_location=dev, weights_only=False)['state_dict'])
        assistant.eval().requires_grad_(False)
        teacher = assistant
        for i, loader in enumerate(loaders):
            loader.generator.manual_seed(a.seed + i)
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        torch.cuda.manual_seed_all(a.seed)
    init_hash = hashlib.sha256(b''.join((x.detach().cpu().numpy().tobytes() for x in student.parameters()))).hexdigest()
    print('INIT', init_hash, flush=True)
    for epoch in range(1, a.epochs + 1):
        lr = opt.param_groups[0]['lr']
        fallback = torch.zeros((), device=dev)
        print('LR', epoch, lr, flush=True)
        student.train()
        losses = []
        dl = []
        ws = []
        for bi, (x, y) in enumerate(loaders[0]):
            if bi == 0:
                print('BATCH', epoch, hashlib.sha256(x.numpy().tobytes() + y.numpy().tobytes()).hexdigest(), flush=True)
            x = x.to(dev)
            y = y.to(dev)
            opt.zero_grad()
            pred = student(x)
            hard = F.mse_loss(pred, y)
            if a.method == 'label':
                smooth = F.avg_pool2d(y, 3, 1, 1, count_include_pad=False)
                loss = (1 - a.label_smoothing) * hard + a.label_smoothing * F.mse_loss(pred, smooth)
            elif teacher is None:
                loss = hard
            else:
                with torch.no_grad():
                    t = teacher(x)
                if a.method == 'robust':
                    conf = torch.exp(-(t - y).abs())
                    loss = 0.5 * hard + 0.5 * ((pred - t).square() * conf).sum() / conf.sum().clamp_min(1e-06)
                else:
                    loss = 0.5 * hard + 0.5 * F.mse_loss(pred, t)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        metrics = evaluate(student, loaders[1], dev)
        if epoch < a.epochs:
            sched.step()
        hist.append({'epoch': epoch, 'lr': lr, 'fallback_count': int(fallback.item()), 'train_loss': float(np.mean(losses)), 'train_w_mean': float(np.mean(ws)) if ws else 0.0, 'train_d_loss': float(np.mean(dl)) if dl else 0.0, **{'val_' + k: v for k, v in metrics.items()}})
        if metrics['mse'] < best:
            best = metrics['mse']
            best_epoch = epoch
            state = {'state_dict': student.state_dict(), 'epoch': epoch, 'args': vars(a), 'split_sha256': split_hash, 'experiment': 'halfwidth_2d_patch64_stride32', 'teacher_base': 32, 'student_base': 8, 'patch_size': 64, 'stride': 32}
            torch.save(state, out / 'best.pt')
        print(f"epoch {epoch}/{a.epochs} val_mse={metrics['mse']:.6f} val_psnr={metrics['psnr']:.3f} w_mean={(np.mean(ws) if ws else 0):.4f} d_loss={(np.mean(dl) if dl else 0):.6f}", flush=True)
    student.load_state_dict(torch.load(out / 'best.pt', map_location=dev, weights_only=False)['state_dict'])
    result = evaluate(student, loaders[2], dev)
    result.update({'method': a.method, 'seed': a.seed, 'fold': a.fold, 'patient_count': a.patient_count, 'patient_sampling_seed': a.patient_sampling_seed, 'best_epoch': best_epoch, 'best_val_mse': best, 'split_counts': [len(train), len(val), len(test)], 'teacher_checkpoint': str(a.teacher_checkpoint) if teacher is not None else None, 'split_sha256': split_hash})
    result.update({'task': 'mri_4x_undersampling_reconstruction', 'input_noise_std': 0.0, 'student_arch': arch_name})
    result.update(initial_student_sha256=init_hash, loader_seed=a.seed, selection_metric='val_mse', experiment='halfwidth_2d_patch64_stride32', teacher_base=32, student_base=8, patch_size=64, patches_per_image=4, inference='sliding_window', inference_stride=32)
    if a.method == 'takd':
        result.update({'assistant_best_epoch': assistant_best_epoch, 'assistant_best_val_mse': abest})
    if a.method == 'label':
        result.update({'label_smoothing': a.label_smoothing, 'target_smoothing': 'local 3x3 mean MSE weighted by epsilon', 'evaluation_target': 'original_unsmoothed_reconstruction'})
    if a.method == 'robust':
        result.update(confidence='exp(-abs(T-GT)) normalized over batch', hard_weight=0.5)
    if a.method == 'takd':
        result.update(assistant_arch='StudentUNet_VeryLight', assistant_schedule='cosine')
    result.update(method=variant, schedule='cosine 0.001 to 0.00001 over 100 epochs', disc_schedule=None)
    with (out / 'history.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=hist[0])
        w.writeheader()
        w.writerows(hist)
    result.update(fold_seed=a.seed, validation_seed=a.seed + a.fold)
    (out / 'test_metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(result)
if __name__ == '__main__':
    main()
