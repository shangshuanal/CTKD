from __future__ import annotations
import argparse, csv, hashlib, json, random
import pathlib
import pickle
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
VALIDATE_EVERY = 5
VALIDATION_BATCH_SIZE = 4

class _CheckpointUnpickler(pickle.Unpickler):

    def find_class(self, module, name):
        if module == 'pathlib._local' and name in {'Path', 'WindowsPath', 'PosixPath', 'PurePath', 'PureWindowsPath', 'PurePosixPath'}:
            return getattr(pathlib, name)
        return super().find_class(module, name)

class _CheckpointPickle:
    Unpickler = _CheckpointUnpickler
    load = staticmethod(pickle.load)

def load_checkpoint(path, map_location='cpu'):
    return torch.load(path, map_location=map_location, pickle_module=_CheckpointPickle, weights_only=False)

def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)

def core(m):
    return m.module if isinstance(m, nn.DataParallel) else m

def files_by_slice(folder):
    fs = list(folder.glob('*.npy'))
    out = {}
    for f in fs:
        try:
            sid = int(f.stem)
        except ValueError:
            continue
        if sid in out:
            raise ValueError(f'{folder}: duplicate slice id {sid}')
        out[sid] = f
    if not out or sorted(out) != list(range(len(out))):
        raise ValueError(f'{folder}: slice filenames must be continuous 0..N-1; got {len(out)}')
    return out

def patient_dirs(root):
    """Find NPY-containing directories recursively, ignoring split folder names."""
    found = {}
    duplicates = {}
    for f in root.rglob('*.npy'):
        folder = f.parent
        pid = folder.name
        if pid in found and found[pid] != folder:
            duplicates.setdefault(pid, {found[pid]})
            duplicates[pid].add(folder)
        else:
            found[pid] = folder
    if duplicates:
        examples = {k: [str(x) for x in v] for k, v in list(duplicates.items())[:5]}
        raise ValueError(f'Duplicate CBCT patient folder names across splits: {examples}')
    return found

def downsample_ct_512_to_256(img, path):
    img = np.asarray(img, dtype=np.float32)
    if img.shape == (512, 512):
        img = img.reshape(256, 2, 256, 2).mean(axis=(1, 3))
    elif img.shape != (256, 256):
        raise ValueError(f'{path}: CT out_img must be 512x512 (or already 256x256), got {img.shape}')
    return img

def load_case_volume(cbct_folder, ct_folder):
    cbct_files = files_by_slice(cbct_folder)
    ct_files = files_by_slice(ct_folder)
    if sorted(cbct_files) != sorted(ct_files):
        raise ValueError(f'Slice ID mismatch for patient {cbct_folder.name}: CBCT={len(cbct_files)}, CT={len(ct_files)}')
    xs, ys = ([], [])
    for sid in sorted(cbct_files):
        cp, tp = (cbct_files[sid], ct_files[sid])
        cd = np.load(cp, allow_pickle=True).item()
        td = np.load(tp, allow_pickle=True).item()
        if not isinstance(cd, dict) or 'in_img' not in cd:
            raise ValueError(f'{cp}: expected dict containing in_img')
        if not isinstance(td, dict) or 'out_img' not in td:
            raise ValueError(f'{tp}: expected dict containing out_img')
        if int(cd.get('slice_id', sid)) != sid or int(td.get('slice_id', sid)) != sid:
            raise ValueError(f'Slice ID metadata mismatch for patient {cbct_folder.name}, slice {sid}')
        x = np.asarray(cd['in_img'], dtype=np.float32)
        y = downsample_ct_512_to_256(td['out_img'], tp)
        if x.shape != (256, 256):
            raise ValueError(f'{cp}: CBCT in_img must be 256x256, got {x.shape}')
        xs.append(x)
        ys.append(y)
    x, y = (np.stack(xs), np.stack(ys))
    if x.shape != y.shape or x.ndim != 3:
        raise ValueError(f'Paired volume shape mismatch: CBCT {x.shape}, CT {y.shape}')
    return (np.clip(x, 0, 1), np.clip(y, 0, 1))

class VolumePatches(Dataset):

    def __init__(self, records, patch=(32, 128, 128), patches_per_case=8, augment=True):
        self.records = list(records)
        self.patch = tuple(patch)
        self.ppc = patches_per_case
        self.augment = augment
        self.cache_key = None
        self.cache = None

    def __len__(self):
        return len(self.records) * self.ppc

    def __getitem__(self, i):
        record = self.records[i // self.ppc]
        key = record[0]
        if key != self.cache_key:
            self.cache = load_case_volume(record[1], record[2])
            self.cache_key = key
        x, y = self.cache
        z, h, w = x.shape
        pz, py, px = self.patch
        starts = [random.randint(0, max(0, n - p)) for n, p in zip((z, h, w), self.patch)]
        slices = tuple((slice(s, min(s + p, n)) for s, p, n in zip(starts, self.patch, (z, h, w))))
        x = x[slices]
        y = y[slices]
        pad = [(0, max(0, p - a)) for p, a in zip(self.patch, x.shape)]
        x = np.pad(x, pad, mode='edge')
        y = np.pad(y, pad, mode='edge')
        if self.augment:
            for axis in range(3):
                if random.random() < 0.5:
                    x = np.flip(x, axis).copy()
                    y = np.flip(y, axis).copy()
        return (torch.from_numpy(x[None].copy()), torch.from_numpy(y[None].copy()))

class Block3D(nn.Module):

    def __init__(self, a, b):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(a, b, 3, padding=1, bias=False), nn.InstanceNorm3d(b, affine=True), nn.LeakyReLU(0.01, inplace=True), nn.Conv3d(b, b, 3, padding=1, bias=False), nn.InstanceNorm3d(b, affine=True), nn.LeakyReLU(0.01, inplace=True))

    def forward(self, x):
        return self.net(x)
ASSISTANT_BASE = 4

class UNet3D(nn.Module):
    """Original teacher U-Net; module names stay checkpoint-compatible."""

    def __init__(self, base=8):
        super().__init__()
        self.e1 = Block3D(1, base)
        self.e2 = Block3D(base, base * 2)
        self.e3 = Block3D(base * 2, base * 4)
        self.mid = Block3D(base * 4, base * 8)
        self.pool = nn.MaxPool3d(2)
        self.u3 = nn.ConvTranspose3d(base * 8, base * 4, 2, 2)
        self.d3 = Block3D(base * 8, base * 4)
        self.u2 = nn.ConvTranspose3d(base * 4, base * 2, 2, 2)
        self.d2 = Block3D(base * 4, base * 2)
        self.u1 = nn.ConvTranspose3d(base * 2, base, 2, 2)
        self.d1 = Block3D(base * 2, base)
        self.out = nn.Conv3d(base, 1, 1)

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(self.pool(a))
        c = self.e3(self.pool(b))
        m = self.mid(self.pool(c))
        z = self.d3(torch.cat([self.u3(m), c], 1))
        z = self.d2(torch.cat([self.u2(z), b], 1))
        z = self.d1(torch.cat([self.u1(z), a], 1))
        return self.out(z)

@torch.no_grad()
def evaluate(model, records, device, patch=(32, 128, 128), overlap=0.5, batch=1):
    model.eval()
    total_sse = 0.0
    total_n = 0
    case_psnr = []
    pz, py, px = patch
    strides = [max(1, int(p * (1 - overlap))) for p in patch]
    for record in tqdm(records, desc='Sliding-window evaluation', leave=False, unit='case'):
        x, y = load_case_volume(record[1], record[2])
        z, h, w = x.shape
        pred = np.zeros((z, h, w), np.float32)
        weight = np.zeros_like(pred)
        axes = []
        for n, p, s in zip((z, h, w), patch, strides):
            axes.append(sorted(set(list(range(0, max(1, n - p + 1), s)) + [max(0, n - p)])))
        coords = [(zz, yy, xx) for zz in axes[0] for yy in axes[1] for xx in axes[2]]
        for j in range(0, len(coords), batch):
            bc = coords[j:j + batch]
            blocks = []
            shapes = []
            for zz, yy, xx in bc:
                block = x[zz:min(z, zz + pz), yy:min(h, yy + py), xx:min(w, xx + px)]
                sh = block.shape
                shapes.append(sh)
                block = np.pad(block, [(0, pz - sh[0]), (0, py - sh[1]), (0, px - sh[2])], mode='edge')
                blocks.append(block)
            q = model(torch.from_numpy(np.stack(blocks)[:, None]).to(device)).float().cpu().numpy()[:, 0]
            for k, (zz, yy, xx) in enumerate(bc):
                sz, sy, sx = shapes[k]
                pred[zz:zz + sz, yy:yy + sy, xx:xx + sx] += q[k, :sz, :sy, :sx]
                weight[zz:zz + sz, yy:yy + sy, xx:xx + sx] += 1
        pred = pred / np.maximum(weight, 1)
        diff = pred - y
        sse = float(np.square(diff).sum())
        n = y.size
        total_sse += sse
        total_n += n
        case_psnr.append(10 * np.log10(1.0 / (sse / n + 1e-12)))
    return dict(mse=total_sse / total_n, psnr=float(np.mean(case_psnr)), cases=len(case_psnr), sse=total_sse, voxels=int(total_n), case_psnr=[float(v) for v in case_psnr])

def check(ok, msg):
    if not ok:
        raise SystemExit(msg)
import os, statistics, io, traceback
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'runs_cbct_cv3_heldout_v1'
METHODS = ('teacher',)


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()

def save(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    if path.suffix == '.pt':
        torch.save(obj, tmp)
    elif path.suffix == '.csv':
        with tmp.open('w', encoding='utf-8-sig', newline='') as h:
            w = csv.DictWriter(h, fieldnames=list(obj[0]))
            w.writeheader()
            w.writerows(obj)
    else:
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf8')
    os.replace(tmp, path)

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def fixed(path, obj):
    if path.exists():
        check(read(path) == obj, 'Incompatible settings or split: ' + path.name)
    else:
        save(path, obj)

def split_indices(n, seed):
    outer = np.array_split(np.random.RandomState(seed).permutation(n), 3)
    seen = []
    for fold, test in enumerate(outer, 1):
        rest = np.concatenate([x for i, x in enumerate(outer, 1) if i != fold])
        rest = np.random.RandomState(seed + fold).permutation(rest)
        k = int(np.ceil(0.2 * len(rest)))
        parts = [rest[k:].tolist(), rest[:k].tolist(), test.tolist()]
        check(sorted(sum(parts, [])) == list(range(n)), 'Invalid split')
        seen.extend(parts[2])
        yield (fold, parts)
    check(sorted(seen) == list(range(n)), 'Outer test coverage error')

def model_for(m):
    return UNet3D(base=16)


def fit(m, base, sets, cfg, dev, ref):
    tr, va, te = sets
    folder = lambda name: base / name / ('fold_%d' % cfg['fold'])
    out = folder(m)
    out.mkdir(parents=True, exist_ok=True)
    bestfile = out / 'best.pt'
    last = out / 'last.pt'
    final = out / 'test_metrics.json'
    sig = sha(cfg)
    if final.exists():
        result = read(final)
        check(result['config_hash'] == sig and bestfile.is_file() and (result['method'] == m), 'Completed run mismatch')
        print('SKIP', m, 'completed', flush=True)
        return result
    seed = cfg['seed']
    seed_all(seed)
    model = model_for(m)
    init = hashlib.sha256(b''.join((p.detach().numpy().tobytes() for p in model.parameters()))).hexdigest()
    if ref:
        check(init == ref['init'], 'Initial parameters differ')
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=1e-05)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', patience=8, factor=0.5)
    teacher = None
    patch = tuple(cfg['patch'])
    gen = torch.Generator()
    loader = DataLoader(VolumePatches(tr, patch, cfg['patches_per_case'], True), batch_size=cfg['batch_size'], shuffle=True, num_workers=cfg['workers'], pin_memory=dev.type == 'cuda', generator=gen)
    history = []
    best = float('inf')
    best_ep = 0
    if last.exists():
        state = load_checkpoint(last)
        check(state['config_hash'] == sig and state['method'] == m and (state['init'] == init), 'Resume mismatch')
        model.load_state_dict(state['state_dict'])
        opt.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        history, best, best_ep = (state['history'], state['best'], state['best_ep'])
        del state
    print(m, 'params', sum((p.numel() for p in model.parameters())), 'start', len(history) + 1, 'init', init[:10], flush=True)

    def evaluate_set(records):
        metrics = evaluate(model, records, dev, patch, cfg['overlap'], batch=cfg['inference_batch_size'])
        check(np.isfinite(metrics['mse']) and np.isfinite(metrics['psnr']), 'Invalid evaluation')
        return metrics
    for ep in range(len(history) + 1, cfg['epochs'] + 1):
        es = seed * 100000 + cfg['fold'] * 1000 + ep
        seed_all(es)
        gen.manual_seed(es)
        model.train()
        digest = hashlib.blake2b(digest_size=16)
        losses = []
        ws = []
        ds = []
        lr = opt.param_groups[0]['lr']
        for x, y in loader:
            digest.update(x.numpy())
            digest.update(y.numpy())
            x, y = (x.to(dev, non_blocking=True), y.to(dev, non_blocking=True))
            opt.zero_grad(set_to_none=True)
            pred = model(x)
            hard = F.mse_loss(pred, y)
            loss = hard
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        batch_hash = digest.hexdigest()
        if ref:
            check(batch_hash == ref['hashes'][ep - 1], f'Patch mismatch epoch {ep}')
        vm = {}
        if ep % cfg['validate_every'] == 0 or ep == cfg['epochs']:
            vm = evaluate_set(va)
            scheduler.step(vm['mse'])
            if vm['mse'] < best:
                best, best_ep = (vm['mse'], ep)
                state = dict(method=m, config_hash=sig, config=cfg, epoch=ep, val=vm, state_dict=model.state_dict())
                save(bestfile, state)
            print(f"{m} {ep}/{cfg['epochs']} val PSNR={vm['psnr']:.4f} MSE={vm['mse']:.8f} best={best_ep}", flush=True)
        history.append(dict(epoch=ep, lr=lr, train_loss=float(np.mean(losses)), val_psnr=vm.get('psnr'), val_mse=vm.get('mse'), train_w_mean=float(np.mean(ws)) if ws else None, train_d_loss=float(np.mean(ds)) if ds else None, batch_hash=batch_hash))
        state = dict(method=m, init=init, config_hash=sig, history=history, best=best, best_ep=best_ep, state_dict=model.state_dict(), optimizer=opt.state_dict(), scheduler=scheduler.state_dict())
        save(last, state)
        save(out / 'history.csv', history)
    ck = load_checkpoint(bestfile)
    check(ck['config_hash'] == sig and ck['epoch'] == best_ep and (ck['method'] == m), 'Best checkpoint mismatch')
    model.load_state_dict(ck['state_dict'])
    test = evaluate_set(te)
    result = dict(method=m, seed=seed, fold=cfg['fold'], config_hash=sig, init=init, hashes=[r['batch_hash'] for r in history], config=cfg, best_epoch=best_ep, selection_metric='val_mse', validation=ck['val'], test=test)
    save(final, result)
    print(f"DONE {m} best={best_ep} test PSNR={test['psnr']:.5f} MSE={test['mse']:.8f}", flush=True)
    return result

def summarize():
    rows = []
    for p in sorted(OUT.glob('seed_*/*/fold_*/test_metrics.json')):
        j = read(p)
        t = j['test']
        rows.append(dict(seed=j['seed'], fold=j['fold'], method=j['method'], best_epoch=j['best_epoch'], cases=t['cases'], psnr=t['psnr'], mse=t['mse'], voxels=t['voxels'], sse=t['sse']))
    if not rows:
        return
    save(OUT / 'test_folds.csv', rows)
    summary = []
    for seed, m in sorted(set(((r['seed'], r['method']) for r in rows))):
        g = [r for r in rows if (r['seed'], r['method']) == (seed, m)]
        summary.append(dict(seed=seed, method=m, folds=len(g), cases=sum((r['cases'] for r in g)), mean_fold_psnr=statistics.mean((r['psnr'] for r in g)), mean_fold_mse=statistics.mean((r['mse'] for r in g)), mean_case_psnr=sum((r['cases'] * r['psnr'] for r in g)) / sum((r['cases'] for r in g)), pooled_mse=sum((r['sse'] for r in g)) / sum((r['voxels'] for r in g))))
    save(OUT / 'test_summary.csv', summary)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seeds', type=int, nargs='+', choices=[42, 52, 62], default=[42, 52, 62])
    p.add_argument('--folds', type=int, nargs='+', choices=[1, 2, 3], default=[1, 2, 3])
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--inference-batch-size', type=int, default=4)
    a = p.parse_args()
    check(a.inference_batch_size > 0, 'Invalid inference batch')
    cb = patient_dirs(ROOT / '16')
    ct = {d.name: d for d in (ROOT / '32ViewPairToFull').iterdir() if d.is_dir() and any(d.glob('*.npy'))}
    common = sorted(set(cb) & set(ct))
    check(len(common) >= 100, 'Expected at least 100 matched cases')
    ids = sorted(random.Random(42).sample(common, 100))
    records = [(i, cb[i], ct[i]) for i in ids]
    for i, (_, x, y) in enumerate(records):
        check(files_by_slice(x).keys() == files_by_slice(y).keys(), f'Slice mismatch at cohort index {i}')
    OUT.mkdir(exist_ok=True)
    fixed(OUT / 'cohort.json', dict(n=100, cohort_seed=42, cohort_hash=sha(ids)))
    todo = []
    for seed in dict.fromkeys(a.seeds):
        base = OUT / f'seed_{seed}'
        base.mkdir(exist_ok=True)
        splits = list(split_indices(100, seed))
        fixed(base / 'splits.json', {str(f): dict(zip(['train', 'validation', 'test'], parts)) for f, parts in splits})
        for f, parts in splits:
            if f not in a.folds:
                continue
            cfg = dict(protocol='cv3_heldout_v1', seed=seed, fold=f, split_sha256=sha([ids, parts]), counts=list(map(len, parts)), epochs=100, patch=[32, 128, 128], patches_per_case=8, batch_size=8, workers=8, lr=0.0001, validate_every=5, overlap=0.5, inference_batch_size=a.inference_batch_size, teacher_width=16, student_width=8, student_downsamplings=2, deep_supervision=False, ctkd=dict(sigma=1.0, delta=0.2, padding='reflect', additive_skips=True, alpha=0.5, frequency=False))
            fixed(base / f'config_fold_{f}.json', cfg)
            print(seed, f, 'Train/Val/Test', *cfg['counts'], flush=True)
            todo.append((base, [[records[i] for i in group] for group in parts], cfg))
    if a.check_only:
        return
    dev = torch.device(a.device)
    if dev.type == 'cuda':
        check(torch.cuda.is_available() and (dev.index or 0) < torch.cuda.device_count(), 'CUDA device unavailable')
    for base, sets, cfg in todo:
        print('START seed', cfg['seed'], 'fold', cfg['fold'], dev, flush=True)
        ref = None
        for m in ('teacher',):
            compare = m not in ('teacher', 'assistant')
            j = fit(m, base, sets, cfg, dev, None)
            summarize()
    print('Finished. See test_summary.csv')
if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped. Rerun to resume.')
        raise SystemExit(130)
    except Exception as e:
        loc = traceback.extract_tb(e.__traceback__)[-1]
        reason = 'CUDA out of memory' if 'out of memory' in str(e).lower() else type(e).__name__
        raise SystemExit(f'{reason} at {Path(loc.filename).name} line {loc.lineno}. Case details hidden.')
