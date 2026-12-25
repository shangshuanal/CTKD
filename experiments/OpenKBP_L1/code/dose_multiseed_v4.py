import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import rescos as base
from teacher_plus_f1 import train as plus
import student_wide_v3_f2 as wide
import ctkd_v4_f2 as v4
DEFAULT_ROOT = Path('dose_multiseed_v4')
SPLIT_SHA = '9102b61664ad70f4900d7fc9e1f41ea59e6bfc0018528d6f2c93fc23d9a7bf91'
RESCO_SHA = '2da59a57da640247de5dba3adec96efd212097bb85ef5e35899230bf43f2db01'
TEACHER_TRAIN_SHA = 'fb3dc60eae7de2e8dc1ab1872b747fff4b410bdd8828ce320f506223bdcb443e'
CTKD_V3_SHA = 'd8b60280dcceec4ae7067559ddfd287e7224010b828e8fe52ddb22180739ece3'
LIMIT = wide.LIMIT
EPOCHS = 100

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def jread(path):
    return json.loads(Path(path).read_text())

def write(path, data):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)

def init_hash(model):
    return hashlib.sha256(b''.join((p.detach().cpu().numpy().tobytes() for p in model.parameters()))).hexdigest()

def check_code():
    assert digest('rescos.py') == RESCO_SHA
    assert digest('teacher_plus_f1/train.py') == TEACHER_TRAIN_SHA
    assert digest('ctkd_v3_f1.py') == CTKD_V3_SHA
    manifest = jread('rescos_T1_b2/splits.json')
    assert hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() == SPLIT_SHA
    return manifest

def fold_data(fold):
    manifest = jread('rescos_T1_b2/splits.json')
    tr, va = base.splits(Path('provided-data'))[fold - 1]
    assert [p.name for p in tr] == manifest[fold - 1]['train']
    assert [p.name for p in va] == manifest[fold - 1]['validation']
    assert len(tr) == 160 and len(va) == 80 and (not set(tr) & set(va))
    cache, items = ({}, {})
    values = [[] for _ in range(10)]
    for i, p in enumerate(tr + va):
        a = base.load(p)
        cache[p] = plus.prepare(a)
        if p in va:
            items[p] = a
        else:
            for k, idx in enumerate(a[3]):
                if len(idx):
                    doses = a[1].numpy().ravel()[idx]
                    values[k].append((float(doses.min()), float(doses.max())))
        if (i + 1) % 40 == 0:
            print('prepared', fold, i + 1, '/', len(tr) + len(va), flush=True)
    ranges = [np.mean(v, axis=0).tolist() for v in values]
    assert np.isfinite(ranges).all()
    return (tr, va, cache, items, ranges)

def teacher_config(seed, fold, root):
    return {'seed': seed, 'fold': fold, 'split_sha': SPLIT_SHA, 'arch': 'teacher_plus', 'epochs': EPOCHS, 'batch': 2, 'limit': LIMIT, 'order_seed': seed, 'aug_seed': 1000 * seed, 'checkpoint_policy': 'last/best only; per-epoch gamma JSON', 'script': digest(__file__)}

def train_teacher(seed, fold, tr, va, cache, items, root, epochs, smoke):
    out = root / f's{seed}' / f'fold{fold}' / 'Teacher'
    out.mkdir(parents=True, exist_ok=True)
    cfg = teacher_config(seed, fold, root)
    cfg.update(epochs=epochs)
    if (out / 'config.json').exists():
        assert jread(out / 'config.json') == cfg, (out, 'config mismatch')
    else:
        write(out / 'config.json', cfg)
    torch.manual_seed(seed)
    model = plus.teacher().to(device='cuda', memory_format=torch.channels_last_3d)
    init = init_hash(model)
    print('Teacher', 'seed', seed, 'fold', fold, 'params', sum((p.numel() for p in model.parameters())), 'init', init, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0002, eps=1e-07, weight_decay=0.0001)
    hist = []
    last = out / 'last.pt'
    if last.exists():
        ck = torch.load(last, map_location='cpu', weights_only=True)
        assert ck['init'] == init
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        hist = ck['hist']
    for ep in range(len(hist) + 1, epochs + 1):
        start = time.monotonic()
        order = tr.copy()
        random.Random(seed + ep).shuffle(order)
        rng = random.Random(1000 * seed + ep)
        model.train()
        logs = []
        for j in range(0, 160, 2):
            step = (ep - 1) * 80 + j // 2
            rate = plus.lr(step, 400, 8000)
            opt.param_groups[0]['lr'] = rate
            a = torch.cat([plus.translate(cache[p], tuple((rng.randint(-2, 2) for _ in range(3)))) for p in order[j:j + 2]]).cuda()
            opt.zero_grad(set_to_none=True)
            z = model(a[:, :13].contiguous(memory_format=torch.channels_last_3d))
            vals = plus.losses(z, a)
            assert torch.isfinite(vals[0])
            vals[0].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            opt.step()
            logs.append(vals[0].item())
            if ep == 1 and j == 0:
                print('Teacher first_batch', logs[-1], flush=True)
        rates, maes, pmins, pmaxs = ([], [], [], [])
        with torch.no_grad():
            for p in va:
                pred = model(cache[p][:, :13].cuda().contiguous(memory_format=torch.channels_last_3d)) * 70
                rates.append(base.gamma(pred, items[p]))
                y = items[p][1].to(pred.device)
                idx = torch.as_tensor(items[p][4], dtype=torch.long, device=pred.device)
                maes.append(float((pred.flatten()[idx] - y.flatten()[idx]).abs().mean()))
                pmins.append(float(pred.min()))
                pmaxs.append(float(pred.max()))
        assert len(rates) == 80 and all((0 <= x <= 100 for x in rates))
        rec = {'epoch': ep, 'gamma': float(np.mean(rates)), 'mae_gy': float(np.mean(maes)), 'n': 80, 'lr': rate, 'loss': float(np.mean(logs)), 'seconds': round(time.monotonic() - start, 2), 'pred_min': float(min(pmins)), 'pred_max': float(max(pmaxs))}
        snapshot = {'model': model.state_dict(), 'rec': rec}
        write(out / f'epoch_{ep:03d}.json', {'gamma': rates, 'mae_gy': maes})
        if not hist or rec['gamma'] > max((h['gamma'] for h in hist)):
            base.save(snapshot, out / 'best_raw.pt')
        if rec['mae_gy'] <= LIMIT and rec['gamma'] > max((h['gamma'] for h in hist if h['mae_gy'] <= LIMIT), default=-1):
            base.save(snapshot, out / 'best.pt')
        if not hist or rec['mae_gy'] < min((h['mae_gy'] for h in hist)):
            base.save(snapshot, out / 'best_mae.pt')
        hist.append(rec)
        base.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'hist': hist, 'init': init}, last)
        write(out / 'history.json', hist)
        print('Teacher', rec, flush=True)
    safe = [r for r in hist if r['mae_gy'] <= LIMIT]
    result = {'raw': max(hist, key=lambda r: r['gamma']), 'screened': max(safe, key=lambda r: r['gamma']) if safe else None, 'last': hist[-1]}
    write(out / 'results.json', result)
    if smoke and (not (out / 'best.pt').exists()):
        print('SMOKE: no safe teacher epoch; best_raw will be used', flush=True)
    return out

@torch.no_grad()
def make_targets(seed, fold, tr, cache, ranges, teacher_dir, axis, smoke):
    ck_path = teacher_dir / ('best.pt' if (teacher_dir / 'best.pt').exists() or not smoke else 'best_raw.pt')
    ck = torch.load(ck_path, map_location='cpu', weights_only=True)
    net = plus.teacher().to(device='cuda', memory_format=torch.channels_last_3d)
    net.load_state_dict(ck['model'])
    net.eval()
    point = v4.make_pointwise()
    kd_targets, v4_targets, rows = ({}, {}, [])
    for i, p in enumerate(tr):
        a = cache[p].cuda()
        x = a[:, :13].contiguous(memory_format=torch.channels_last_3d)
        valid = a[:, 14:15] > 0
        t = net(x) * 70
        item = base.load(p)
        y = item[1].cuda()
        idx = torch.as_tensor(item[4], device='cuda', dtype=torch.long)
        idx = idx[y.flatten()[idx] >= 0.1 * y.flatten()[idx].max()]
        ok = point(t, item)
        raw_gamma = float(ok.float().mean() * 100)
        assert abs(raw_gamma - base.gamma(t, item)) < 0.001
        fail = idx[~ok]
        delta = y - t
        z = wide.v3.correct_v3(t, y, x, ranges, valid)
        gate = torch.zeros_like(valid)
        gate.flatten()[fail] = True
        fusion = (z - t) * gate
        change = delta.sign() * torch.minimum(delta.abs(), 2 * fusion.abs())
        assert (change * delta >= 0).all() and torch.isfinite(change).all()
        target = t + change
        assert torch.isfinite(target).all()
        kd_targets[p] = (t / 70).cpu()
        v4_targets[p] = (target / 70).cpu()
        rows.append({'case': p.name, 'raw_gamma': raw_gamma, 'v4_gamma': float(point(target, item).float().mean() * 100), 'target_mae': float((target - y).abs()[valid].mean()), 'changed_voxels': int((change != 0).sum())})
        if (i + 1) % 20 == 0:
            print('target', seed, fold, i + 1, '/', len(tr), flush=True)
    audit = {'n': len(rows), 'teacher_epoch': int(ck['rec']['epoch']), 'raw_gamma': float(np.mean([r['raw_gamma'] for r in rows])), 'v4_target_gamma': float(np.mean([r['v4_gamma'] for r in rows])), 'v4_target_mae': float(np.mean([r['target_mae'] for r in rows])), 'mean_changed_voxels': float(np.mean([r['changed_voxels'] for r in rows]))}
    print('target audit', seed, fold, audit, flush=True)
    write(axis / 'target_audit.json', audit)
    write(axis / 'target_cases.json', rows)
    return (kd_targets, v4_targets, audit)

def student_config(seed, fold, method, teacher_dir, root, epochs, smoke):
    return {'seed': seed, 'fold': fold, 'method': method, 'split_sha': SPLIT_SHA, 'arch': 'DynUNet_wide', 'filters': wide.FILTERS, 'epochs': epochs, 'batch': 2, 'limit': LIMIT, 'alpha': 0.5, 'T': 1, 'order_seed': seed, 'aug_seed': 1000 * seed, 'teacher': digest(teacher_dir / 'best.pt') if (teacher_dir / 'best.pt').exists() else digest(teacher_dir / 'best_raw.pt'), 'teacher_epoch': int(torch.load(teacher_dir / ('best.pt' if (teacher_dir / 'best.pt').exists() or not smoke else 'best_raw.pt'), map_location='cpu', weights_only=True)['rec']['epoch']), 'script': digest(__file__)}

def train_student(seed, fold, method, tr, va, cache, items, targets, teacher_dir, out, root, epochs, expected_init, smoke):
    out.mkdir(parents=True, exist_ok=True)
    cfg = student_config(seed, fold, method, teacher_dir, root, epochs, smoke)
    if method == 'KD':
        cfg['soft_target'] = 'raw_teacher'
    elif method == 'CTKD':
        cfg['soft_target'] = 'v4_gamma_gated'
        cfg['lambda'] = 2.0
    if (out / 'config.json').exists():
        assert jread(out / 'config.json') == cfg, (out, 'config mismatch')
    else:
        write(out / 'config.json', cfg)
    torch.manual_seed(seed)
    model = wide.student().to(device='cuda', memory_format=torch.channels_last_3d)
    init = init_hash(model)
    assert init == expected_init, (method, init, expected_init)
    print(method, 'seed', seed, 'fold', fold, 'params', sum((p.numel() for p in model.parameters())), 'init', init, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0002, eps=1e-07, weight_decay=0.0001)
    hist = []
    last = out / 'last.pt'
    if last.exists():
        ck = torch.load(last, map_location='cpu', weights_only=True)
        assert ck['init'] == init
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        hist = ck['hist']
    for ep in range(len(hist) + 1, epochs + 1):
        start = time.monotonic()
        order = tr.copy()
        random.Random(seed + ep).shuffle(order)
        rng = random.Random(1000 * seed + ep)
        model.train()
        logs = []
        for j in range(0, 160, 2):
            step = (ep - 1) * 80 + j // 2
            rate = plus.lr(step, 400, 8000)
            opt.param_groups[0]['lr'] = rate
            batch = []
            for p in order[j:j + 2]:
                a = cache[p].cuda()
                if targets is not None:
                    a = torch.cat([a, targets[p].cuda()], 1)
                batch.append(plus.translate(a, tuple((rng.randint(-2, 2) for _ in range(3)))))
            a = torch.cat(batch)
            opt.zero_grad(set_to_none=True)
            z = model(a[:, :13].contiguous(memory_format=torch.channels_last_3d))
            hard = plus.losses(z, a)[0]
            loss = hard
            if targets is not None:
                soft = plus.losses(z, torch.cat([a[:, :13], a[:, 15:16], a[:, 14:15]], 1))[0]
                loss = 0.5 * hard + 0.5 * soft
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            opt.step()
            logs.append(loss.item())
            if ep == 1 and j == 0:
                print(method, 'first_batch', logs[-1], flush=True)
        rates, maes = ([], [])
        with torch.no_grad():
            for p in va:
                a = cache[p].cuda()
                pred = model(a[:, :13].contiguous(memory_format=torch.channels_last_3d)) * 70
                rates.append(base.gamma(pred, items[p]))
                maes.append(float((pred - items[p][1].cuda()).abs()[a[:, 14:15] > 0].mean()))
        assert len(rates) == 80 and all((0 <= v <= 100 for v in rates))
        rec = {'epoch': ep, 'n': 80, 'gamma': float(np.mean(rates)), 'mae_gy': float(np.mean(maes)), 'lr': rate, 'loss': float(np.mean(logs)), 'seconds': round(time.monotonic() - start, 2)}
        snapshot = {'model': model.state_dict(), 'rec': rec}
        base.save(snapshot, out / f'epoch_{ep:03d}.pt')
        write(out / f'epoch_{ep:03d}.json', {'gamma': rates, 'mae_gy': maes})
        if not hist or rec['gamma'] > max((h['gamma'] for h in hist)):
            base.save(snapshot, out / 'best_raw.pt')
        if rec['mae_gy'] <= LIMIT and rec['gamma'] > max((h['gamma'] for h in hist if h['mae_gy'] <= LIMIT), default=-1):
            base.save(snapshot, out / 'best.pt')
        if not hist or rec['mae_gy'] < min((h['mae_gy'] for h in hist)):
            base.save(snapshot, out / 'best_mae.pt')
        hist.append(rec)
        base.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'hist': hist, 'init': init}, last)
        write(out / 'history.json', hist)
        print(method, rec, flush=True)
    safe = [h for h in hist if h['mae_gy'] <= LIMIT]
    result = {'raw': max(hist, key=lambda h: h['gamma']), 'screened': max(safe, key=lambda h: h['gamma']) if safe else None, 'last': hist[-1]}
    write(out / 'results.json', result)
    return result

def run_seed(seed, folds, root, epochs, smoke):
    results = {}
    for fold in folds:
        print('START', seed, fold, flush=True)
        tr, va, cache, items, ranges = fold_data(fold)
        teacher_dir = train_teacher(seed, fold, tr, va, cache, items, root, epochs, smoke)
        teacher_best = teacher_dir / ('best.pt' if (teacher_dir / 'best.pt').exists() or not smoke else 'best_raw.pt')
        torch.manual_seed(seed)
        reference = init_hash(wide.student())
        kd_targets, v4_targets, target_audit = make_targets(seed, fold, tr, cache, ranges, teacher_dir, teacher_dir, smoke)
        fold_result = {'seed': seed, 'fold': fold, 'teacher': jread(teacher_dir / 'results.json'), 'target_audit': target_audit}
        method_specs = [('Student', None), ('KD', kd_targets), ('CTKD', v4_targets)]
        for method, targets in method_specs:
            out = root / f's{seed}' / f'fold{fold}' / method
            rec = train_student(seed, fold, method, tr, va, cache, items, targets, teacher_dir, out, root, epochs, reference, smoke)
            fold_result[method] = rec
            write(root / f's{seed}' / f'fold{fold}' / 'results.json', fold_result)
            print('DONE', seed, fold, method, flush=True)
        results[str(fold)] = fold_result
        write(root / f's{seed}' / 'results.json', results)
        del cache, items, kd_targets, v4_targets
        torch.cuda.empty_cache()
    write(root / f's{seed}' / 'done.json', {'seed': seed, 'folds': folds})
    return results
