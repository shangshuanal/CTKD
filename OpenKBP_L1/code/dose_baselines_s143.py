import argparse
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import dose_multiseed_v4 as core
ROOT = Path('dose_baselines_s143')
LIMIT = core.LIMIT
SPLIT_SHA = core.SPLIT_SHA
LS_EPS = 0.05
SEED_SPECS = {143: (143, 143)}

def digest(path):
    return core.digest(path) if hasattr(core, 'digest') else None

def teacher_dir(seed, fold):
    return Path(f'dose_multiseed_v4_s143/s{seed}/fold{fold}/Teacher')

def assistant_model():
    return core.base.DynUNet(spatial_dims=3, in_channels=13, out_channels=1, filters=[12, 24, 48, 96, 192], kernel_size=[3] * 5, strides=[1, 2, 2, 2, 2], upsample_kernel_size=[2] * 4, norm_name=('INSTANCE', {'affine': True}), deep_supervision=False, res_block=True)

def init_hash(model):
    return core.init_hash(model)

@torch.no_grad()
def predictions_from(builder, checkpoint, tr, cache):
    net = builder().to(device='cuda', memory_format=torch.channels_last_3d)
    ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
    net.load_state_dict(ck['model'])
    net.eval()
    out = {}
    for p in tr:
        x = cache[p][:, :13].cuda().contiguous(memory_format=torch.channels_last_3d)
        out[p] = (net(x) / 1.0).cpu()
    return out

def weighted_robust_soft(z, a):
    """Confidence-weighted composite soft loss.

    a has 16 channels: [0:13 inputs, 13 GT, 14 valid, 15 teacher target].
    confidence = exp(-|T-Y|), computed in the normalized dose units used
    by the training loss.
    """
    y = a[:, 13:14]
    t = a[:, 15:16]
    valid = a[:, 14:15]
    conf = torch.exp(-(t - y).abs())
    err = z - t

    def wmean(v, m):
        return ((v * m).sum((2, 3, 4)) / m.sum((2, 3, 4)).clamp_min(1e-06)).mean()
    mae = wmean(err.abs(), valid * conf)
    grad = 0.0
    for dim in (2, 3, 4):
        pair = valid.narrow(dim, 0, 127) * valid.narrow(dim, 1, 127)
        cpair = 0.5 * (conf.narrow(dim, 0, 127) + conf.narrow(dim, 1, 127))
        grad = grad + wmean(err.diff(dim=dim).abs(), pair * cpair) / 3
    wmasks = a[:, 1:11] * valid * conf
    count = wmasks.sum((2, 3, 4))
    by_roi = (err.abs() * wmasks).sum((2, 3, 4)) / count.clamp_min(1e-06)
    roi = (by_roi / (count > 0).sum(1, keepdim=True).clamp_min(1)).sum(1).mean()
    return mae + 0.2 * grad + 0.3 * roi

def config_for(seed, fold, method, order_seed, init_seed, extra=None):
    cfg = {'seed': seed, 'fold': fold, 'method': method, 'split_sha': SPLIT_SHA, 'init_seed': init_seed, 'order_seed': order_seed, 'aug_seed': 1000 * order_seed, 'epochs': 100, 'batch': 2, 'limit': LIMIT, 'script': core.digest(__file__)}
    if extra:
        cfg.update(extra)
    return cfg

def train_stage(seed, fold, method, out, tr, va, cache, items, init_seed, order_seed, model_builder, loss_mode, targets=None, expected_init=None, save_epochs=True, extra_config=None):
    out.mkdir(parents=True, exist_ok=True)
    cfg = config_for(seed, fold, method, order_seed, init_seed, extra_config)
    if (out / 'config.json').exists():
        assert core.jread(out / 'config.json') == cfg, (out, 'config mismatch')
    else:
        core.write(out / 'config.json', cfg)
    torch.manual_seed(init_seed)
    model = model_builder().to(device='cuda', memory_format=torch.channels_last_3d)
    init = init_hash(model)
    if expected_init is not None:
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
    for ep in range(len(hist) + 1, 101):
        start = time.monotonic()
        order = tr.copy()
        random.Random(order_seed + ep).shuffle(order)
        rng = random.Random(1000 * order_seed + ep)
        model.train()
        logs = []
        for j in range(0, 160, 2):
            step = (ep - 1) * 80 + j // 2
            rate = core.plus.lr(step, 400, 8000)
            opt.param_groups[0]['lr'] = rate
            batch = []
            for p in order[j:j + 2]:
                a = cache[p].cuda()
                if targets is not None:
                    a = torch.cat([a, targets[p].cuda()], 1)
                batch.append(core.plus.translate(a, tuple((rng.randint(-2, 2) for _ in range(3)))))
            a = torch.cat(batch)
            opt.zero_grad(set_to_none=True)
            z = model(a[:, :13].contiguous(memory_format=torch.channels_last_3d))
            if loss_mode == 'ls':
                hard = core.plus.losses(z, a)[0]
                y = a[:, 13:14]
                smooth = F.avg_pool3d(y, 3, stride=1, padding=1, count_include_pad=False)
                a_s = a.clone()
                a_s[:, 13:14] = smooth
                soft = core.plus.losses(z, a_s)[0]
                loss = (1.0 - LS_EPS) * hard + LS_EPS * soft
            else:
                hard = core.plus.losses(z, a)[0]
                if loss_mode == 'kd':
                    soft = core.plus.losses(z, torch.cat([a[:, :13], a[:, 15:16], a[:, 14:15]], 1))[0]
                    loss = 0.5 * hard + 0.5 * soft
                elif loss_mode == 'robust':
                    loss = 0.5 * hard + 0.5 * weighted_robust_soft(z, a)
                else:
                    raise ValueError(loss_mode)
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
                rates.append(core.base.gamma(pred, items[p]))
                maes.append(float((pred - items[p][1].cuda()).abs()[a[:, 14:15] > 0].mean()))
        assert len(rates) == 80 and all((0 <= v <= 100 for v in rates))
        rec = {'epoch': ep, 'n': 80, 'gamma': float(np.mean(rates)), 'mae_gy': float(np.mean(maes)), 'lr': rate, 'loss': float(np.mean(logs)), 'seconds': round(time.monotonic() - start, 2)}
        snapshot = {'model': model.state_dict(), 'rec': rec}
        if save_epochs:
            core.base.save(snapshot, out / f'epoch_{ep:03d}.pt')
        core.write(out / f'epoch_{ep:03d}.json', {'gamma': rates, 'mae_gy': maes})
        if not hist or rec['gamma'] > max((h['gamma'] for h in hist)):
            core.base.save(snapshot, out / 'best_raw.pt')
        if rec['mae_gy'] <= LIMIT and rec['gamma'] > max((h['gamma'] for h in hist if h['mae_gy'] <= LIMIT), default=-1):
            core.base.save(snapshot, out / 'best.pt')
        if not hist or rec['mae_gy'] < min((h['mae_gy'] for h in hist)):
            core.base.save(snapshot, out / 'best_mae.pt')
        hist.append(rec)
        core.base.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'hist': hist, 'init': init}, last)
        core.write(out / 'history.json', hist)
        print(method, rec, flush=True)
    safe = [h for h in hist if h['mae_gy'] <= LIMIT]
    result = {'raw': max(hist, key=lambda h: h['gamma']), 'screened': max(safe, key=lambda h: h['gamma']) if safe else None, 'last': hist[-1]}
    core.write(out / 'results.json', result)
    return result

def run_seed(seed, folds, epochs):
    init_seed, order_seed = SEED_SPECS[seed]
    torch.manual_seed(init_seed)
    reference = init_hash(core.wide.student())
    results = {}
    for fold in folds:
        print('START', seed, fold, flush=True)
        tr, va, cache, items, _ = core.fold_data(fold)
        td = teacher_dir(seed, fold)
        teacher_ck = td / 'best.pt'
        if not teacher_ck.exists():
            teacher_ck = td / 'best_raw.pt'
        teacher_targets = predictions_from(core.plus.teacher, teacher_ck, tr, cache)
        seed_root = ROOT / f's{seed}' / f'fold{fold}'
        fold_results = {}
        fold_results['Teacher'] = {'path': str(td / 'best.pt'), 'digest': core.digest(td / 'best.pt')}
        out_ls = seed_root / 'LS'
        fold_results['LS'] = train_stage(seed, fold, 'LS', out_ls, tr, va, cache, items, init_seed, order_seed, core.wide.student, 'ls', None, reference, True, {'loss': '0.95*L_base(S,Y)+0.05*L_base(S,AvgPool3x3x3(Y))', 'label_smoothing': LS_EPS})
        core.write(seed_root / 'results.json', fold_results)
        print('DONE', seed, fold, 'LS', flush=True)
        out_robust = seed_root / 'Robust'
        fold_results['Robust'] = train_stage(seed, fold, 'Robust', out_robust, tr, va, cache, items, init_seed, order_seed, core.wide.student, 'robust', teacher_targets, reference, True, {'loss': '0.5*L_base(S,Y)+0.5*confidence_weighted_L_base(S,T)', 'confidence': 'exp(-abs(T-Y)) on normalized dose', 'teacher': core.digest(teacher_ck)})
        core.write(seed_root / 'results.json', fold_results)
        print('DONE', seed, fold, 'Robust', flush=True)
        out_assistant = seed_root / 'TA' / 'Assistant'
        fold_results['TA_Assistant'] = train_stage(seed, fold, 'TA_Assistant', out_assistant, tr, va, cache, items, init_seed, order_seed, assistant_model, 'kd', teacher_targets, None, False, {'role': 'Assistant', 'loss': '0.5*L_base(S,Y)+0.5*L_base(S,T)', 'teacher': core.digest(teacher_ck), 'filters': [12, 24, 48, 96, 192]})
        core.write(seed_root / 'results.json', fold_results)
        assistant_ck = out_assistant / 'best.pt'
        if not assistant_ck.exists():
            assistant_ck = out_assistant / 'best_raw.pt'
        assistant_targets = predictions_from(assistant_model, assistant_ck, tr, cache)
        out_ta = seed_root / 'TA' / 'Student'
        fold_results['TA_Student'] = train_stage(seed, fold, 'TA_Student', out_ta, tr, va, cache, items, init_seed, order_seed, core.wide.student, 'kd', assistant_targets, reference, True, {'role': 'Student', 'loss': '0.5*L_base(S,Y)+0.5*L_base(S,T_A)', 'assistant': core.digest(assistant_ck)})
        core.write(seed_root / 'results.json', fold_results)
        print('DONE', seed, fold, 'TA', flush=True)
        results[str(fold)] = fold_results
        core.write(ROOT / f's{seed}' / 'results.json', results)
        del cache, items, teacher_targets, assistant_targets
        torch.cuda.empty_cache()
    core.write(ROOT / f's{seed}' / 'done.json', {'seed': seed, 'folds': folds})
    return results
