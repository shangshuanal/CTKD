"""Clinical dose prediction: 3-fold Teacher / Student / KD / CTKD.

Inputs: CT, PTV, Bladder (3 channels).
Target: sum of 7 beam RTDOSE files (Gy).
Outputs are selected by validation Gamma (3%/3mm). This uses a
CT-derived body mask for the valid region, since no possible-dose mask exists.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from monai.networks.nets import DynUNet


GY = 70.0
TARGET = 128
METHODS = ("teacher", "student", "kd", "ctkd")
STUDENT_FILTERS = {
    "wide": [8, 16, 32, 64],
}


def write_json(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def atomic_save(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def lr_at(step, warm, total, peak=2e-4, end=1e-6):
    if step < warm:
        return peak * (step + 1) / max(1, warm)
    return end + (peak - end) * 0.5 * (
        1.0 + math.cos(math.pi * (step - warm + 1) / max(1, total - warm))
    )


def teacher():
    return DynUNet(
        spatial_dims=3,
        in_channels=3,
        out_channels=1,
        filters=[24, 48, 96, 192, 384],
        kernel_size=[3] * 5,
        strides=[1, 2, 2, 2, 2],
        upsample_kernel_size=[2] * 4,
        norm_name=("INSTANCE", {"affine": True}),
        deep_supervision=False,
        res_block=True,
    )


def student(width="wide"):
    return DynUNet(
        spatial_dims=3,
        in_channels=3,
        out_channels=1,
        filters=STUDENT_FILTERS[width],
        kernel_size=[(3, 3, 5), (3, 3, 5), (3, 3, 1), (3, 3, 1)],
        strides=[1, 2, (2, 2, 1), (2, 2, 1)],
        upsample_kernel_size=[2, (2, 2, 1), (2, 2, 1)],
        norm_name=("INSTANCE", {"affine": True}),
        deep_supervision=False,
        res_block=True,
    )


def load_cache(case_ids, data_dir, meta, valid_thresh):
    cache = {}
    for i, cid in enumerate(case_ids, 1):
        arr = np.load(data_dir / f"{cid}.npz")
        ct = torch.from_numpy(arr["ct"]).float()[None]
        ptv = torch.from_numpy(arr["ptv"]).float()[None]
        bladder = torch.from_numpy(arr["bladder"]).float()[None]
        dose = torch.from_numpy(arr["dose"]).float()[None]
        x = torch.cat([ct, ptv, bladder], 0)
        valid = ((ct > valid_thresh) | (ptv > 0.5) | (bladder > 0.5)).float()
        target = dose / GY
        pack = torch.cat([x, target, valid], 0)
        spacing = meta["cases"][cid]["target_spacing"]
        cache[cid] = {
            "pack": pack,
            "y": dose,
            "spacing_zrc": torch.tensor(
                [spacing[2], spacing[0], spacing[1]], dtype=torch.float32
            ),
        }
        if i % 20 == 0 or i == len(case_ids):
            print("loaded", i, "/", len(case_ids), flush=True)
    return cache


def shift_batch(a, shift):
    out = a
    for dim, d in zip((2, 3, 4), shift):
        nxt = torch.zeros_like(out)
        if d > 0:
            nxt.narrow(dim, d, TARGET - d).copy_(out.narrow(dim, 0, TARGET - d))
        elif d < 0:
            nxt.narrow(dim, 0, TARGET + d).copy_(out.narrow(dim, -d, TARGET + d))
        else:
            nxt.copy_(out)
        out = nxt
    return out


def mean_masked(v, m):
    return ((v * m).sum((2, 3, 4)) / m.sum((2, 3, 4)).clamp_min(1.0)).mean()


def dose_loss(pred, target, valid, masks):
    err = pred - target
    mae = mean_masked(err.abs(), valid)
    grad = 0.0
    for dim in (2, 3, 4):
        pair = valid.narrow(dim, 0, TARGET - 1) * valid.narrow(dim, 1, TARGET - 1)
        grad = grad + mean_masked(err.diff(dim=dim).abs(), pair) / 3.0
    roi_masks = masks * valid
    count = roi_masks.sum((2, 3, 4))
    by_roi = (err.abs() * roi_masks).sum((2, 3, 4)) / count.clamp_min(1.0)
    roi = (by_roi / (count > 0).sum(1, keepdim=True).clamp_min(1.0)).sum(1).mean()
    return mae + 0.2 * grad + 0.3 * roi


def robust_soft_loss(pred, target, valid, masks, conf):
    """Confidence-weighted MAE + gradient + ROI loss for Robust KD."""
    err = pred - target
    mae = mean_masked(err.abs(), valid * conf)
    grad = 0.0
    for dim in (2, 3, 4):
        pair = valid.narrow(dim, 0, TARGET - 1) * valid.narrow(dim, 1, TARGET - 1)
        cpair = 0.5 * (conf.narrow(dim, 0, TARGET - 1) + conf.narrow(dim, 1, TARGET - 1))
        grad = grad + mean_masked(err.diff(dim=dim).abs(), pair * cpair) / 3.0
    roi_masks = masks * valid * conf
    count = roi_masks.sum((2, 3, 4))
    by_roi = (err.abs() * roi_masks).sum((2, 3, 4)) / count.clamp_min(1.0)
    roi = (by_roi / (count > 0).sum(1, keepdim=True).clamp_min(1.0)).sum(1).mean()
    return mae + 0.2 * grad + 0.3 * roi


def sobel_grad(x):
    a = x.new_tensor([1, 2, 1])
    k = a[:, None, None] * a[None, :, None] * x.new_tensor([-1, 0, 1])
    kernels = torch.stack([k, k.transpose(1, 2), k.transpose(0, 2)])[:, None]
    g = (F.conv3d(x, kernels, padding=1).square().sum(1, keepdim=True) + 1e-6).sqrt()
    return g / g.max()


def normalized(v, valid):
    m = valid.bool()
    return (v / v[m].max().clamp_min(1e-8)).clamp(0, 1)


def v3_correct(t, y, x, ranges, valid):
    valid = valid > 0.5
    g = (normalized(sobel_grad(t), valid) - normalized(sobel_grad(x[:, :1]), valid)).abs()
    e = normalized((t - y).abs(), valid)
    z = t.clone()
    for i, (lo, hi) in enumerate(ranges):
        is_target = i == 0  # PTV first, Bladder second
        critical = t < 0.95 * hi if is_target else t > lo
        active = (
            valid
            & (x[:, i + 1 : i + 2] > 0)
            & ((t < lo) | (t > hi) | (e > 0.2) | critical)
        )
        r = ((lo - t).relu() / lo if lo > 0 else 0) + (t - hi).relu() / max(hi, 1e-6) + 0.5 * critical
        w = 0.3 * g + 0.5 * e + 0.2 * r
        z = torch.where(active, t + (1.2 if is_target else 0.8) * w * (y - t), z)
    outside = valid & ~(x[:, 1:3] > 0).any(1, keepdim=True)
    return torch.where(outside, t + (0.3 * g + 0.7 * e) * (y - t), z)


@torch.no_grad()
def gamma_failures(pred, y, indices, spacing_zrc, steps=10):
    """Return (failing reference flat indices, total reference count)."""
    y = y.to(pred.device).reshape(-1)
    indices = torch.as_tensor(indices, device=y.device, dtype=torch.long)
    peak = y[indices].max()
    assert peak > 0 and torch.isfinite(pred).all()
    ref = indices[y[indices] >= 0.1 * peak]
    total = len(ref)
    assert total > 0
    threshold = 0.03 * peak
    bad = ref[(pred.flatten()[ref] - y[ref]).abs() > threshold]
    if not len(bad):
        return bad, total
    spacing = spacing_zrc.to(y.device).flip(0)
    assert spacing.shape == (3,) and (spacing > 0).all()
    radii = tuple(int(np.ceil(3.0 / float(v))) for v in spacing_zrc.cpu().numpy())
    kernel = tuple(2 * r + 1 for r in radii)
    high = F.max_pool3d(pred, kernel, 1, radii).flatten()[bad]
    low = -F.max_pool3d(-pred, kernel, 1, radii).flatten()[bad]
    margin = threshold + 1e-4
    possible = (y[bad] <= high + margin) & (y[bad] >= low - margin)
    not_possible = bad[~possible]
    remaining = bad[possible]
    if not len(remaining):
        return not_possible, total
    axis = torch.arange(-steps, steps + 1, device=y.device)
    lattice = torch.cartesian_prod(axis, axis, axis)
    dist2 = lattice.square().sum(1)
    order = dist2.argsort()
    order = order[(dist2[order] > 0) & (dist2[order] <= steps**2)]
    offsets = lattice[order].float() * (3.0 / steps) / spacing
    tol = (1 - dist2[order].float() / steps**2).clamp_min(0).sqrt() * threshold
    pos = torch.stack(
        (remaining % TARGET, (remaining // TARGET) % TARGET, remaining // (TARGET * TARGET)), 1
    ).float()
    ref_y = y[remaining]
    for i in range(0, len(order), 128):
        if not len(ref_y):
            break
        grid = (pos[:, None, :] + offsets[None, i : i + 128, :]) * (2.0 / (TARGET - 1)) - 1
        inside = (grid.abs() <= 1).all(-1)
        vals = F.grid_sample(pred, grid[None, None], mode="bilinear", align_corners=True)[0, 0, 0]
        fail = ~(inside & ((vals - ref_y[:, None]).abs() <= tol[None, i : i + 128])).any(1)
        pos, ref_y, remaining = pos[fail], ref_y[fail], remaining[fail]
    return torch.cat([not_possible, remaining]), total


def gamma_percent(fail, total):
    return 100.0 * (1.0 - len(fail) / total)


@torch.no_grad()
def validate(model, va, cache):
    model.eval()
    gammas, maes = [], []
    for p in va:
        item = cache[p]
        pack = item["pack"]
        x = pack[:3][None].cuda()
        y = item["y"].cuda()
        valid = pack[4:5][None].cuda()
        ref = valid.reshape(-1).nonzero().flatten()
        pred = model(x) * GY
        fail, total = gamma_failures(pred, y, ref, item["spacing_zrc"].cuda())
        gammas.append(gamma_percent(fail, total))
        maes.append(float(((pred - y).abs() * valid).sum() / valid.sum()))
    assert len(gammas) == len(va) and all(0 <= g <= 100 for g in gammas)
    return float(np.mean(gammas)), float(np.mean(maes))


def compute_ranges(tr, cache):
    vals = [[], []]
    for p in tr:
        item = cache[p]
        x = item["pack"][:3]
        y = item["y"][0]
        for i, ch in enumerate((1, 2)):
            m = x[ch] > 0.5
            if m.any():
                v = y[m]
                vals[i].append((float(v.min()), float(v.max())))
    assert all(vals), vals
    return [[float(np.mean([a for a, _ in v])), float(np.mean([b for _, b in v]))] for v in vals]


@torch.no_grad()
def make_targets(tr, cache, ranges, teacher_dir, out_dir, target_ckpt="best_mae"):
    ck_path = teacher_dir / f"{target_ckpt}.pt"
    if not ck_path.exists():
        raise FileNotFoundError(f"target checkpoint missing: {ck_path}")
    ck = torch.load(ck_path, map_location="cpu", weights_only=True)
    net = teacher().cuda().eval()
    net.load_state_dict(ck["model"])
    kd, v4, rows = {}, {}, []
    for i, p in enumerate(tr, 1):
        item = cache[p]
        pack = item["pack"]
        x = pack[:3][None].cuda()
        y = item["y"].cuda()
        valid = pack[4:5][None].cuda()
        ref = valid.reshape(-1).nonzero().flatten()
        t = net(x) * GY
        fail, total = gamma_failures(t, y, ref, item["spacing_zrc"].cuda())
        raw_gamma = gamma_percent(fail, total)
        delta = y - t
        base_change = v3_correct(t, y, x, ranges, valid) - t
        gate = torch.zeros_like(valid)
        gate.reshape(-1)[fail] = 1
        change = delta.sign() * torch.minimum(delta.abs(), 2.0 * base_change.abs() * gate)
        target = t + change
        fail2, total2 = gamma_failures(target, y, ref, item["spacing_zrc"].cuda())
        target_gamma = gamma_percent(fail2, total2)
        valid_bool = valid > 0.5
        kd[p] = (t[0] / GY).cpu()
        v4[p] = (target[0] / GY).cpu()
        rows.append(
            {
                "case": p,
                "raw_gamma": raw_gamma,
                "target_gamma": target_gamma,
                "target_mae": float((target - y).abs()[valid_bool].mean()),
                "correction_amount": float(change.abs()[valid_bool].mean()),
                "changed_voxels": int((change != 0).sum()),
            }
        )
        if i % 10 == 0 or i == len(tr):
            print("target", i, "/", len(tr), flush=True)
    audit = {
        "n": len(rows),
        "teacher_epoch": int(
            ck["rec"]["epoch"] if "rec" in ck else ck["hist"][-1]["epoch"]
        ),
        "target_ckpt": target_ckpt,
        "raw_gamma": float(np.mean([r["raw_gamma"] for r in rows])),
        "target_gamma": float(np.mean([r["target_gamma"] for r in rows])),
        "target_mae": float(np.mean([r["target_mae"] for r in rows])),
        "correction_amount": float(np.mean([r["correction_amount"] for r in rows])),
        "mean_changed_voxels": float(np.mean([r["changed_voxels"] for r in rows])),
    }
    write_json(out_dir / "target_audit.json", audit)
    write_json(out_dir / "target_cases.json", rows)
    return kd, v4, audit


def train_stage(
    method,
    model_fn,
    seed,
    tr,
    va,
    cache,
    out_dir,
    epochs,
    batch,
    soft_targets,
    fresh,
    mae_limit,
    loss_mode=None,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = model_fn().cuda().to(memory_format=torch.channels_last_3d)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, eps=1e-7, weight_decay=1e-4)
    hist = []
    last = out_dir / "last.pt"
    if last.exists() and not fresh:
        ck = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        hist = ck["hist"]
        print(method, "resume epoch", len(hist), flush=True)
    steps_per_epoch = math.ceil(len(tr) / batch)
    total_steps = epochs * steps_per_epoch
    warm = min(400, max(1, total_steps // 5))
    best_raw_path = out_dir / "best_raw.pt"
    best_screened_path = out_dir / "best_screened.pt"
    if fresh:
        for path in (best_raw_path, best_screened_path, out_dir / "best_mae.pt"):
            if path.exists():
                path.unlink()
    for ep in range(len(hist) + 1, epochs + 1):
        start = time.monotonic()
        order = tr.copy()
        random.Random(seed + ep).shuffle(order)
        rng = random.Random(1000 * seed + ep)
        model.train()
        logs = []
        for j in range(0, len(order), batch):
            group = order[j : j + batch]
            parts = []
            for p in group:
                base = cache[p]["pack"]
                if soft_targets is not None:
                    base = torch.cat([base, soft_targets[p]], 0)
                parts.append(base)
            a = shift_batch(
                torch.stack(parts, 0),
                tuple(rng.randint(-2, 2) for _ in range(3)),
            ).cuda()
            x = a[:, :3].contiguous(memory_format=torch.channels_last_3d)
            target = a[:, 3:4]
            valid = a[:, 4:5]
            step = (ep - 1) * steps_per_epoch + j // batch
            rate = lr_at(step, warm, total_steps)
            opt.param_groups[0]["lr"] = rate
            opt.zero_grad(set_to_none=True)
            pred = model(x)
            hard = dose_loss(pred, target, valid, x[:, 1:3])
            if loss_mode == "ls":
                smooth = F.avg_pool3d(
                    target, 3, stride=1, padding=1, count_include_pad=False
                )
                soft = dose_loss(pred, smooth, valid, x[:, 1:3])
                loss = 0.90 * hard + 0.10 * soft
            elif loss_mode == "robust":
                assert soft_targets is not None
                teacher_dose = a[:, 5:6]
                confidence = torch.exp(-(teacher_dose - target).abs())
                soft = robust_soft_loss(
                    pred, teacher_dose, valid, x[:, 1:3], confidence
                )
                loss = 0.5 * hard + 0.5 * soft
            elif soft_targets is not None:
                soft = dose_loss(pred, a[:, 5:6], valid, x[:, 1:3])
                loss = 0.5 * hard + 0.5 * soft
            else:
                loss = hard
            assert torch.isfinite(loss), loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float("inf"), error_if_nonfinite=True
            )
            opt.step()
            logs.append(float(loss.item()))
            if ep == 1 and j == 0:
                print(method, "first_batch", logs[-1], flush=True)
        gamma, mae = validate(model, va, cache)
        rec = {
            "epoch": ep,
            "n": len(va),
            "gamma": gamma,
            "mae_gy": mae,
            "lr": rate,
            "loss": float(np.mean(logs)),
            "seconds": round(time.monotonic() - start, 2),
        }
        snapshot = {"model": model.state_dict(), "rec": rec}
        if not hist or rec["gamma"] > max(h["gamma"] for h in hist):
            atomic_save(snapshot, best_raw_path)
        if rec["mae_gy"] <= mae_limit:
            safe_hist = [h for h in hist if h["mae_gy"] <= mae_limit]
            if not safe_hist or rec["gamma"] > max(h["gamma"] for h in safe_hist):
                atomic_save(snapshot, best_screened_path)
        if not hist or rec["mae_gy"] < min(h["mae_gy"] for h in hist):
            atomic_save(snapshot, out_dir / "best_mae.pt")
        hist.append(rec)
        atomic_save(
            {"model": model.state_dict(), "opt": opt.state_dict(), "hist": hist},
            last,
        )
        write_json(out_dir / "history.json", hist)
        print(method, rec, flush=True)
    assert hist, "no epochs"
    raw_rec = max(hist, key=lambda r: r["gamma"])
    safe_hist = [h for h in hist if h["mae_gy"] <= mae_limit]
    screened_rec = max(safe_hist, key=lambda r: r["gamma"]) if safe_hist else None
    best_rec = screened_rec or raw_rec
    result = {
        "best": best_rec,
        "screened": screened_rec,
        "best_raw": raw_rec,
        "best_mae": min(hist, key=lambda r: r["mae_gy"]),
        "last": hist[-1],
        "mae_limit": mae_limit,
    }
    write_json(out_dir / "results.json", result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="clinical_cache_128")
    ap.add_argument("--out", default="clinical_runs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--methods", default="teacher,student,kd,ctkd")
    ap.add_argument("--student-width", choices=tuple(STUDENT_FILTERS), default="wide")
    ap.add_argument("--valid-thresh", type=float, default=0.03)
    ap.add_argument("--splits", default="splits_nested10.json")
    ap.add_argument("--mae-limit", type=float, default=7.5)
    ap.add_argument(
        "--target-ckpt",
        choices=("best_mae",),
        default="best_mae",
    )
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(1)
    assert torch.cuda.is_available(), "CUDA is required"
    data_dir = Path(args.data)
    out_root = Path(args.out)
    out_dir = out_root / f"seed{args.seed}" / f"fold{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]
    if "all" in methods:
        methods = list(METHODS)
    assert all(m in METHODS for m in methods), methods
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    split_path = Path(args.splits)
    if not split_path.is_absolute():
        split_path = data_dir / split_path
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    fold = splits["folds"][f"fold{args.fold}"]
    if "outer_test" not in fold:
        raise ValueError("Formal nested CV requires outer_test in every fold")
    tr, va = fold["train"], fold["validation"]
    print("CONFIG", {"seed": args.seed, "fold": args.fold, "methods": methods, "epochs": args.epochs, "train": len(tr), "val": len(va)}, flush=True)
    cache = load_cache(sorted(set(tr + va)), data_dir, meta, args.valid_thresh)
    config = {
        "seed": args.seed,
        "fold": args.fold,
        "methods": methods,
        "student_width": args.student_width,
        "epochs": args.epochs,
        "batch": args.batch,
        "valid_thresh": args.valid_thresh,
        "splits_file": str(split_path),
        "mae_limit": args.mae_limit,
        "target_ckpt": args.target_ckpt,
        "target": "sum_7_beam_rtdose_gy",
        "input_channels": ["ct", "ptv", "bladder"],
        "selection": "best_validation_gamma",
    }
    write_json(out_dir / "config.json", config)

    teacher_dir = out_dir / "Teacher"
    need_teacher = "teacher" in methods or any(m in methods for m in ("kd", "ctkd"))
    has_teacher_ckpt = (teacher_dir / "best_screened.pt").exists() or (
        teacher_dir / "best_raw.pt"
    ).exists()
    if need_teacher:
        if "teacher" in methods or not has_teacher_ckpt:
            teacher_result = train_stage(
                "Teacher", teacher, args.seed, tr, va, cache, teacher_dir,
                args.epochs, args.batch, None, args.fresh, args.mae_limit,
            )
        else:
            teacher_result = json.loads((teacher_dir / "results.json").read_text())
    else:
        teacher_result = None

    kd_targets = None
    ctkd_targets = None
    target_audit = None
    if any(m in methods for m in ("kd", "ctkd")):
        if not ((teacher_dir / "best_screened.pt").exists() or (teacher_dir / "best_raw.pt").exists()):
            raise RuntimeError("Teacher best_screened.pt/best_raw.pt missing; run teacher first")
        ranges = compute_ranges(tr, cache)
        write_json(out_dir / "ranges.json", {"PTV": ranges[0], "Bladder": ranges[1]})
        kd_targets, ctkd_targets, target_audit = make_targets(
            tr, cache, ranges, teacher_dir, out_dir, args.target_ckpt
        )

    method_results = {}
    student_builder = lambda: student(args.student_width)
    if "student" in methods:
        method_results["Student"] = train_stage(
            "Student", student_builder, args.seed, tr, va, cache, out_dir / "Student",
            args.epochs, args.batch, None, args.fresh, args.mae_limit,
        )
    if "kd" in methods:
        method_results["KD"] = train_stage(
            "KD", student_builder, args.seed, tr, va, cache, out_dir / "KD",
            args.epochs, args.batch, kd_targets, args.fresh, args.mae_limit,
        )
    if "ctkd" in methods:
        method_results["CTKD"] = train_stage(
            "CTKD", student_builder, args.seed, tr, va, cache, out_dir / "CTKD",
            args.epochs, args.batch, ctkd_targets, args.fresh, args.mae_limit,
        )
    results = {
        "seed": args.seed,
        "fold": args.fold,
        "teacher": teacher_result,
        "target_audit": target_audit,
        "methods": method_results,
    }
    write_json(out_dir / "results.json", results)
    print("DONE", {"seed": args.seed, "fold": args.fold, "methods": list(method_results)}, flush=True)


if __name__ == "__main__":
    main()
