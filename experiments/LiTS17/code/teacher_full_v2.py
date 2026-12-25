import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parent
old = here
sys.path.insert(0, str(old))
import patch502525 as d  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

BASE = here
SEED = int(sys.argv[1])
FOLD = int(sys.argv[2])
MODE = sys.argv[3] if len(sys.argv) > 3 else "train"
assert FOLD in (0, 1, 2)
assert MODE in ("smoke", "train")

lock = json.loads((BASE / f"split_lock_s42_f{FOLD}.json").read_text())
tr, val, test = lock["train"], lock["val"], lock["test"]
assert [tr, val, test] == d.splitmap()[f"s42_f{FOLD}"]
assert len(tr) + len(val) + len(test) == 131
WORKDIR = BASE / f"work_f{FOLD}"
OUT = BASE / "strong_teacher_v1" / f"s{SEED}_f{FOLD}" / "teacher"
EPOCHS = 100
ITER_PER_EPOCH = 150
BASE_BATCH = 16
MICRO = int(os.environ.get("MICRO_BATCH", "8"))
assert MICRO in (2, 4, 8) and BASE_BATCH % MICRO == 0, MICRO
ACCUM = BASE_BATCH // MICRO
DICE_WEIGHT = 0.7
CE_WEIGHT = 0.3
CLASS_WEIGHTS = [1.0, 5.0]
FILTERS = [32, 64, 128, 256, 320]
LR = 0.001
DATA_SEED_BASE = SEED * 10_000_000 + FOLD * 1_000_000
AUG_SEED = SEED

os.chdir(WORKDIR)
teacher_plan = json.loads((old / "kits_plans.json").read_text())["teacher"]
hard = d.CombinedLoss(
    dice_weight=DICE_WEIGHT,
    ce_weight=CE_WEIGHT,
    class_weights=CLASS_WEIGHTS,
)


def init_hash(net):
    return hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in net.parameters())
    ).hexdigest()


def make_net():
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    net = d.DynUNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=3,
        kernel_size=teacher_plan["kernel_size"],
        strides=teacher_plan["strides"],
        upsample_kernel_size=teacher_plan["strides"][1:],
        filters=FILTERS,
        norm_name="instance",
        act_name="leakyrelu",
        deep_supervision=True,
        deep_supr_num=3,
        res_block=False,
        trans_bias=True,
        deep_supr_output="list",
    )
    net.deep_supervision = True
    net = net.cuda()
    return net, init_hash(net)


def augment(x, y, ep, j):
    r = np.random.default_rng([AUG_SEED, ep, j, 150])
    b = len(x)
    a = r.uniform(-np.pi / 12, np.pi / 12, b) * (r.random(b) < 0.5)
    s = np.where(r.random(b) < 0.5, r.uniform(0.9, 1.1, b), 1.0)
    sign = r.choice([-1.0, 1.0], b)
    M = np.zeros((b, 3, 4), np.float32)
    M[:, 0, 0] = sign * np.cos(a) * s
    M[:, 0, 1] = -np.sin(a) * s
    M[:, 1, 0] = sign * np.sin(a) * s
    M[:, 1, 1] = np.cos(a) * s
    M[:, 2, 2] = s
    grid = F.affine_grid(torch.from_numpy(M).cuda(), x.size(), align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False)
    y = F.grid_sample(y[:, None].float(), grid, mode="nearest", align_corners=False)[:, 0].long()
    gain = torch.tensor(r.uniform(0.9, 1.1, b), device="cuda", dtype=x.dtype).view(-1, 1, 1, 1, 1)
    offset = torch.tensor(r.uniform(-0.03, 0.03, b), device="cuda", dtype=x.dtype).view(-1, 1, 1, 1, 1)
    return (x * gain + offset).clamp_(0, 1), y


def teacher_loss(z, y):
    return sum(
        w
        * hard(
            o.float(),
            F.interpolate(
                y[:, None].float(), size=o.shape[2:], mode="nearest"
            )[:, 0].long(),
        )
        for w, o in zip([4 / 7, 2 / 7, 1 / 7], z[:3])
    )


def save_torch(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_json(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def gather_group(it):
    xs = []
    ys = []
    for _ in range(ACCUM):
        x, y = next(it)
        xs.append(x)
        ys.append(y)
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def accumulate_step(net, x, y):
    total = 0.0
    for k in range(ACCUM):
        xk = x[k * MICRO : (k + 1) * MICRO]
        yk = y[k * MICRO : (k + 1) * MICRO]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = net(xk)
        v = teacher_loss(z, yk)
        assert torch.isfinite(v).item(), v
        (v / ACCUM).backward()
        total += v.item() / ACCUM
    return total


def smoke():
    net, init = make_net()
    nparams = sum(p.numel() for p in net.parameters())
    print(
        "FILTERS", FILTERS, "params", nparams, "MICRO", MICRO,
        "ACCUM", ACCUM, "seed", SEED, "fold", FOLD, "init", init, flush=True,
    )
    net.eval()
    torch.cuda.synchronize()
    t0 = time.time()
    scores = d.evaluate(net, [val[0]])
    torch.cuda.synchronize()
    print("VAL_ONE", scores, "sec", round(time.time() - t0, 2), flush=True)
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    loader = d.DataLoader(
        d.Patches(tr, DATA_SEED_BASE), batch_size=MICRO, num_workers=2, pin_memory=True
    )
    x, y = gather_group(iter(loader))
    x, y = augment(x.cuda(), y.cuda(), 1, 0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    opt.zero_grad(set_to_none=True)
    t0 = time.time()
    loss = accumulate_step(net, x, y)
    opt.step()
    torch.cuda.synchronize()
    print(
        "TRAIN_GROUP", "loss", loss,
        "sec", round(time.time() - t0, 2),
        "peak_gb", round(torch.cuda.max_memory_allocated() / 2**30, 2),
        flush=True,
    )
    print("SMOKE_PASS", flush=True)


def run():
    if (OUT / "final.pt").exists():
        print("ALREADY_FINAL", OUT, flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    net, init = make_net()
    cfg = {
        "run": "strong_teacher_v1",
        "method": "teacher",
        "seed": SEED,
        "fold": FOLD,
        "split": f"s42_f{FOLD}",
        "split_sha256": lock["split_sha256"],
        "data_seed_base": DATA_SEED_BASE,
        "aug_seed": AUG_SEED,
        "init": init,
        "architecture": {
            "type": "MONAI DynUNet",
            "filters": FILTERS,
            "strides": teacher_plan["strides"],
            "kernel_size": teacher_plan["kernel_size"],
            "params": sum(p.numel() for p in net.parameters()),
            "deep_supervision": True,
        },
        "epochs": EPOCHS,
        "iterations_per_epoch": ITER_PER_EPOCH,
        "effective_batch": BASE_BATCH,
        "micro_batch": MICRO,
        "grad_accum": ACCUM,
        "optimizer": {"name": "Adam", "lr": LR},
        "loss": {
            "dice_weight": DICE_WEIGHT,
            "ce_weight": CE_WEIGHT,
            "class_weights": CLASS_WEIGHTS,
            "deep_supervision_weights": [4 / 7, 2 / 7, 1 / 7],
            "note": "class_weights apply only to DiceLoss; CE is unweighted",
        },
        "augmentation": "same as teacher_spacing_v1",
        "official_checkpoint": "final",
        "test_evaluated": False,
        "time_limit": None,
    }
    save_json(cfg, OUT / "config.json")
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    last = OUT / "latest.pt"
    start = 1
    last_scores = None
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        assert ck["init"] == init and ck["seed"] == SEED and ck["fold"] == FOLD
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = ck["epoch"] + 1
        last_scores = ck.get("val")
        print("RESUME", start, flush=True)
    best_path = OUT / "best.json"
    best_mean_path = OUT / "best_mean.json"
    best_info = json.loads(best_path.read_text()) if best_path.exists() else None
    best_mean_info = (
        json.loads(best_mean_path.read_text()) if best_mean_path.exists() else None
    )
    best_tumor = best_info["val"]["tumor"] if best_info else -1.0
    best_mean = best_mean_info["val"]["mean"] if best_mean_info else -1.0
    print(
        f"strong Teacher s{SEED}_f{FOLD} start", start, "init", init[:10],
        "data_seed", DATA_SEED_BASE, flush=True,
    )
    scores = last_scores
    for ep in range(start, EPOCHS + 1):
        net.train()
        losses = []
        loader = d.DataLoader(
            d.Patches(tr, DATA_SEED_BASE + ep * 3000),
            batch_size=MICRO,
            num_workers=4,
            pin_memory=True,
        )
        assert len(loader) == ITER_PER_EPOCH * ACCUM
        it = iter(loader)
        for j in range(ITER_PER_EPOCH):
            x, y = gather_group(it)
            assert x.shape[0] == BASE_BATCH
            x, y = augment(x.cuda(), y.cuda(), ep, j)
            opt.zero_grad(set_to_none=True)
            total = accumulate_step(net, x, y)
            opt.step()
            losses.append(total)
            if j == 0 and ep == start:
                print(
                    "FIRST UPDATE", ep, total,
                    "tumor patches", int((y == 2).flatten(1).any(1).sum()),
                    flush=True,
                )
        scores = d.evaluate(net, val)
        assert np.isfinite(list(scores.values())).all(), scores
        print("epoch", ep, "loss", np.mean(losses), scores, flush=True)
        (OUT / f"val_{ep:03d}.json").write_text(json.dumps(scores))
        tumor = float(scores["tumor"])
        mean = float(scores["mean"])
        if tumor > best_tumor or (
            tumor == best_tumor
            and (best_info is None or mean > best_info["val"]["mean"])
        ):
            best_info = {
                "epoch": ep,
                "selection": "val_tumor",
                "val": scores,
                "init": init,
                "seed": SEED,
                "fold": FOLD,
            }
            save_torch(net.state_dict(), OUT / "best.pt")
            save_json(best_info, best_path)
            best_tumor = tumor
            print("NEW BEST TUMOR", ep, scores, flush=True)
        if mean > best_mean:
            best_mean_info = {
                "epoch": ep,
                "selection": "val_mean",
                "val": scores,
                "init": init,
                "seed": SEED,
                "fold": FOLD,
            }
            save_torch(net.state_dict(), OUT / "best_mean.pt")
            save_json(best_mean_info, best_mean_path)
            best_mean = mean
            print("NEW BEST MEAN", ep, scores, flush=True)
        state = {
            "run": "strong_teacher_v1",
            "seed": SEED,
            "fold": FOLD,
            "init": init,
            "epoch": ep,
            "model": net.state_dict(),
            "opt": opt.state_dict(),
            "val": scores,
            "micro_batch": MICRO,
        }
        save_torch(state, last)
    save_torch(net.state_dict(), OUT / "final.pt")
    result = {
        "seed": SEED,
        "fold": FOLD,
        "split": f"s42_f{FOLD}",
        "split_sha256": lock["split_sha256"],
        "method": "teacher",
        "init": init,
        "architecture": cfg["architecture"],
        "epochs": EPOCHS,
        "best_tumor": best_info,
        "best_mean": best_mean_info,
        "final_val": scores,
        "official_checkpoint": "final",
        "test_evaluated": False,
    }
    save_json(result, OUT / "metrics.json")
    print("FINAL validation only", scores, flush=True)
    if best_info:
        print("BEST_TUMOR", json.dumps(best_info), flush=True)
    if best_mean_info:
        print("BEST_MEAN", json.dumps(best_mean_info), flush=True)


if __name__ == "__main__":
    if MODE == "smoke":
        smoke()
    else:
        run()
