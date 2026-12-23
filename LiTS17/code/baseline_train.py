import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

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
METHOD = sys.argv[3]
MODE = sys.argv[4] if len(sys.argv) > 4 else "train"
assert FOLD in (0, 1, 2)
assert METHOD in ("ls", "robust", "assistant", "ta")
assert MODE in ("smoke", "train")

lock = json.loads((BASE / f"split_lock_s42_f{FOLD}.json").read_text())
tr, val, test = lock["train"], lock["val"], lock["test"]
assert [tr, val, test] == d.splitmap()[f"s42_f{FOLD}"]
assert len(tr) + len(val) + len(test) == 131
WORKDIR = BASE / f"work_f{FOLD}"
RUN_DIR = BASE / "strong_teacher_v1" / f"s{SEED}_f{FOLD}"
TEACHER_DIR = RUN_DIR / "teacher"
OUT_ROOT = BASE / "strong_baselines_v1" / f"s{SEED}_f{FOLD}"
OUT = OUT_ROOT / METHOD
ASSISTANT_DIR = OUT_ROOT / "assistant"
EPOCHS = 100
DICE_WEIGHT = 0.7
CE_WEIGHT = 0.3
CLASS_WEIGHTS = [1.0, 5.0]
LABEL_SMOOTHING = 0.1
ASSISTANT_FILTERS = [16, 32, 64, 128, 160]
FULL_FILTERS = [32, 64, 128, 256, 320]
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
if METHOD == "ls":
    hard.ce_loss = torch.nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)


def init_hash(net):
    return hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in net.parameters())
    ).hexdigest()


def make_student(check_student_config):
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    net = d.model("student")
    init = init_hash(net)
    if check_student_config:
        cfg = RUN_DIR / "student" / "config.json"
        assert cfg.exists(), f"missing {cfg}"
        ref = json.loads(cfg.read_text())
        assert ref["init"] == init, (init, ref["init"])
    return net, init


def make_assistant():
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
        filters=ASSISTANT_FILTERS,
        norm_name="instance",
        act_name="leakyrelu",
        deep_supervision=False,
        res_block=False,
        trans_bias=True,
    )
    return net.cuda(), init_hash(net)


def make_teacher():
    net = d.DynUNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=3,
        kernel_size=teacher_plan["kernel_size"],
        strides=teacher_plan["strides"],
        upsample_kernel_size=teacher_plan["strides"][1:],
        filters=FULL_FILTERS,
        norm_name="instance",
        act_name="leakyrelu",
        deep_supervision=True,
        deep_supr_num=3,
        res_block=False,
        trans_bias=True,
        deep_supr_output="list",
    )
    net.deep_supervision = True
    ckpt = TEACHER_DIR / "final.pt"
    info_path = TEACHER_DIR / "metrics.json"
    assert ckpt.exists(), ckpt
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    net = net.cuda().eval().requires_grad_(False)
    info = json.loads(info_path.read_text())
    return net, info


def make_assistant_teacher():
    ckpt = ASSISTANT_DIR / "final.pt"
    info_path = ASSISTANT_DIR / "metrics.json"
    assert ckpt.exists(), ckpt
    net, _ = make_assistant()
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    net = net.cuda().eval().requires_grad_(False)
    info = json.loads(info_path.read_text())
    return net, info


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


def soft_robust(student_logits, teacher_logits, target):
    y = target.long()
    if y.dim() == 5 and y.shape[1] == 1:
        y = y[:, 0]
    elif y.dim() != 4:
        raise RuntimeError(f"Unexpected target shape for robust KD: {tuple(target.shape)}")
    teacher_logits = teacher_logits.detach().float()
    teacher_prob = F.softmax(teacher_logits, dim=1)
    conf = teacher_prob.gather(1, y.unsqueeze(1)).squeeze(1)
    student_log = F.log_softmax(student_logits.float(), dim=1)
    teacher_log = F.log_softmax(teacher_logits, dim=1)
    kl = F.kl_div(student_log, teacher_log, log_target=True, reduction="none").sum(dim=1)
    return (conf * kl).mean()


def soft_kd(student_logits, teacher_logits, target):
    cfg = SimpleNamespace(kd_temperature=1.0, correct_wrong_teacher_logits=False)
    return d._soft_distillation_loss(cfg, student_logits.float(), teacher_logits.float(), target)


def step_ks(net, teacher, x, y, use_robust):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            t = teacher(x) if teacher is not None else None
        z = net(x)
    assert t is None or isinstance(t, torch.Tensor), type(t)
    h = hard(z.float(), y)
    if teacher is None:
        v = h
    else:
        s = soft_robust(z.float(), t.float(), y) if use_robust else soft_kd(z.float(), t.float(), y)
        v = 0.5 * h + 0.5 * s
    v.backward()
    return v.item()


def save_torch(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_json(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def smoke():
    print("baseline", METHOD, "seed", SEED, "fold", FOLD, flush=True)
    teacher = None
    tinfo = None
    if METHOD in ("robust", "assistant"):
        teacher, tinfo = make_teacher()
    elif METHOD == "ta":
        if (ASSISTANT_DIR / "final.pt").exists():
            teacher, tinfo = make_assistant_teacher()
        else:
            teacher, _ = make_assistant()
            teacher = teacher.cuda().eval().requires_grad_(False)
            tinfo = {"smoke_fallback": "random_assistant"}
            print("SMOKE_ASSISTANT_FALLBACK", flush=True)
    if METHOD == "assistant":
        net, init = make_assistant()
    else:
        net, init = make_student(check_student_config=False)
    loader = d.DataLoader(
        d.Patches(tr, DATA_SEED_BASE), batch_size=16, num_workers=2, pin_memory=True
    )
    x, y = next(iter(loader))
    x, y = augment(x.cuda(), y.cuda(), 1, 0)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    opt.zero_grad(set_to_none=True)
    t0 = time.time()
    v = step_ks(net, teacher, x, y, use_robust=(METHOD == "robust"))
    opt.step()
    torch.cuda.synchronize()
    print(
        "SMOKE_PASS", v,
        "sec", round(time.time() - t0, 2),
        "peak_gb", round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "params_changed", init_hash(net) != init,
        "init", init[:10],
        flush=True,
    )


def run():
    if (OUT / "final.pt").exists():
        print("ALREADY_FINAL", METHOD, OUT, flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    teacher = None
    tinfo = None
    if METHOD in ("robust", "assistant"):
        teacher, tinfo = make_teacher()
    elif METHOD == "ta":
        teacher, tinfo = make_assistant_teacher()
    if METHOD == "assistant":
        net, init = make_assistant()
    else:
        net, init = make_student(check_student_config=True)
    cfg = {
        "run": "strong_baselines_v1",
        "seed": SEED,
        "fold": FOLD,
        "method": METHOD,
        "script": Path(__file__).name,
        "split": f"s42_f{FOLD}",
        "split_sha256": lock["split_sha256"],
        "data_seed_base": DATA_SEED_BASE,
        "aug_seed": AUG_SEED,
        "train_cases": len(tr),
        "val_cases": len(val),
        "test_cases": len(test),
        "init": init,
        "epochs": EPOCHS,
        "batch": 16,
        "patch": list(d.PATCH),
        "loss": {
            "dice_weight": DICE_WEIGHT,
            "ce_weight": CE_WEIGHT,
            "class_weights": CLASS_WEIGHTS,
            "note": "class_weights apply only to DiceLoss; CE is unweighted unless LS",
        },
        "variant": METHOD,
        "label_smoothing": LABEL_SMOOTHING if METHOD == "ls" else 0.0,
        "robust_loss": "teacher_gt_confidence_weighted_kl" if METHOD == "robust" else None,
        "assistant_filters": ASSISTANT_FILTERS if METHOD in ("assistant", "ta") else None,
        "teacher_checkpoint": str(TEACHER_DIR / "final.pt") if METHOD in ("robust", "assistant") else (
            str(ASSISTANT_DIR / "final.pt") if METHOD == "ta" else None
        ),
        "teacher_final": tinfo,
        "official_checkpoint": "final",
        "test_evaluated": False,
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
    best_info = json.loads(best_path.read_text()) if best_path.exists() else None
    best_mean_path = OUT / "best_mean.json"
    best_mean_info = json.loads(best_mean_path.read_text()) if best_mean_path.exists() else None
    best_tumor = best_info["val"]["tumor"] if best_info else -1.0
    best_mean = best_mean_info["val"]["mean"] if best_mean_info else -1.0
    print(
        f"baseline s{SEED}_f{FOLD}", METHOD, "start", start,
        "init", init[:10], "params", sum(p.numel() for p in net.parameters()),
        "data_seed", DATA_SEED_BASE, flush=True,
    )
    scores = last_scores
    for ep in range(start, EPOCHS + 1):
        net.train()
        loss = []
        ds = d.Patches(tr, DATA_SEED_BASE + ep * 3000)
        for j, (x, y) in enumerate(
            d.DataLoader(ds, batch_size=16, num_workers=4, pin_memory=True)
        ):
            x, y = augment(x.cuda(), y.cuda(), ep, j)
            opt.zero_grad(set_to_none=True)
            v = step_ks(net, teacher, x, y, use_robust=(METHOD == "robust"))
            assert np.isfinite(v), v
            opt.step()
            loss.append(v)
            if j == 0 and ep == start:
                print(
                    "FIRST UPDATE", ep, v,
                    "tumor patches", int((y == 2).flatten(1).any(1).sum()),
                    flush=True,
                )
        scores = d.evaluate(net, val)
        assert np.isfinite(list(scores.values())).all(), scores
        print("epoch", ep, "loss", np.mean(loss), scores, flush=True)
        (OUT / f"val_{ep:03d}.json").write_text(json.dumps(scores))
        tumor = float(scores["tumor"])
        mean = float(scores["mean"])
        if tumor > best_tumor:
            best_info = {
                "epoch": ep,
                "selection": "val_tumor",
                "val": scores,
                "init": init,
                "seed": SEED,
                "fold": FOLD,
                "method": METHOD,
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
                "method": METHOD,
            }
            save_torch(net.state_dict(), OUT / "best_mean.pt")
            save_json(best_mean_info, best_mean_path)
            best_mean = mean
            print("NEW BEST MEAN", ep, scores, flush=True)
        state = {
            "run": "strong_baselines_v1",
            "seed": SEED,
            "fold": FOLD,
            "method": METHOD,
            "init": init,
            "epoch": ep,
            "model": net.state_dict(),
            "opt": opt.state_dict(),
            "val": scores,
        }
        save_torch(state, last)
    save_torch(net.state_dict(), OUT / "final.pt")
    result = {
        "seed": SEED,
        "fold": FOLD,
        "split": f"s42_f{FOLD}",
        "split_sha256": lock["split_sha256"],
        "method": METHOD,
        "init": init,
        "epochs": EPOCHS,
        "variant": METHOD,
        "label_smoothing": LABEL_SMOOTHING if METHOD == "ls" else 0.0,
        "robust_loss": "teacher_gt_confidence_weighted_kl" if METHOD == "robust" else None,
        "assistant_filters": ASSISTANT_FILTERS if METHOD in ("assistant", "ta") else None,
        "teacher_checkpoint": cfg["teacher_checkpoint"],
        "teacher_final": tinfo,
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
