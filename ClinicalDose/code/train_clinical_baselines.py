"""Clinical dose baselines: LS, Robust KD, and TA."""
import argparse
import json
from pathlib import Path

import torch
from monai.networks.nets import DynUNet

import train_clinical_dose as core


def assistant():
    return DynUNet(
        spatial_dims=3,
        in_channels=3,
        out_channels=1,
        filters=[12, 24, 48, 96, 192],
        kernel_size=[3] * 5,
        strides=[1, 2, 2, 2, 2],
        upsample_kernel_size=[2] * 4,
        norm_name=("INSTANCE", {"affine": True}),
        deep_supervision=False,
        res_block=True,
    )


@torch.no_grad()
def predictions_from(builder, checkpoint, tr, cache):
    net = builder().cuda().to(memory_format=torch.channels_last_3d)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net.load_state_dict(ck["model"])
    net.eval()
    out = {}
    for p in tr:
        x = cache[p]["pack"][:3][None].cuda().contiguous(
            memory_format=torch.channels_last_3d
        )
        # Keep the target in the same 4-D pack layout as kd_targets.
        out[p] = net(x)[0].cpu()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="clinical_cache_128")
    ap.add_argument("--splits", default="splits_nested10.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher-root", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--mae-limit", type=float, default=7.5)
    ap.add_argument("--student-width", choices=tuple(core.STUDENT_FILTERS), default="wide")
    ap.add_argument("--baselines", default="ls,robust,ta")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA is required"
    torch.set_num_threads(1)
    data_dir = Path(args.data)
    out_root = Path(args.out)
    teacher_root = Path(args.teacher_root)
    out_dir = out_root / f"seed{args.seed}" / f"fold{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    baselines = {x.strip().lower() for x in args.baselines.split(",") if x.strip()}
    assert baselines <= {"ls", "robust", "ta"}, baselines

    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    split_path = Path(args.splits)
    if not split_path.is_absolute():
        split_path = data_dir / split_path
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    fold = splits["folds"][f"fold{args.fold}"]
    tr, va = fold["train"], fold["validation"]
    cache = core.load_cache(sorted(set(tr + va)), data_dir, meta, 0.03)
    teacher_dir = teacher_root / f"seed{args.seed}" / f"fold{args.fold}" / "Teacher"

    config = {
        "seed": args.seed,
        "fold": args.fold,
        "student_width": args.student_width,
        "epochs": args.epochs,
        "batch": args.batch,
        "mae_limit": args.mae_limit,
        "splits_file": str(split_path),
        "teacher_root": str(teacher_root),
        "target_ckpt": "best_mae",
        "baselines": sorted(baselines),
        "ls_eps": 0.10,
        "robust_confidence": "exp(-abs(T-Y)) on normalized dose",
        "assistant_filters": [12, 24, 48, 96, 192],
        "input_channels": ["ct", "ptv", "bladder"],
    }
    core.write_json(out_dir / "config.json", config)
    print("CONFIG", config, flush=True)

    student_builder = lambda: core.student(args.student_width)
    results = {}

    # LS does not use a teacher target.
    if "ls" in baselines:
        results["LS"] = core.train_stage(
            "LS",
            student_builder,
            args.seed,
            tr,
            va,
            cache,
            out_dir / "LS",
            args.epochs,
            args.batch,
            None,
            args.fresh,
            args.mae_limit,
            loss_mode="ls",
        )
        core.write_json(out_dir / "results.json", {"seed": args.seed, "fold": args.fold, "methods": results})

    kd_targets = None
    if baselines & {"robust", "ta"}:
        if not (teacher_dir / "best_mae.pt").exists():
            raise FileNotFoundError(teacher_dir / "best_mae.pt")
        ranges = core.compute_ranges(tr, cache)
        core.write_json(out_dir / "ranges.json", {"PTV": ranges[0], "Bladder": ranges[1]})
        kd_targets, _, target_audit = core.make_targets(
            tr, cache, ranges, teacher_dir, out_dir, target_ckpt="best_mae"
        )
        print("TARGET", target_audit, flush=True)

    if "robust" in baselines:
        results["Robust"] = core.train_stage(
            "Robust",
            student_builder,
            args.seed,
            tr,
            va,
            cache,
            out_dir / "Robust",
            args.epochs,
            args.batch,
            kd_targets,
            args.fresh,
            args.mae_limit,
            loss_mode="robust",
        )
        core.write_json(out_dir / "results.json", {"seed": args.seed, "fold": args.fold, "methods": results})

    if "ta" in baselines:
        ta_dir = out_dir / "TA"
        results["TA_Assistant"] = core.train_stage(
            "TA_Assistant",
            assistant,
            args.seed,
            tr,
            va,
            cache,
            ta_dir / "Assistant",
            args.epochs,
            args.batch,
            kd_targets,
            args.fresh,
            args.mae_limit,
        )
        core.write_json(out_dir / "results.json", {"seed": args.seed, "fold": args.fold, "methods": results})

        assistant_ck = ta_dir / "Assistant" / "best_screened.pt"
        if not assistant_ck.exists():
            assistant_ck = ta_dir / "Assistant" / "best_raw.pt"
        if not assistant_ck.exists():
            raise FileNotFoundError(ta_dir / "Assistant" / "best_screened.pt")
        assistant_targets = predictions_from(assistant, assistant_ck, tr, cache)
        results["TA"] = core.train_stage(
            "TA_Student",
            student_builder,
            args.seed,
            tr,
            va,
            cache,
            ta_dir / "Student",
            args.epochs,
            args.batch,
            assistant_targets,
            args.fresh,
            args.mae_limit,
        )
        core.write_json(out_dir / "results.json", {"seed": args.seed, "fold": args.fold, "methods": results})
        print("TA assistant checkpoint", assistant_ck, flush=True)

    print("DONE", args.seed, args.fold, list(results), flush=True)


if __name__ == "__main__":
    main()
