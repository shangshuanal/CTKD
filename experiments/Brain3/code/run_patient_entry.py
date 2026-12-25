"""Apply a saved patient split and stable LR schedule to existing trainers."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--code-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=(62, 72, 82))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("entrypoint", choices=["train_teacher.py", "train_three_class_baselines.py", "train_three_takd.py"])
    args, remaining = parser.parse_known_args()
    sys.path.insert(0, str(args.code_dir))
    import torch
    import train_label_smoothing as base

    manifest = json.loads(args.manifest.read_text())
    if manifest["fold"] != args.fold:
        raise ValueError("Fold does not match manifest")
    groups = [set(manifest["patient_ids"][key]) for key in ("train", "valid", "test")]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Patient overlap")
    splits = tuple([
        (args.data_root / filename, int(label))
        for filename, label in manifest["splits"][key]
    ] for key in ("train", "valid", "test"))
    paths = [str(path) for group in splits for path, _ in group]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate image")
    digest = hashlib.sha256("\n".join(paths).encode()).hexdigest()
    if digest != manifest["split_sha256"]:
        raise ValueError("Split digest differs from preparation")
    base.THREE_CLASS_ROOT = args.data_root
    base.three_class_splits = lambda *a, **k: splits
    schedulers = {}

    def stable_lr_step(optimizer, val_losses, loss, patience=8):
        val_losses.append(float(loss))
        if optimizer not in schedulers:
            schedulers[optimizer] = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.3, patience=5,
                threshold=1e-4, threshold_mode="rel", min_lr=1e-6)
        schedulers[optimizer].step(float(loss))

    base.original_three_lr_step = stable_lr_step
    sys.argv = [args.entrypoint, "--split-seed", str(args.fold),
                "--seed", str(args.seed), "--output", str(args.output), *remaining]
    runpy.run_path(str(args.code_dir / args.entrypoint), run_name="__main__")
    output, seed = args.output, args.seed
    method = "teacher" if args.entrypoint == "train_teacher.py" else "takd" if args.entrypoint == "train_three_takd.py" else remaining[remaining.index("--method") + 1]
    metrics = output / "tf_matched" / "three-class" / method / f"seed_{seed}" / "test_metrics.json"
    result = json.loads(metrics.read_text())
    result.update({"split_protocol": "patient_grouped_3fold", "fold": args.fold,
                   "split_sha256": digest, "split_manifest": str(args.manifest),
                   "train_shuffle": True,
                   "patient_counts": {key: len(value) for key, value in manifest["patient_ids"].items()}})
    metrics.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
