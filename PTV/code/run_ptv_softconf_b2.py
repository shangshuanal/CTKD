"""PTV training for KD and CTKD with a confidence penalty.

Only KD and CTKD are trained; Teacher and Student use the existing results.
Base settings: batch 2, SGD WD 3e-5, 250 train / 50 val iterations, no warmup,
CTKD teacher-error swap.  A confidence penalty on the student softmax
is added to the KD/CTKD soft branch only:

    soft_loss <- soft_loss + lambda * mean_valid(sum_k p_k^2)

with lambda = 0.01.  Results go to a new directory; original results remain
untouched.  This is an inner-validation experiment; the outer test was already
used and must not be used for selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import shutil
import sys
from pathlib import Path

BASE = Path(os.environ.get("PTV_BASE", ".")).resolve()
PREFIX = "nnUNet_results_PTV_MONAI_DynUNet_Res_"
SUFFIX = "_Student4Stage_1of8_VoxelMean_Alpha05"
DATA = "Dataset501_PTV78"
METHODS = {"KD": "VoxelKD", "CTKD": "VoxelCTKD"}
TEACHER_TRAINER = "nnUNetTrainer_PTVMONAITeacher100"
CONF_WEIGHT = 0.01


def main_root(seed):
    return BASE / (PREFIX + f"Seed{seed}" + SUFFIX)


def teacher_root(seed):
    if seed == 2026:
        return BASE / (PREFIX + "Fold2_Seed2026_AllMethods")
    return main_root(seed)


def new_root(seed):
    return BASE / (PREFIX + f"Seed{seed}" + SUFFIX + "_SoftConf_B2")


def find_source_root():
    return Path(__file__).resolve().parent


def trainer_dir(seed_or_root, name):
    root = seed_or_root
    if isinstance(root, int):
        root = main_root(root)
    return root / DATA / f"{name}__nnUNetPlans__3d_fullres"


def teacher_checkpoint(seed, fold):
    d = trainer_dir(teacher_root(seed), TEACHER_TRAINER) / f"fold_{fold}"
    for name in ("checkpoint_best.pth", "checkpoint_final.pth"):
        p = d / name
        if p.is_file():
            return p, name
    raise FileNotFoundError(
        f"Teacher checkpoint missing in {d} "
        "(looked for checkpoint_best.pth and checkpoint_final.pth)"
    )


def fixed(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError(f"Configuration changed: {path}")
    else:
        with path.open("xb") as f:
            f.write(data)


def restore_original_weight_decay(src):
    if "self.weight_decay = 1e-4" not in src:
        return src, False
    src = src.replace("self.weight_decay = 1e-4", "self.weight_decay = 3e-5")
    src = src.replace(
        'g["weight_decay"] != 1e-4',
        'g["weight_decay"] != 3e-5',
    )
    src = src.replace(
        "VERIFIED SGD weight_decay=0.0001",
        "VERIFIED SGD weight_decay=0.00003",
    )
    return src, True


def patch_distill(src):
    for token in (
        "alpha_hard = 0.5",
        "temperature = 1.0",
        "student_top",
        "target_top",
        "teacher_probs.flip(1)",
        "valid.sum().clamp_min(1)",
        "total_loss = self.alpha_hard * hard_loss + (1.0 - self.alpha_hard) * soft_loss",
    ):
        if token not in src:
            raise ValueError("Unexpected Distill source, missing " + token)

    temp = "    temperature = 1.0\n"
    if src.count(temp) != 1:
        raise ValueError("Expected one temperature attribute")
    src = src.replace(
        temp,
        temp + f"    soft_confidence_weight = {CONF_WEIGHT}\n",
    )

    marker = "    def train_step(self, batch: dict) -> dict:"
    if src.count(marker) != 1:
        raise ValueError("Expected one train_step marker")
    helper = (
        "    def _soft_confidence_penalty(self, student_logits, target):\n"
        "        gt = target[:, 0].long()\n"
        "        valid = (gt == 0) | (gt == 1)\n"
        "        probs = F.softmax(student_logits.float() / float(self.temperature), dim=1)\n"
        "        confidence = (probs * probs).sum(dim=1)\n"
        "        return (confidence * valid).sum() / valid.sum().clamp_min(1)\n\n"
    )
    src = src.replace(marker, helper + marker)

    old_total = (
        "            total_loss = self.alpha_hard * hard_loss + "
        "(1.0 - self.alpha_hard) * soft_loss"
    )
    if src.count(old_total) != 1:
        raise ValueError("Expected one total_loss marker")
    new_total = (
        "            soft_conf = self._soft_confidence_penalty(student_top, target_top)\n"
        "            soft_loss = soft_loss + self.soft_confidence_weight * soft_conf\n"
        + old_total
    )
    src = src.replace(old_total, new_total)
    return src


def run(seed, folds):
    if seed not in (42, 52, 2026):
        raise ValueError(seed)
    ref = find_source_root()
    root = new_root(seed)
    custom = root / "trainers"
    prep = BASE / "nnUNet_preprocessed" / DATA
    exe = shutil.which('nnUNetv2_train')
    if not exe:
        raise FileNotFoundError('nnUNetv2_train missing from the active environment')
    exe = Path(exe)
    if not exe.is_file():
        raise FileNotFoundError(exe)

    files = [
        ref / "nnUNetTrainer_PTV_Distill.py",
        ref / "nnUNetTrainer_PTV_MONAIDynUNet.py",
    ]
    dist, dyn = [p.read_text(encoding="utf-8-sig") for p in files]
    dyn, restored_wd = restore_original_weight_decay(dyn)
    for token in ["PTV_FIXED_SEED", "res_block=True", "width_divisor = 8",
                  "num_stages = 4", "num_stages = 6"] + [
                      "class nnUNetTrainer_PTV" + v + "100(" for v in METHODS.values()
                  ]:
        if token not in dyn:
            raise ValueError("Unexpected architecture source, missing " + token)

    splits = json.loads((prep / "splits_final.json").read_text(encoding="utf-8-sig"))
    if len(splits) != 3:
        raise ValueError("Expected 3 folds")
    plan = json.loads((prep / "nnUNetPlans.json").read_text(encoding="utf-8-sig"))
    refplan = trainer_dir(teacher_root(seed), TEACHER_TRAINER) / "plans.json"
    if refplan.exists():
        saved = json.loads(refplan.read_text(encoding="utf-8-sig"))
        if saved["configurations"]["3d_fullres"] != plan["configurations"]["3d_fullres"]:
            raise ValueError("3d_fullres plans differ from Teacher")

    custom.mkdir(parents=True, exist_ok=True)
    manifest = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files + [prep / "splits_final.json", prep / "nnUNetPlans.json",
                          prep / "dataset.json"]
    }
    fixed(root / "config.lock.json", json.dumps(manifest, indent=2).encode())
    code = patch_distill(dist)
    compile(code, "nnUNetTrainer_PTV_Distill.py", "exec")
    for p in files:
        fixed(
            custom / p.name,
            code.encode("utf8") if p == files[0] else dyn.encode("utf8"),
        )

    env = dict(
        os.environ,
        nnUNet_raw=str(BASE / "nnUNet_raw"),
        nnUNet_preprocessed=str(prep.parent),
        nnUNet_results=str(root),
        nnUNet_extTrainer=str(custom),
        PYTHONPATH=str(custom),
        PTV_FIXED_SEED=str(seed),
        PYTHONUTF8="1",
        PYTHONUNBUFFERED="1",
        nnUNet_compile="false",
        nnUNet_n_proc_DA="8",
    )
    print(
        f"SoftConf B2 | source={ref} | restored_WD={restored_wd} | "
        f"confidence weight={CONF_WEIGHT} | Seed {seed} | {root}",
        flush=True,
    )
    scores = {m: [] for m in METHODS}

    for fold in folds:
        teacher_ck, teacher_kind = teacher_checkpoint(seed, fold)
        if teacher_kind != "checkpoint_best.pth":
            print(
                f"WARNING: Seed {seed} Fold {fold} teacher best missing; "
                f"using {teacher_kind}. Teacher differs from original KD/CTKD run.",
                flush=True,
            )
        env["NNUNET_TEACHER_CHECKPOINT"] = str(teacher_ck)

        for m, v in METHODS.items():
            name = "nnUNetTrainer_PTV" + v + "100"
            d = trainer_dir(root, name) / f"fold_{fold}"
            summary = d / "validation" / "summary.json"
            final = d / "checkpoint_final.pth"
            if not (summary.is_file() and final.is_file()):
                args = [str(exe), "501", "3d_fullres", str(fold), "-tr", name]
                if final.exists():
                    args.append("--val")
                elif (d / "checkpoint_latest.pth").is_file():
                    args.append("--c")
                print("START", seed, fold, m, *args[6:], flush=True)
                log = root / f"{m}_fold{fold}.log"
                with log.open("a", encoding="utf8") as fp:
                    with subprocess.Popen(
                        args, cwd=custom, env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, encoding="utf8",
                        errors="replace",
                    ) as proc:
                        for line in proc.stdout:
                            fp.write(line)
                            fp.flush()
                            if any(x in line for x in (
                                "VERIFIED", "Epoch ", "Loaded frozen", "Error",
                                "out of memory", "Mean Validation Dice",
                            )):
                                print(line.strip(), flush=True)
                        if proc.wait():
                            raise RuntimeError(f"See {log}")
            if not final.is_file():
                raise FileNotFoundError(final)
            j = json.loads(summary.read_text(encoding="utf-8-sig"))
            ids = {Path(x["reference_file"]).name.split(".")[0] for x in j["metric_per_case"]}
            if ids != set(splits[fold]["val"]):
                raise ValueError(f"Validation cases differ for fold {fold} {m}")
            new_dice = float(j["foreground_mean"]["Dice"])
            if not math.isfinite(new_dice):
                raise ValueError("Invalid Dice")

            scores[m].append(new_dice)
            print(f"{m} fold {fold} Dice={new_dice:.6f}", flush=True)

    for m, vals in scores.items():
        msg = f"{m:8} " + " ".join(f"{v:.6f}" for v in vals) + f" mean={sum(vals)/len(vals):.6f}"
        print(msg, flush=True)
    print("DONE seed", seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=[42, 52, 2026])
    parser.add_argument("folds", type=int, nargs="+", choices=[0, 1, 2])
    a = parser.parse_args()
    run(a.seed, a.folds)
