"""Final-weight test evaluation for KiTS LS / Robust / TA baselines."""
import csv
import fcntl
import json
import math
import os
import shutil
import subprocess
from pathlib import Path

BASE = Path(os.environ.get("KITS_BASE", ".")).resolve()
DATASET = "Dataset501_KiTS19"
PLAN_S = "nnUNetPlansStudentEighth5p64"
PLAN_Q = "nnUNetPlansStudentQuarter5p64"
PLAN_T = "nnUNetPlansStudentHalf5p64"
TRAIN_ROOT = BASE / "kits_baselines_warmup_v1"
OUTROOT = BASE / "kits_baselines_test_v1"
TEST_PREP = BASE / "s42_locked_final_best/test_prep"
TRAINER_DIR = TRAIN_ROOT / "trainer"
SEEDS = (2024, 42, 3407)
FOLDS = (0, 1, 2)
SEED_TEACHER = {
    2024: BASE / "nnUNet_results_dyn/seed_2024" / DATASET /
          ("nnUNetTrainer_DynTeacher__" + PLAN_T + "__3d_fullres"),
    42: BASE / "s42_warmup_final/results" / DATASET /
        ("nnUNetTrainer_DynTeacher__" + PLAN_T + "__3d_fullres"),
    3407: BASE / "s3407_warmup_final/results" / DATASET /
          ("nnUNetTrainer_DynTeacher__" + PLAN_T + "__3d_fullres"),
}
JOBS = {
    "LS": {"trainer": "nnUNetTrainer_DynNoDSLS", "plan": PLAN_S, "teacher": "none"},
    "Robust": {"trainer": "nnUNetTrainer_DynNoDSRobust", "plan": PLAN_S, "teacher": "teacher"},
    "TA": {"trainer": "nnUNetTrainer_DynNoDSTA", "plan": PLAN_S, "teacher": "assistant"},
}

OUTROOT.mkdir(parents=True, exist_ok=True)
lock = open(OUTROOT / "queue.lock", "a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

test_splits = json.load(open(TEST_PREP / DATASET / "splits_final.json", encoding="utf-8"))
for fold in FOLDS:
    assert len(test_splits[fold]["val"]) == 70

header = ["seed", "fold", "method", "checkpoint", "n", "kidney_dice", "tumor_dice", "mean_dice"]
scores_path = OUTROOT / "scores_test.csv"
rows = {}
if scores_path.exists():
    for row in csv.DictReader(scores_path.open(encoding="utf-8")):
        if not str(row.get("seed", "")).isdigit():
            continue
        rows[(int(row["seed"]), int(row["fold"]), row["method"])] = row


def write_scores():
    with scores_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for row in rows.values():
            writer.writerow([row.get(column, "") for column in header])


def teacher_for(seed, fold, method):
    kind = JOBS[method]["teacher"]
    if kind == "none":
        return None
    if kind == "teacher":
        return SEED_TEACHER[seed]
    return (TRAIN_ROOT / f"results_s{seed}" / DATASET /
            ("nnUNetTrainer_DynNoDSAssistant__" + PLAN_Q + "__3d_fullres"))


for seed in SEEDS:
    for fold in FOLDS:
        for method in ("LS", "Robust", "TA"):
            spec = JOBS[method]
            src = (TRAIN_ROOT / f"results_s{seed}" / DATASET /
                   (spec["trainer"] + "__" + spec["plan"] + "__3d_fullres") /
                   f"fold_{fold}" / "checkpoint_final.pth")
            if not src.is_file():
                continue
            teacher = teacher_for(seed, fold, method)
            if teacher is not None:
                assert (teacher / f"fold_{fold}" / "checkpoint_final.pth").is_file(), teacher
            out_results = OUTROOT / f"results_s{seed}"
            out_folder = (out_results / DATASET /
                          (spec["trainer"] + "__" + spec["plan"] + "__3d_fullres") /
                          f"fold_{fold}")
            out_folder.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out_folder / "checkpoint_final.pth")
            env = os.environ.copy()
            env.update({
                "nnUNet_raw": str(BASE / "nnunet_raw"),
                "nnUNet_preprocessed": str(TEST_PREP),
                "nnUNet_extTrainer": str(TRAINER_DIR),
                "nnUNet_results": str(out_results),
                "nnUNet_n_proc_DA": "12",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "nnUNet_compile": "0",
                "KITS_SEED": str(seed),
                "KITS_BATCH_SIZE": "16",
                "KITS_NUM_EPOCHS": "100",
                "KITS_NUM_ITERS": "150",
                "KITS_NUM_VAL_ITERS": "50",
                "KITS_KD_ALPHA": "0.5",
                "KITS_KD_TEMPERATURE": "1.0",
                "KITS_SAVE_EVERY": "5",
                "KITS_LS_EPSILON": "0.1",
                "KITS_WARMUP_ENABLED": "0" if method == "LS" else "1",
                "KITS_WARMUP_HARD_EPOCHS": "0" if method == "LS" else "20",
                "KITS_WARMUP_RAMP_EPOCHS": "0" if method == "LS" else "20",
                "PYTHONUNBUFFERED": "1",
            })
            env.pop("KITS_TEACHER_MODEL_FOLDER", None)
            if teacher is not None:
                env["KITS_TEACHER_MODEL_FOLDER"] = str(teacher)
            cmd = ["nnUNetv2_train", "501", "3d_fullres", str(fold),
                   "-tr", spec["trainer"], "-p", spec["plan"], "--val"]
            log = OUTROOT / f"test_s{seed}_f{fold}_{method}.log"
            print("START", seed, fold, method, flush=True)
            with log.open("a", encoding="utf-8") as out:
                subprocess.run(cmd, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
            summary = out_folder / "validation/summary.json"
            assert summary.is_file(), summary
            report = json.load(open(summary, encoding="utf-8"))
            cases = [Path(row["reference_file"]).name.split(".")[0]
                     for row in report["metric_per_case"]]
            assert sorted(cases) == sorted(test_splits[fold]["val"]), \
                "Test cases do not match split"
            values = [report["mean"]["1"]["Dice"], report["mean"]["2"]["Dice"],
                      report["foreground_mean"]["Dice"]]
            assert all(map(math.isfinite, values)), values
            rows[(seed, fold, method)] = {
                "seed": seed, "fold": fold, "method": method, "checkpoint": "final",
                "n": len(cases), "kidney_dice": values[0], "tumor_dice": values[1],
                "mean_dice": values[2],
            }
            write_scores()
            print("TEST_RESULT", seed, fold, method, len(cases),
                  round(values[0], 6), round(values[1], 6), round(values[2], 6), flush=True)

write_scores()
Path(OUTROOT / "completed").touch()
print("DONE KiTS baseline tests", flush=True)
