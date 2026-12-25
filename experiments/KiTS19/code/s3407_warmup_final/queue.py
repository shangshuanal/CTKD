"""Seed 3407 new-protocol queue: Teacher, Student, KD and CTKD.

Uses the fixed split seed 42. Trains the Teacher from scratch with batch 16,
then trains the Student baseline, KD and CTKD from scratch. Validation
metrics only.
"""
import csv
import fcntl
import json
import math
import os
import subprocess
from pathlib import Path

lock = open("queue.lock", "a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

DATASET = "Dataset501_KiTS19"
PLAN = "nnUNetPlansStudentEighth5p64"
PLAN_TEACHER = "nnUNetPlansStudentHalf5p64"
BASE = Path(os.environ.get("KITS_BASE", ".")).resolve()
root = Path(os.environ["nnUNet_results"]) / DATASET
teacher = Path(os.environ["SOURCE_TEACHER"])
expected_teacher = root / ("nnUNetTrainer_DynTeacher__" + PLAN_TEACHER + "__3d_fullres")
assert teacher.resolve() == expected_teacher.resolve(), (teacher, expected_teacher)

splits = json.load(open(BASE / "splits_seed_42/splits_final.json", encoding="utf-8"))
prepared_splits = json.load(
    open(Path(os.environ["nnUNet_preprocessed"]) / DATASET / "splits_final.json", encoding="utf-8")
)
assert splits == prepared_splits
assert int(os.environ["KITS_SEED"]) == 3407
assert int(os.environ["KITS_WARMUP_ENABLED"]) == 1
assert int(os.environ["KITS_WARMUP_HARD_EPOCHS"]) == 20
assert int(os.environ["KITS_WARMUP_RAMP_EPOCHS"]) == 20
assert float(os.environ["KITS_KD_ALPHA"]) == 0.5
assert float(os.environ["KITS_KD_TEMPERATURE"]) == 1.0
alpha = float(os.environ["KITS_KD_ALPHA"])

METHODS = {
    "Teacher": {"trainer": "nnUNetTrainer_DynTeacher", "plan": PLAN_TEACHER,
                "warmup": False, "needs_teacher": False},
    "Student": {"trainer": "nnUNetTrainer_DynNoDSStudent", "plan": PLAN,
                "warmup": False, "needs_teacher": False},
    "KD": {"trainer": "nnUNetTrainer_DynNoDSKD", "plan": PLAN,
           "warmup": True, "needs_teacher": True},
    "CTKD": {"trainer": "nnUNetTrainer_DynNoDSCTKD", "plan": PLAN,
             "warmup": True, "needs_teacher": True},
}

header = [
    "fold", "method", "checkpoint", "n", "kidney_dice", "tumor_dice", "mean_dice",
    "seed", "warmup_hard_epochs", "warmup_ramp_epochs", "target_alpha", "temperature",
]
rows = []


def write_scores():
    with open("scores.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def run(method, fold):
    spec = METHODS[method]
    trainer = spec["trainer"]
    plan = spec["plan"]
    folder = root / (trainer + "__" + plan + "__3d_fullres") / f"fold_{fold}"
    final = folder / "checkpoint_final.pth"
    summary = folder / "validation/summary.json"
    env = os.environ.copy()
    log = Path(f"{method}_fold{fold}.log")

    if spec["needs_teacher"]:
        teacher_checkpoint = teacher / f"fold_{fold}" / "checkpoint_final.pth"
        assert teacher_checkpoint.is_file(), teacher_checkpoint
        env["KITS_TEACHER_MODEL_FOLDER"] = str(teacher)

    if not (final.exists() and summary.exists()):
        cmd = ["nnUNetv2_train", "501", "3d_fullres", str(fold),
               "-tr", trainer, "-p", plan]
        if final.exists():
            cmd.append("--val")
        elif (folder / "checkpoint_latest.pth").exists():
            cmd.append("--c")
        print("START", *cmd, flush=True)
        with log.open("a", encoding="utf-8") as out:
            subprocess.run(cmd, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)

    assert final.is_file(), final
    assert summary.is_file(), summary
    debug = json.load(open(folder / "debug.json", encoding="utf-8"))
    assert [int(debug[key]) for key in
            ("batch_size", "num_epochs", "num_iterations_per_epoch", "num_val_iterations_per_epoch")] == [
        16, 100, 150, 50], debug
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    assert any("KITS_SEED=3407" in line for line in lines), "Seed marker missing"
    if spec["warmup"]:
        assert any("Loaded checkpoint_final.pth" in line and str(teacher) in line
                   and ("CTKD=" + str(method == "CTKD")) in line for line in lines), \
            "Teacher load marker missing or mismatched"
        assert any(
            f"KITS_WARMUP enabled hard_epochs=20 ramp_epochs=20 target_alpha={alpha}" in line
            for line in lines
        ), "Warmup configuration marker missing"
        for epoch, expected in ((1, "0.000000"), (20, "0.000000"), (21, "0.025000"),
                                (40, "0.500000"), (100, "0.500000")):
            marker = f"KITS_WARMUP epoch={epoch} alpha={expected}"
            assert any(marker in line for line in lines), "Warmup epoch marker missing: " + marker

    report = json.load(open(summary, encoding="utf-8"))
    cases = [Path(row["reference_file"]).name.split(".")[0]
             for row in report["metric_per_case"]]
    assert sorted(cases) == sorted(splits[fold]["val"]), "Validation cases do not match split"
    values = [
        report["mean"]["1"]["Dice"],
        report["mean"]["2"]["Dice"],
        report["foreground_mean"]["Dice"],
    ]
    assert all(map(math.isfinite, values)), values
    warm_hard = 20 if spec["warmup"] else 0
    warm_ramp = 20 if spec["warmup"] else 0
    target_alpha = alpha if spec["warmup"] else 0.0
    row = [fold, method, "final", len(cases), *values, 3407,
           warm_hard, warm_ramp, target_alpha, 1.0]
    rows.append(row)
    write_scores()
    print("VALIDATION_RESULT", row, flush=True)


for fold in range(3):
    for method in ("Teacher", "Student", "KD", "CTKD"):
        run(method, fold)

Path("completed").touch()
print("DONE Seed 3407 new protocol: Teacher, Student, KD, CTKD, validation only", flush=True)
