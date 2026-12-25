"""KiTS19 LS / Robust / TA baselines, warmup protocol, 3 seeds x 3 folds."""
import csv
import fcntl
import json
import math
import os
import subprocess
from pathlib import Path

BASE = Path(os.environ.get("KITS_BASE", ".")).resolve()
ROOT = BASE / "kits_baselines_warmup_v1"
DATASET = "Dataset501_KiTS19"
PLAN_S = "nnUNetPlansStudentEighth5p64"
PLAN_Q = "nnUNetPlansStudentQuarter5p64"
PLAN_T = "nnUNetPlansStudentHalf5p64"
SEEDS = (2024, 42, 3407)
FOLDS = (0, 1, 2)
TASK_SPEC = os.environ.get("KITS_BASELINE_SPEC", "").strip()
if TASK_SPEC:
    TASKS = []
    for token in TASK_SPEC.split(","):
        seed_text, fold_text = token.split(":", 1)
        TASKS.append((int(seed_text), int(fold_text)))
else:
    TASKS = [(seed, fold) for seed in SEEDS for fold in FOLDS]
assert len(set(TASKS)) == len(TASKS), "duplicate tasks in KITS_BASELINE_SPEC"
ONLY_TEXT = os.environ.get("KITS_BASELINE_ONLY", "").strip()
SKIP_TEXT = os.environ.get("KITS_BASELINE_SKIP", "").strip()
ONLY_METHODS = {token for token in ONLY_TEXT.split(",") if token}
SKIP_METHODS = {token for token in SKIP_TEXT.split(",") if token}
TRAINER_DIR = ROOT / "trainer"
PREPROCESSED = BASE / "nnunet_preprocessed"
SEED_TEACHER = {
    2024: BASE / "nnUNet_results_dyn/seed_2024" / DATASET /
          ("nnUNetTrainer_DynTeacher__" + PLAN_T + "__3d_fullres"),
    42: BASE / "s42_warmup_final/results" / DATASET /
        ("nnUNetTrainer_DynTeacher__" + PLAN_T + "__3d_fullres"),
    3407: BASE / "s3407_warmup_final/results" / DATASET /
          ("nnUNetTrainer_DynTeacher__" + PLAN_T + "__3d_fullres"),
}
ASSISTANT_TRAINER = "nnUNetTrainer_DynNoDSAssistant"
TA_TRAINER = "nnUNetTrainer_DynNoDSTA"

SPECS = {
    "LS": {
        "trainer": "nnUNetTrainer_DynNoDSLS", "plan": PLAN_S,
        "warmup": False, "teacher": None, "score_method": "LS",
    },
    "Robust": {
        "trainer": "nnUNetTrainer_DynNoDSRobust", "plan": PLAN_S,
        "warmup": True, "teacher": "teacher", "score_method": "Robust",
    },
    "Assistant": {
        "trainer": ASSISTANT_TRAINER, "plan": PLAN_Q,
        "warmup": True, "teacher": "teacher", "score_method": "TA_assistant",
    },
    "TA": {
        "trainer": TA_TRAINER, "plan": PLAN_S,
        "warmup": True, "teacher": "assistant", "score_method": "TA",
    },
}
METHOD_ORDER = ("LS", "Robust", "Assistant", "TA")
if ONLY_METHODS:
    METHOD_ORDER = tuple(method for method in METHOD_ORDER if method in ONLY_METHODS)

lock = open(ROOT / "queue.lock", "a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

splits = json.load(open(BASE / "splits_seed_42/splits_final.json", encoding="utf-8"))
prepared_splits = json.load(
    open(PREPROCESSED / DATASET / "splits_final.json", encoding="utf-8")
)
assert splits == prepared_splits
for seed in SEEDS:
    for fold in FOLDS:
        assert (SEED_TEACHER[seed] / f"fold_{fold}" / "checkpoint_final.pth").is_file()

(ROOT / "logs").mkdir(exist_ok=True)
header = [
    "seed", "fold", "method", "trainer", "plan", "checkpoint", "n",
    "kidney_dice", "tumor_dice", "mean_dice", "ls_epsilon",
    "warmup_hard_epochs", "warmup_ramp_epochs", "target_alpha", "temperature",
]
scores_path = ROOT / "scores.csv"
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
    spec = SPECS[method]
    if spec["teacher"] is None:
        return None
    if spec["teacher"] == "teacher":
        teacher = SEED_TEACHER[seed]
    else:
        teacher = (ROOT / f"results_s{seed}" / DATASET /
                   (ASSISTANT_TRAINER + "__" + PLAN_Q + "__3d_fullres"))
    assert (teacher / f"fold_{fold}" / "checkpoint_final.pth").is_file(), teacher
    return teacher


def validate(seed, fold, method, folder, log, teacher):
    spec = SPECS[method]
    final = folder / "checkpoint_final.pth"
    summary = folder / "validation/summary.json"
    assert final.is_file(), final
    assert summary.is_file(), summary
    debug = json.load(open(folder / "debug.json", encoding="utf-8"))
    assert [int(debug[key]) for key in
            ("batch_size", "num_epochs", "num_iterations_per_epoch",
             "num_val_iterations_per_epoch")] == [16, 100, 150, 50], debug
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    assert any(f"KITS_SEED={seed}" in line for line in lines), "Seed marker missing"
    if method == "LS":
        assert any("KITS_LS epsilon=" in line for line in lines), "LS marker missing"
        assert not any("KITS_WARMUP" in line for line in lines), "LS got warmup markers"
        assert not any("Loaded checkpoint_final.pth" in line for line in lines), \
            "LS loaded a teacher"
    else:
        assert any("Loaded checkpoint_final.pth" in line and str(teacher) in line
                   and "CTKD=False" in line for line in lines), \
            "Teacher load marker missing or mismatched"
        assert any(
            f"KITS_WARMUP enabled hard_epochs=20 ramp_epochs=20 target_alpha=0.5" in line
            for line in lines
        ), "Warmup configuration marker missing"
        for epoch, expected in ((1, "0.000000"), (20, "0.000000"), (21, "0.025000"),
                                (40, "0.500000"), (100, "0.500000")):
            marker = f"KITS_WARMUP epoch={epoch} alpha={expected}"
            assert any(marker in line for line in lines), \
                "Warmup epoch marker missing: " + marker
    if method == "Robust":
        assert any("KITS_ROBUST confidence_weighted_kl=True" in line for line in lines), \
            "Robust marker missing"
    if method == "Assistant":
        assert any("KITS_TA_STAGE=assistant" in line for line in lines), \
            "Assistant stage marker missing"
    if method == "TA":
        assert any("KITS_TA_STAGE=student" in line for line in lines), \
            "TA stage marker missing"
    report = json.load(open(summary, encoding="utf-8"))
    cases = [Path(row["reference_file"]).name.split(".")[0]
             for row in report["metric_per_case"]]
    assert sorted(cases) == sorted(splits[fold]["val"]), \
        "Validation cases do not match split"
    values = [report["mean"]["1"]["Dice"], report["mean"]["2"]["Dice"],
              report["foreground_mean"]["Dice"]]
    assert all(map(math.isfinite, values)), values
    return len(cases), values


def run(seed, fold, method):
    spec = SPECS[method]
    results_root = ROOT / f"results_s{seed}"
    folder = (results_root / DATASET / (spec["trainer"] + "__" + spec["plan"] + "__3d_fullres") /
              f"fold_{fold}")
    final = folder / "checkpoint_final.pth"
    summary = folder / "validation/summary.json"
    log = ROOT / "logs" / f"s{seed}_f{fold}_{method}.log"
    teacher = teacher_for(seed, fold, method)

    if not (final.exists() and summary.exists()):
        cmd = ["nnUNetv2_train", "501", "3d_fullres", str(fold),
               "-tr", spec["trainer"], "-p", spec["plan"]]
        if final.exists():
            cmd.append("--val")
        elif (folder / "checkpoint_latest.pth").exists():
            cmd.append("--c")
        env = os.environ.copy()
        env.update({
            "nnUNet_raw": str(BASE / "nnunet_raw"),
            "nnUNet_preprocessed": str(PREPROCESSED),
            "nnUNet_extTrainer": str(TRAINER_DIR),
            "nnUNet_results": str(results_root),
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
            "KITS_WARMUP_ENABLED": "1" if spec["warmup"] else "0",
            "KITS_WARMUP_HARD_EPOCHS": "20" if spec["warmup"] else "0",
            "KITS_WARMUP_RAMP_EPOCHS": "20" if spec["warmup"] else "0",
            "PYTHONUNBUFFERED": "1",
        })
        env.pop("KITS_TEACHER_MODEL_FOLDER", None)
        if teacher is not None:
            env["KITS_TEACHER_MODEL_FOLDER"] = str(teacher)
        print("START", seed, fold, method, flush=True)
        with log.open("a", encoding="utf-8") as out:
            subprocess.run(cmd, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)

    n, values = validate(seed, fold, method, folder, log, teacher)
    row = {
        "seed": seed, "fold": fold, "method": spec["score_method"],
        "trainer": spec["trainer"], "plan": spec["plan"], "checkpoint": "final",
        "n": n, "kidney_dice": values[0], "tumor_dice": values[1],
        "mean_dice": values[2], "ls_epsilon": 0.1 if method == "LS" else "",
        "warmup_hard_epochs": 20 if spec["warmup"] else 0,
        "warmup_ramp_epochs": 20 if spec["warmup"] else 0,
        "target_alpha": 0.5 if spec["warmup"] else 0.0,
        "temperature": 1.0,
    }
    rows[(seed, fold, row["method"])] = row
    write_scores()
    print("VALIDATION_RESULT", seed, fold, row["method"], n,
          round(values[0], 6), round(values[1], 6), round(values[2], 6), flush=True)


for seed, fold in TASKS:
    for method in METHOD_ORDER:
        if f"{seed}:{fold}:{method}" in SKIP_METHODS:
            continue
        run(seed, fold, method)

write_scores()
Path(ROOT / "completed").touch()
print("DONE KiTS LS/Robust/TA baselines, tasks:", TASKS, flush=True)
