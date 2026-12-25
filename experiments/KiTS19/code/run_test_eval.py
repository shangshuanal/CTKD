"""Evaluate the selected KiTS final models on the per-fold 70-case test sets.

For each fold, the test split is the complement of that fold's 119 train and
21 validation cases. Checkpoints are copied into an isolated results tree and
evaluated with nnUNetv2_train --val; original training results are untouched.
"""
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
PLAN_TEACHER = "nnUNetPlansStudentHalf5p64"
PLAN_STUDENT = "nnUNetPlansStudentEighth5p64"
OUTROOT = BASE / "test_eval_adopted_3fold"
TEST_PREP = BASE / "s42_locked_final_best/test_prep"
PY = "nnUNetv2_train"

OUTROOT.mkdir(parents=True, exist_ok=True)
lock = open(OUTROOT / "queue.lock", "a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

cur_splits = json.load(open(BASE / "splits_seed_42/splits_final.json", encoding="utf-8"))
test_splits = json.load(open(TEST_PREP / DATASET / "splits_final.json", encoding="utf-8"))
all_cases = set().union(*[set(s["train"]) | set(s["val"]) for s in cur_splits])
for fold in range(3):
    expected = all_cases - (set(cur_splits[fold]["train"]) | set(cur_splits[fold]["val"]))
    assert set(test_splits[fold]["train"]) == set(cur_splits[fold]["train"])
    assert set(test_splits[fold]["val"]) == expected
    assert len(test_splits[fold]["val"]) == 70

TRAINERS = {
    "Teacher": ("nnUNetTrainer_DynTeacher", PLAN_TEACHER),
    "Student": ("nnUNetTrainer_DynNoDSStudent", PLAN_STUDENT),
    "KD": ("nnUNetTrainer_DynNoDSKD", PLAN_STUDENT),
    "CTKD": ("nnUNetTrainer_DynNoDSCTKD", PLAN_STUDENT),
}


def make_job(seed, method, fold):
    trainer, plan = TRAINERS[method]
    trainer_dir = None
    teacher_dir = None
    seed_num = None
    if seed == "s2024":
        seed_num = 2024
        locked = BASE / "s2024_locked_final_best"
        if method == "Student" and fold == 0:
            locked = BASE / "s2024_fold0_student_repeat2"
        teacher_dir = (BASE / "nnUNet_results_dyn/seed_2024" / DATASET /
                       ("nnUNetTrainer_DynTeacher__" + PLAN_TEACHER + "__3d_fullres"))
        if method == "Teacher":
            src = teacher_dir / f"fold_{fold}" / "checkpoint_final.pth"
            trainer_dir = locked / "trainer"
        elif method == "Student":
            src = (locked / "results" / DATASET /
                   ("nnUNetTrainer_DynNoDSStudent__" + PLAN_STUDENT + "__3d_fullres") /
                   f"fold_{fold}" / "checkpoint_final.pth")
            trainer_dir = locked / "trainer"
        else:
            if fold == 1 and os.environ.get("KITS_FRESH_RUN") != "1":
                base = BASE / "s2024_warmup_final_f1_repeat1"
            else:
                base = BASE / "s2024_warmup_final"
            trainer_dir = base / "trainer"
            src = (base / "results" / DATASET /
                   (trainer + "__" + plan + "__3d_fullres") /
                   f"fold_{fold}" / "checkpoint_final.pth")
    else:
        if seed == "s42":
            seed_num = 42
            base = BASE / "s42_warmup_final"
        elif seed == "s3407":
            seed_num = 3407
            base = BASE / "s3407_warmup_final"
        else:
            raise ValueError(seed)
        trainer_dir = base / "trainer"
        results = base / "results" / DATASET
        teacher_dir = results / ("nnUNetTrainer_DynTeacher__" + PLAN_TEACHER + "__3d_fullres")
        src = (results / (trainer + "__" + plan + "__3d_fullres") /
               f"fold_{fold}" / "checkpoint_final.pth")
    selected = {
        (2024,0,"CTKD"): "s2024_fold0_ctkd_repeat2",
        (3407,1,"Student"): "s3407_warmup_final_repeat1",
        (3407,2,"Student"): "s3407_warmup_final_repeat1",
        (3407,1,"CTKD"): "s3407_warmup_final_repeat1",
        (3407,2,"CTKD"): "s3407_ctkd_fold2_repeat2",
    }.get((seed_num,fold,method))
    if selected and os.environ.get("KITS_FRESH_RUN") != "1":
        trainer_dir = BASE / selected / "trainer"
        src = BASE / selected / "results" / DATASET / (trainer + "__" + plan + "__3d_fullres") / f"fold_{fold}" / "checkpoint_final.pth"
    assert src.is_file(), src
    out_results = OUTROOT / seed
    out_folder = out_results / DATASET / (trainer + "__" + plan + "__3d_fullres") / f"fold_{fold}"
    return {
        "seed": seed,
        "seed_num": seed_num,
        "fold": fold,
        "method": method,
        "trainer": trainer,
        "plan": plan,
        "source_checkpoint": src,
        "trainer_dir": trainer_dir,
        "teacher_dir": teacher_dir,
        "out_results": out_results,
        "out_folder": out_folder,
    }


jobs = []
for fold in range(3):
    for seed in ("s2024", "s42", "s3407"):
        for method in ("Teacher", "Student", "KD", "CTKD"):
            jobs.append(make_job(seed, method, fold))

# Copy only the final checkpoints into the isolated test results tree.
for job in jobs:
    dst = job["out_folder"] / "checkpoint_final.pth"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(job["source_checkpoint"], dst)

manifest = [
    {
        "seed": job["seed"],
        "seed_num": job["seed_num"],
        "fold": job["fold"],
        "method": job["method"],
        "trainer": job["trainer"],
        "plan": job["plan"],
        "source_checkpoint": str(job["source_checkpoint"]),
        "trainer_dir": str(job["trainer_dir"]),
        "teacher_dir": None if job["teacher_dir"] is None else str(job["teacher_dir"]),
        "out_folder": str(job["out_folder"]),
    }
    for job in jobs
]
(OUTROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

header = ["seed", "fold", "method", "checkpoint", "n", "kidney_dice", "tumor_dice", "mean_dice"]
rows = []


def write_scores():
    with open(OUTROOT / "scores_test.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def read_summary(job):
    summary = job["out_folder"] / "validation/summary.json"
    if not summary.is_file():
        return None
    report = json.load(open(summary, encoding="utf-8"))
    cases = [Path(row["reference_file"]).name.split(".")[0]
             for row in report["metric_per_case"]]
    if sorted(cases) != sorted(test_splits[job["fold"]]["val"]):
        raise RuntimeError(f"Summary cases do not match test split: {summary}")
    values = [
        report["mean"]["1"]["Dice"],
        report["mean"]["2"]["Dice"],
        report["foreground_mean"]["Dice"],
    ]
    if not all(map(math.isfinite, values)):
        raise RuntimeError(f"Non-finite metrics in {summary}")
    return [job["seed"], job["fold"], job["method"], "final", len(cases), *values]


for job in jobs:
    existing = read_summary(job)
    if existing is not None:
        rows.append(existing)
        write_scores()
        print("SKIP", job["seed"], job["method"], f"fold_{job['fold']}", existing, flush=True)
        continue
    env = os.environ.copy()
    env.update({
        "nnUNet_raw": str(BASE / "nnunet_raw"),
        "nnUNet_preprocessed": str(TEST_PREP),
        "nnUNet_extTrainer": str(job["trainer_dir"]),
        "nnUNet_results": str(job["out_results"]),
        "nnUNet_n_proc_DA": "12",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "nnUNet_compile": "0",
        "KITS_SEED": str(job["seed_num"]),
        "KITS_BATCH_SIZE": "16",
        "KITS_NUM_EPOCHS": "100",
        "KITS_NUM_ITERS": "150",
        "KITS_NUM_VAL_ITERS": "50",
        "KITS_KD_ALPHA": "0.5",
        "KITS_KD_TEMPERATURE": "1.0",
        "KITS_WARMUP_ENABLED": "1",
        "KITS_WARMUP_HARD_EPOCHS": "20",
        "KITS_WARMUP_RAMP_EPOCHS": "20",
        "PYTHONUNBUFFERED": "1",
    })
    env.pop("KITS_TEACHER_MODEL_FOLDER", None)
    if job["teacher_dir"] is not None:
        env["KITS_TEACHER_MODEL_FOLDER"] = str(job["teacher_dir"])
    cmd = [PY, "501", "3d_fullres", str(job["fold"]),
           "-tr", job["trainer"], "-p", job["plan"], "--val"]
    log = OUTROOT / f"test_{job['seed']}_{job['method']}_fold{job['fold']}.log"
    print("START", job["seed"], job["method"], f"fold_{job['fold']}", flush=True)
    with log.open("a", encoding="utf-8") as out:
        subprocess.run(cmd, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
    existing = read_summary(job)
    if existing is None:
        raise RuntimeError(f"Validation summary missing after run: {job['out_folder']}")
    rows.append(existing)
    write_scores()
    print("VALIDATION_RESULT", existing, flush=True)

Path(OUTROOT / "completed").touch()
print("DONE test evaluation, all seeds/folds/methods", flush=True)
