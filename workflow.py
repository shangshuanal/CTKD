"""Run a single task outside the public checkout. Default is a dry run."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parent
SEEDS = {
    "Brain3": (62, 72, 82),
    "Brain4": (42, 52, 62),
    "Breast10K": (62, 72, 82),
    "MRI4x": (42, 52, 62),
    "CBCT": (42, 52, 62),
    "ClinicalDose": (42, 143, 3407),
    "OpenKBP_L1": (42, 143, 3407),
    "LiTS17": (42, 62, 82),
    "PTV": (42, 52, 2026),
    "KiTS19": (2024, 42, 3407),
}
FOLDS = (1, 2, 3)
KDATA = "Dataset501_KiTS19"


def validate_folds(task, w):
    if task not in (
        "Brain3",
        "Brain4",
        "Breast10K",
        "KiTS19",
        "PTV",
        "ClinicalDose",
        "LiTS17",
    ):
        return
    from tools.prepare_splits import verify
    from tools.generate_folds import signature

    if task in ("Brain3", "Brain4", "Breast10K"):
        paths = [w / "splits" / f"fold_{i}.json" for i in FOLDS]
    elif task == "KiTS19":
        paths = [
            w / "splits_seed_42" / n
            for n in ("splits_final.json", "external_test_cases.json")
        ]
    elif task == "LiTS17":
        paths = [w / f"split_lock_s42_f{i}.json" for i in range(3)]
    elif task == "PTV":
        paths = [
            w / "nnUNet_preprocessed/Dataset501_PTV78/splits_final.json",
            w / "data/nnunet_outer_test_folds.json",
        ]
    else:
        paths = [w / "clinical_cache_128/splits_nested10.json"]
    raw = {p.name: p.read_bytes() for p in paths}
    counts = verify(task, raw)
    digest = signature(task, {k: json.loads(v) for k, v in raw.items()})
    expected = json.loads((REPO / "tools/fold_signatures.json").read_text())
    if digest != expected[task]:
        raise ValueError("Cohort or ordering differs from the adopted folds")
    print(task, "verified folds", counts)


def stage_source(task, work, init):
    source = REPO / "experiments" / task if task == "Brain4" else REPO / "experiments" / task / "code"
    if init:
        work.mkdir(parents=True, exist_ok=False)
    for path in source.rglob("*"):
        if "bundles" in path.relative_to(source).parts:
            continue
        if path.suffix not in {".py", ".json", ".txt"} or not path.is_file():
            continue
        dest = work / path.relative_to(source)
        if init:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        elif not dest.is_file() or dest.read_bytes() != path.read_bytes():
            raise RuntimeError(
                f"Working source differs: {dest.name}. Initialize a new directory."
            )
    marker = work / ".ctkd-task"
    if init:
        marker.write_text(task)
    elif marker.read_text() != task:
        raise ValueError("Workspace belongs to another task")


def setup_kits(w):
    prep = w / "nnunet_preprocessed" / KDATA
    splits = w / "splits_seed_42"
    for plan in w.glob("nnUNetPlansStudent*.json"):
        shutil.copyfile(plan, prep / plan.name)
    shutil.copyfile(splits / "splits_final.json", prep / "splits_final.json")
    inner = json.loads((prep / "splits_final.json").read_text())
    tests = json.loads((splits / "external_test_cases.json").read_text())
    test = w / "s42_locked_final_best/test_prep" / KDATA
    test.mkdir(parents=True)
    for path in prep.iterdir():
        if path.name != "splits_final.json":
            (test / path.name).symlink_to(path, target_is_directory=path.is_dir())
    (test / "splits_final.json").write_text(
        json.dumps(
            [dict(train=part["train"], val=ids) for part, ids in zip(inner, tests)]
        )
    )
    for group in ["kits_baselines_warmup_v1"] + [
        f"s{s}_warmup_final" for s in SEEDS["KiTS19"]
    ]:
        dest = w / group / "trainer"
        dest.mkdir(parents=True)
        for trainer in w.glob("nnUNetTrainer_*.py"):
            shutil.copyfile(trainer, dest / trainer.name)


def workflow(task, stage, w, execute=False, archive=None):
    seeds = SEEDS[task]
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("KITS_", "nnUNet_", "PTV_"))
    }
    env.update(
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        BREAST_DATA_ROOT=str(w / "data"),
        KITS_BASE=str(w),
        KITS_FRESH_RUN="1",
        PTV_BASE=str(w),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MICRO_BATCH="8",
    )
    if task in ("KiTS19", "PTV"):
        prefix = "nnunet" if task == "KiTS19" else "nnUNet"
        for key in ("raw", "preprocessed", "results"):
            env["nnUNet_" + key] = str(w / (prefix + "_" + key))

    def run(file, *args, folder=w, **extra):
        cmd = [sys.executable, "-B", str(file)] if str(file).endswith(".py") else [file]
        cmd.extend(map(str, args))
        print(subprocess.list2cmdline(cmd), flush=True)
        if execute:
            subprocess.run(cmd, check=True, cwd=folder, env=dict(env, **extra))

    if stage == "prepare":
        if task in ("Brain3", "Brain4", "KiTS19", "LiTS17") or (
            task == "Breast10K" and not archive
        ):
            dest = {"KiTS19": "splits_seed_42", "LiTS17": "."}.get(task, "splits")
            run(REPO / "tools/generate_folds.py", task, "--out", dest)
        if task == "Brain4":
            run("build_cache.py")
        elif task == "Breast10K" and archive:
            run(
                REPO / "tools/prepare_splits.py",
                task,
                archive or "breast_kd_10k.zip",
                "--out",
                "splits",
            )
        elif task == "MRI4x":
            run("prepare_undersampling_fullcv.py", "--output", "cache", "--seed", 42)
        elif task == "ClinicalDose":
            run(
                "build_clinical_dataset.py",
                "--root",
                "data",
                "--out",
                "clinical_cache_128",
            )
            run(
                "make_clinical_nested_splits.py",
                "--out",
                "clinical_cache_128/splits_nested10.json",
            )
        elif task == "CBCT":
            run("run_cbct_cv3_test.py", "--check-only")
        elif task == "OpenKBP_L1":
            run("reproduce.py", "check", "--seed", 42, "--fold", 1)
        elif task == "LiTS17":
            for name in ("prepare_native", "prepare_spacing_v1", "build_fold_cache_v2"):
                run(name + ".py")
        elif task in ("KiTS19", "PTV"):
            if task == "KiTS19":
                run("convert_to_nnunet_raw.py")
            else:
                run("convert_ptv_npz_to_nnunet.py")
            run("nnUNetv2_plan_and_preprocess", "-d", 501, "-c", "3d_fullres")
            if task == "PTV":
                run("make_nested_nnunet_splits.py")
            elif execute:
                setup_kits(w)
        return

    if task == "KiTS19":
        if stage == "test":
            run("run_test_eval.py")
            run("kits_baselines_test_all.py")
            return
        run(
            "run_supervised_2024.py",
            "--base",
            w,
            "--preprocessed",
            w / "nnunet_preprocessed",
        )
        for seed in seeds:
            folder = w / f"s{seed}_warmup_final"
            source = (
                w / "nnUNet_results_dyn/seed_2024"
                if seed == 2024
                else folder / "results"
            )
            teacher = (
                source
                / KDATA
                / "nnUNetTrainer_DynTeacher__nnUNetPlansStudentHalf5p64__3d_fullres"
            )
            run(
                folder / "queue.py",
                folder=folder,
                KITS_SEED=str(seed),
                KITS_BATCH_SIZE="16",
                KITS_NUM_EPOCHS="100",
                KITS_NUM_ITERS="150",
                KITS_NUM_VAL_ITERS="50",
                KITS_KD_ALPHA="0.5",
                KITS_KD_TEMPERATURE="1.0",
                KITS_WARMUP_ENABLED="1",
                KITS_WARMUP_HARD_EPOCHS="20",
                KITS_WARMUP_RAMP_EPOCHS="20",
                KITS_SAVE_EVERY="5",
                SOURCE_TEACHER=str(teacher),
                nnUNet_extTrainer=str(folder / "trainer"),
                nnUNet_results=str(folder / "results"),
                nnUNet_compile="0",
                nnUNet_n_proc_DA="12",
            )
        run("kits_baselines_queue.py")
        return
    if task == "PTV":
        if stage == "test":
            run("ptv_test_eval.py", "--no-save-masks")
            run("ptv_test_eval.py", "--report")
            run("ptv_test_softconf_eval.py")
            run("ptv_test_baselines_eval.py")
        else:
            for seed in seeds:
                run("run_ptv_locked_seed.py", seed)
                run("run_ptv_softconf_b2.py", seed, 0, 1, 2)
                run("run_ptv_baselines.py", seed)
        return
    if stage == "test" and task not in ("ClinicalDose", "OpenKBP_L1", "LiTS17"):
        print("Test metrics are produced by the training scripts.")
        return
    if task == "CBCT":
        run("run_cbct_cv3_test.py")
        for mode in ("validation", "test"):
            run("run_cbct_A_clean.py", "--mode", mode)
        for name in ("DT_MR", "A_ls10", "A_baselines"):
            run("run_cbct_" + name + ".py")
        return
    for seed in seeds:
        if task == "Brain4":
            run(
                "run_noise_cv.py",
                "--seed",
                seed,
                "--folds",
                "1,2,3",
                "--methods",
                "teacher,student,kd,ctkd,label,dkd,takd",
            )
            continue
        if task == "ClinicalDose" and stage == "test":
            run(
                "evaluate_clinical_baselines.py",
                "--seed",
                seed,
                "--main-root",
                "main",
                "--baseline-root",
                f"baseline_{seed}",
            )
            continue
        for f in FOLDS:
            pair = ["--seed", seed, "--fold", f]
            out = Path("runs") / f"fold_{f}"
            split = f"splits/fold_{f}.json"
            if task == "Brain3":
                common = [
                    "run_patient_entry.py",
                    "--code-dir",
                    ".",
                    "--data-root",
                    w / "data",
                    "--manifest",
                    split,
                    "--output",
                    out,
                    *pair,
                ]
                ck = out / "tf_matched/three-class/teacher" / f"seed_{seed}/best.pt"
                run(*common, "train_teacher.py", "--task", "three-class")
                for m in ("student", "label", "kd", "ctkd", "dkd"):
                    args = (
                        []
                        if m in ("label", "student")
                        else ["--teacher-checkpoint", ck]
                    )
                    run(*common, "train_three_class_baselines.py", "--method", m, *args)
                run(*common, "train_three_takd.py", "--teacher-checkpoint", ck)
            elif task == "Breast10K":
                for m in (
                    "teacher",
                    "student",
                    "label",
                    "kd",
                    "ctkd",
                    "robust",
                    "takd",
                ):
                    args = (
                        []
                        if m in ("teacher", "student", "label")
                        else [
                            "--teacher-checkpoint",
                            out / "teacher" / f"seed_{seed}/best.pt",
                        ]
                    )
                    run(
                        "train_breast_softbce.py",
                        "--split",
                        split,
                        "--seed",
                        seed,
                        "--output",
                        out,
                        "--method",
                        m,
                        *args,
                    )
            elif task == "MRI4x":
                for m in (
                    "teacher",
                    "student",
                    "kd",
                    "ctkd",
                    "label",
                    "takd",
                    "robust",
                ):
                    entry = (
                        "teacher_train"
                        if m == "teacher"
                        else ("train" if m in ("student", "kd", "ctkd") else "baseline")
                    )
                    run(
                        entry + ".py",
                        *pair,
                        "--cache",
                        "cache",
                        "--method",
                        m,
                        "--output",
                        "runs",
                        "--teacher-checkpoint",
                        f"runs/teacher/fold_{f}/seed_{seed}/best.pt",
                        CTKD_GROUP=m,
                    )
            elif task == "ClinicalDose":
                run("train_clinical_dose.py", *pair, "--out", "main")
                run(
                    "train_clinical_baselines.py",
                    *pair,
                    "--out",
                    f"baseline_{seed}",
                    "--teacher-root",
                    "main",
                )
            elif task == "OpenKBP_L1":
                for name in ("test",) if stage == "test" else ("main", "baseline"):
                    run("reproduce.py", name, *pair)
            elif task == "LiTS17":
                if stage == "test":
                    run("eval_fold_test_v2.py", seed, f - 1)
                else:
                    run("teacher_full_v2.py", seed, f - 1)
                    run("strong_v2_train.py", seed, f - 1, "student")
                    for m in ("kd", "ctkd"):
                        run("strong_softw2_train.py", seed, f - 1, m)
                    for m in ("ls", "robust", "assistant", "ta"):
                        run("baseline_train.py", seed, f - 1, m)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=SEEDS)
    parser.add_argument("stage", choices=("init", "prepare", "train", "test"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    w = args.work.resolve()
    if REPO == w or REPO in w.parents or w in REPO.parents:
        parser.error("Keep private data and runs outside the source tree")
    if args.execute:
        subprocess.run(
            [sys.executable, "-B", str(REPO / "tools/verify_formal.py")], check=True
        )
        stage_source(args.task, w, args.stage == "init")
    if args.stage == "init":
        print("Private task directory", w)
    else:
        if args.execute and args.stage != "prepare":
            validate_folds(args.task, w)
        workflow(
            args.task,
            args.stage,
            w,
            args.execute,
            args.archive.resolve() if args.archive else None,
        )
        if args.execute and args.stage == "prepare":
            validate_folds(args.task, w)
