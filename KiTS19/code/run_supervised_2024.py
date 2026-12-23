"""Run the six adopted KiTS19 Seed 2024 supervised jobs in a fresh tree."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess

CODE = Path(__file__).resolve().parent
DATA = "Dataset501_KiTS19"
SPECS = {
    "Teacher": ("nnUNetTrainer_DynTeacher", "nnUNetPlansStudentHalf5p64"),
    "Student": ("nnUNetTrainer_DynNoDSStudent", "nnUNetPlansStudentEighth5p64"),
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def layout(base, method, fold):
    # Match the exact adopted checkpoint locations in run_test_eval.make_job.
    locked = base / "s2024_locked_final_best"
    if method == "Teacher":
        return base / "nnUNet_results_dyn/seed_2024", locked / "trainer"
    group = base / "s2024_fold0_student_repeat2" if fold == 0 else locked
    return group / "results", group / "trainer"


def run(base, prep, exe):
    splits = load(base / "splits_seed_42/splits_final.json")
    if len(splits) != 3 or splits != load(prep / DATA / "splits_final.json"):
        raise ValueError("Expected the archived three folds from split seed 42")
    for split in splits:
        train, val = set(split["train"]), set(split["val"])
        if (len(train), len(val)) != (119, 21) or train & val:
            raise ValueError("Invalid training/validation partition")
    for _, plan in SPECS.values():
        name = plan + ".json"
        if load(prep / DATA / name) != load(CODE / name):
            raise ValueError("Different training plan: " + name)
    if not (base / "nnunet_raw" / DATA).is_dir():
        raise FileNotFoundError(base / "nnunet_raw" / DATA)

    jobs = []
    for method, (trainer, plan) in SPECS.items():
        for fold in range(3):
            results, custom = layout(base, method, fold)
            folder = results / DATA / f"{trainer}__{plan}__3d_fullres" / f"fold_{fold}"
            if folder.exists():
                raise FileExistsError(f"Use an isolated output tree: {folder}")
            jobs.append((method, trainer, plan, fold, results, custom, folder))
    for custom in {j[5] for j in jobs}:
        custom.mkdir(parents=True, exist_ok=True)
        for name in ("nnUNetTrainer_DynUNet.py", "nnUNetTrainer_KD.py"):
            target = custom / name
            data = (CODE / name).read_bytes()
            if target.exists():
                if target.read_bytes() != data:
                    raise ValueError(f"Conflicting trainer: {target}")
            else:
                with target.open("xb") as stream:
                    stream.write(data)
    for method, trainer, plan, fold, results, custom, folder in jobs:
        env = {k: v for k, v in os.environ.items() if not k.startswith("KITS_")}
        env.update(nnUNet_raw=str(base / "nnunet_raw"), nnUNet_preprocessed=str(prep),
                   nnUNet_results=str(results), nnUNet_extTrainer=str(custom),
                   nnUNet_n_proc_DA="12" if (method, fold) == ("Student", 0) else "32",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", nnUNet_compile="0",
                   KITS_SEED="2024", KITS_BATCH_SIZE="16", KITS_NUM_EPOCHS="100",
                   KITS_NUM_ITERS="150", KITS_NUM_VAL_ITERS="50", PYTHONUNBUFFERED="1")
        cmd = [exe, "501", "3d_fullres", str(fold), "-tr", trainer, "-p", plan]
        print("START", method, fold, flush=True)
        subprocess.run(cmd, env=env, check=True)
        if not (folder / "checkpoint_final.pth").is_file():
            raise FileNotFoundError(folder / "checkpoint_final.pth")
        debug = load(folder / "debug.json")
        keys = ("batch_size", "num_epochs", "num_iterations_per_epoch", "num_val_iterations_per_epoch")
        if [int(debug[k]) for k in keys] != [16, 100, 150, 50]:
            raise ValueError("Training schedule mismatch")
        summary = load(folder / "validation/summary.json")
        ids = [Path(row["reference_file"]).name.split(".")[0] for row in summary["metric_per_case"]]
        if sorted(ids) != sorted(splits[fold]["val"]):
            raise ValueError("Validation cases differ from the archived split")
        for label in ("1", "2"):
            if not math.isfinite(float(summary["mean"][label]["Dice"])):
                raise ValueError("Invalid validation Dice")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Isolated KiTS workspace")
    parser.add_argument("--preprocessed", type=Path, required=True)
    parser.add_argument("--exe", default="nnUNetv2_train")
    args = parser.parse_args()
    run(args.base.resolve(), args.preprocessed.resolve(), args.exe)
