"""Evaluate KD and CTKD on the reused outer test set (post hoc).
Combine with Teacher and Student from the earlier evaluation.
Use final checkpoints without post-processing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ptv_test_eval as t  # noqa: E402

NEW_OUT = t.BASE / "PTV_TEST_SoftConf_B2"
NEW_SUFFIX = t.MAIN_SUFFIX + "_SoftConf_B2"


def main():
    # Reuse the validated inference implementation, but point the model root
    # to the confidence-penalty experiment and evaluate KD/CTKD only.
    t.OUT = NEW_OUT
    t.METHODS = ("KD", "CTKD")
    t.method_root = lambda seed, method: t.BASE / (
        t.PREFIX + f"Seed{seed}" + NEW_SUFFIX
    )
    NEW_OUT.mkdir(parents=True, exist_ok=True)

    test_sets = t.read_test_sets()
    dataset = t.load(t.PRE / "dataset.json")
    ext = dataset["file_ending"]

    for seed in t.SEEDS:
        for fold in t.FOLDS:
            for method in ("KD", "CTKD"):
                t.infer_task(seed, fold, method, test_sets[fold], ext, dataset, False)

    old_report_path = t.BASE / "PTV_TEST_v1" / "TEST_results.json"
    if not old_report_path.is_file():
        raise FileNotFoundError(old_report_path)
    old = t.load(old_report_path)
    old_means = old["seed_means"]

    new_means = {s: {} for s in t.SEEDS}
    for seed in t.SEEDS:
        for method in ("KD", "CTKD"):
            vals = []
            for fold in t.FOLDS:
                p = t.OUT / f"task_{seed}_{fold}_{method}.json"
                if not p.is_file():
                    raise FileNotFoundError(p)
                c = t.load(p)
                if c.get("version") != t.TEST_VERSION or len(c.get("cases", [])) != 26:
                    raise ValueError(f"Invalid cache: {p}")
                vals.extend(float(r["dice"]) for r in c["cases"])
            new_means[seed][method] = float(np.mean(vals))

    def old_dice(seed, method):
        return float(old_means[str(seed)][method])

    rows = []
    for seed in t.SEEDS:
        rows.append({
            "seed": seed,
            "Teacher": old_dice(seed, "Teacher"),
            "Student": old_dice(seed, "Student"),
            "KD": new_means[seed]["KD"],
            "CTKD": new_means[seed]["CTKD"],
        })

    def mean_of(key):
        return float(np.mean([r[key] for r in rows]))

    summary = {
        "protocol": (
            "Outer test reused post-hoc for KD and CTKD; final checkpoints; "
            "no training, no post-processing, same raw 0.5 threshold. Both methods "
            "were trained only on inner train and select nothing from this test."
        ),
        "per_seed": rows,
        "overall": {
            "Teacher": mean_of("Teacher"),
            "Student": mean_of("Student"),
            "KD": mean_of("KD"),
            "CTKD": mean_of("CTKD"),
        },
        "differences_vs_student_pp": {},
    }
    for key in ("KD", "CTKD"):
        summary["differences_vs_student_pp"][key] = (
            summary["overall"][key] - summary["overall"]["Student"]
        ) * 100.0

    out = NEW_OUT / "TEST_results.json"
    out.write_text(
        __import__("json").dumps(summary, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )

    print("=== Outer-test Dice (78 unique cases per seed) ===")
    print("Seed   Teacher    Student    KD        CTKD")
    for r in rows:
        print(
            f"{r['seed']:<6} {r['Teacher']:.6f}  {r['Student']:.6f}  "
            f"{r['KD']:.6f}  "
            f"{r['CTKD']:.6f}"
        )
    o = summary["overall"]
    print(
        f"Mean   {o['Teacher']:.6f}  {o['Student']:.6f}  "
        f"{o['KD']:.6f}  "
        f"{o['CTKD']:.6f}"
    )
    print("\n=== Mean difference vs Student (pp) ===")
    for k in ("KD", "CTKD"):
        print(f"{k:10s} {summary['differences_vs_student_pp'][k]:+.3f}")
    print("\nSAVED", out)


if __name__ == "__main__":
    main()
