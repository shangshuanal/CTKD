"""Outer-test evaluation for the PTV baselines LS / Robust KD / Assistant / TA.

The baselines were trained in the `*_Baselines_v1` roots.  This script reuses
the validated inference implementation in ptv_test_eval.py, runs only those
four methods with their checkpoint_final.pth, and combines the results with
the test results for Student / KD / CTKD.

Assistant is the 5-stage, 1/4-width intermediate model used by TA.  It is
included as a separate intermediate result, not as a same-student baseline.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ptv_test_eval as t  # noqa: E402

OUT = t.BASE / "PTV_TEST_Baselines_v1"
BASELINE_SUFFIX = t.MAIN_SUFFIX + "_Baselines_v1"
BASELINE_METHODS = ("LS", "Robust", "Assistant", "TA")
TRAINER = {
    "LS": "nnUNetTrainer_PTVLS100",
    "Robust": "nnUNetTrainer_PTVRobust100",
    "Assistant": "nnUNetTrainer_PTVAssistant100",
    "TA": "nnUNetTrainer_PTVTA100",
}


def main():
    t.OUT = OUT
    t.METHODS = BASELINE_METHODS
    t.TRAINER.update(TRAINER)
    t.method_root = lambda seed, method: t.BASE / (
        t.PREFIX + f"Seed{seed}" + BASELINE_SUFFIX
    )
    OUT.mkdir(parents=True, exist_ok=True)

    # Preflight: evaluate every seed whose 12 baseline finals are all present.
    # Seeds with incomplete baselines are skipped and reported explicitly.
    missing_by_seed = {seed: [] for seed in t.SEEDS}
    for seed in t.SEEDS:
        for fold in t.FOLDS:
            for method in BASELINE_METHODS:
                ck = t.model_dir(seed, method) / f"fold_{fold}" / "checkpoint_final.pth"
                if not ck.is_file():
                    missing_by_seed[seed].append(str(ck))
    incomplete = {seed: paths for seed, paths in missing_by_seed.items() if paths}
    if incomplete:
        print("MISSING final checkpoints (seeds with any missing are skipped):")
        for seed, paths in incomplete.items():
            print(f"Seed {seed}: {len(paths)} missing")
            for p in paths:
                print(" ", p)
    complete_seeds = [seed for seed in t.SEEDS if not missing_by_seed[seed]]
    if not complete_seeds:
        print("No seed has all 12 baseline finals; nothing can be tested under the final-checkpoint protocol.")
        raise SystemExit(1)
    print("Complete baseline seeds to evaluate:", complete_seeds, flush=True)

    test_sets = t.read_test_sets()
    dataset = t.load(t.PRE / "dataset.json")
    ext = dataset["file_ending"]

    for seed in complete_seeds:
        for fold in t.FOLDS:
            for method in BASELINE_METHODS:
                t.infer_task(seed, fold, method, test_sets[fold], ext, dataset, False)

    baseline = {s: {} for s in complete_seeds}
    for seed in complete_seeds:
        for method in BASELINE_METHODS:
            vals = []
            for fold in t.FOLDS:
                p = t.OUT / f"task_{seed}_{fold}_{method}.json"
                if not p.is_file():
                    raise FileNotFoundError(p)
                c = t.load(p)
                if c.get("version") != t.TEST_VERSION or len(c.get("cases", [])) != 26:
                    raise ValueError(f"Invalid cache: {p}")
                vals.extend(float(r["dice"]) for r in c["cases"])
            baseline[seed][method] = float(np.mean(vals))

    def mean_of(rows, key):
        return float(np.mean([r[key] for r in rows]))

    baseline_rows = []
    for seed in complete_seeds:
        r = {"seed": seed}
        r.update({m: baseline[seed][m] for m in BASELINE_METHODS})
        baseline_rows.append(r)

    baseline_overall = {m: mean_of(baseline_rows, m) for m in BASELINE_METHODS}

    # Read the main test report for Student / KD/CTKD.
    soft_path = t.BASE / "PTV_TEST_SoftConf_B2" / "TEST_results.json"
    soft = t.load(soft_path) if soft_path.is_file() else None
    combined_rows = []
    combined_overall = None
    if soft is not None:
        soft_by_seed = {int(r["seed"]): r for r in soft["per_seed"]}
        for seed in complete_seeds:
            sr = soft_by_seed[seed]
            row = {"seed": seed, "Teacher": sr["Teacher"], "Student": sr["Student"]}
            for method in ("KD", "CTKD"):
                row[method] = sr[method] if method in sr else sr[method + "_new"]
            row.update({m: baseline[seed][m] for m in ("LS", "TA")})
            row["Robust KD"] = baseline[seed]["Robust"]
            combined_rows.append(row)
        combined_overall = {
            k: mean_of(combined_rows, k)
            for k in ("Teacher", "Student", "KD", "CTKD", "LS", "TA", "Robust KD")
        }

    report = {
        "protocol": (
            "Outer test reused post-hoc; final checkpoints; no training, no "
            "post-processing, same raw 0.5 threshold. LS/Robust/Assistant/TA "
            "were trained on inner train only. Assistant is TA's larger "
            "5-stage 1/4-width intermediate, not a same-student baseline."
        ),
        "baseline_per_seed": baseline_rows,
        "baseline_overall": baseline_overall,
        "combined_rows": combined_rows,
        "combined_overall": combined_overall,
        "complete_seeds": complete_seeds,
        "skipped_seeds": sorted(incomplete),
        "missing_final_checkpoints": incomplete,
    }
    report_path = OUT / "TEST_results.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"=== Outer-test baseline Dice (78 cases per seed; complete seeds: {complete_seeds}) ===")
    print("Seed   LS        Robust    Assistant  TA")
    for r in baseline_rows:
        print(
            f"{r['seed']:<6} {r['LS']:.6f}  {r['Robust']:.6f}  "
            f"{r['Assistant']:.6f}  {r['TA']:.6f}"
        )
    print(
        f"Mean   {baseline_overall['LS']:.6f}  {baseline_overall['Robust']:.6f}  "
        f"{baseline_overall['Assistant']:.6f}  {baseline_overall['TA']:.6f}"
    )

    if combined_overall is not None:
        print("Combined outer-test Dice")
        print("Seed", *combined_overall, sep="\t")
        for row in [*combined_rows, combined_overall]:
            print(row.get("seed", "Mean"), *(f"{row[m]:.6f}" for m in combined_overall), sep="\t")
    else:
        print("\nWARNING: PTV_TEST_SoftConf_B2/TEST_results.json not found; combined table skipped.")

    print("\nSAVED", report_path)


if __name__ == "__main__":
    main()
