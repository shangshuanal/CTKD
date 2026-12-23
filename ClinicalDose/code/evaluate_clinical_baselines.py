"""Evaluate LS, Robust KD and TA baselines against the main methods."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_clinical_cv import eval_case, load_model
from train_clinical_dose import load_cache, student, teacher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="clinical_cache_128")
    ap.add_argument("--main-root", required=True)
    ap.add_argument("--baseline-root", required=True)
    ap.add_argument("--splits", default="splits_nested10.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--student-width", default="wide", choices=("wide",))
    args = ap.parse_args()

    torch.set_num_threads(1)
    assert torch.cuda.is_available(), "CUDA is required"
    data_dir = Path(args.data)
    main_root = Path(args.main_root)
    baseline_root = Path(args.baseline_root)
    split_path = Path(args.splits)
    if not split_path.is_absolute():
        split_path = data_dir / split_path
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))

    rows = []
    for fold in (1, 2, 3):
        val = splits["folds"][f"fold{fold}"]["outer_test"]
        cache = load_cache(val, data_dir, meta, 0.03)
        specs = [
            ("Teacher", main_root / f"seed{args.seed}" / f"fold{fold}" / "Teacher", "teacher"),
            ("Student", main_root / f"seed{args.seed}" / f"fold{fold}" / "Student", "student"),
            ("KD", main_root / f"seed{args.seed}" / f"fold{fold}" / "KD", "student"),
            ("CTKD", main_root / f"seed{args.seed}" / f"fold{fold}" / "CTKD", "student"),
            ("LS", baseline_root / f"seed{args.seed}" / f"fold{fold}" / "LS", "student"),
            ("Robust", baseline_root / f"seed{args.seed}" / f"fold{fold}" / "Robust", "student"),
            ("TA", baseline_root / f"seed{args.seed}" / f"fold{fold}" / "TA" / "Student", "student"),
        ]
        for name, folder, kind in specs:
            ck = folder / "best_screened.pt"
            if not ck.exists():
                ck = folder / "best_raw.pt"
            if not ck.exists():
                raise FileNotFoundError(ck)
            builder = teacher if kind == "teacher" else (lambda: student(args.student_width))
            model = load_model(ck, builder)
            model.eval()
            for case in val:
                gamma, mae = eval_case(model, cache[case])
                rows.append(
                    {
                        "seed": args.seed,
                        "fold": fold,
                        "method": name,
                        "case": case,
                        "gamma": gamma,
                        "mae_gy": mae,
                        "checkpoint": ck.name,
                    }
                )
            print("OUTER", args.seed, fold, name, "n", len(val), flush=True)
            del model
            torch.cuda.empty_cache()

    out = baseline_root / "baseline_results.csv"
    with out.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(
            fp,
            fieldnames=["seed", "fold", "method", "case", "gamma", "mae_gy", "checkpoint"],
        )
        w.writeheader()
        w.writerows(rows)
    print("WROTE", out)

    methods = ["Teacher", "Student", "KD", "CTKD", "LS", "Robust", "TA"]
    summary = {}
    print("\n=== outer test summary ===")
    print(f"{'Method':8s} {'N':>4s} {'Gamma':>8s} {'MAE':>8s} {'Fold1':>8s} {'Fold2':>8s} {'Fold3':>8s}")
    for m in methods:
        vals = [r for r in rows if r["method"] == m]
        if not vals:
            continue
        folds = {}
        for fold in (1, 2, 3):
            fv = [r for r in vals if r["fold"] == fold]
            if fv:
                folds[str(fold)] = {
                    "n": len(fv),
                    "gamma": float(np.mean([r["gamma"] for r in fv])),
                    "mae_gy": float(np.mean([r["mae_gy"] for r in fv])),
                }
        summary[m] = {
            "n": len(vals),
            "gamma": float(np.mean([r["gamma"] for r in vals])),
            "mae_gy": float(np.mean([r["mae_gy"] for r in vals])),
            "folds": folds,
        }
        print(
            f"{m:8s} {summary[m]['n']:>4d} {summary[m]['gamma']:>8.4f} "
            f"{summary[m]['mae_gy']:>8.3f} "
            f"{folds.get('1', {}).get('gamma', float('nan')):>8.4f} "
            f"{folds.get('2', {}).get('gamma', float('nan')):>8.4f} "
            f"{folds.get('3', {}).get('gamma', float('nan')):>8.4f}"
        )
    (baseline_root / "baseline_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
