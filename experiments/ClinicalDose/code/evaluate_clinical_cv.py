"""Evaluate every case once on the formal nested-CV outer-test folds."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from train_clinical_dose import (
    GY,
    STUDENT_FILTERS,
    gamma_failures,
    gamma_percent,
    load_cache,
    student,
    teacher,
)


def load_model(path, builder):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = builder().cuda().to(memory_format=torch.channels_last_3d)
    model.load_state_dict(ck["model"])
    return model


@torch.no_grad()
def eval_case(model, item):
    pack = item["pack"]
    x = pack[:3][None].cuda()
    y = item["y"].cuda()
    valid = pack[4:5][None].cuda()
    ref = valid.reshape(-1).nonzero().flatten()
    pred = model(x) * GY
    fail, total = gamma_failures(pred, y, ref, item["spacing_zrc"].cuda())
    gamma = gamma_percent(fail, total)
    mae = float(((pred - y).abs() * valid).sum() / valid.sum())
    return gamma, mae


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="clinical_cache_128")
    ap.add_argument("--runs", default="clinical_runs_mae75")
    ap.add_argument("--splits", default="splits_nested10.json")
    ap.add_argument("--eval-key", default="outer_test")
    ap.add_argument("--student-width", choices=tuple(STUDENT_FILTERS), default="wide")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.set_num_threads(1)
    assert torch.cuda.is_available(), "CUDA is required"
    data_dir = Path(args.data)
    runs = Path(args.runs)
    split_path = Path(args.splits)
    if not split_path.is_absolute():
        split_path = data_dir / split_path
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    methods = ("Teacher", "Student", "KD", "CTKD")
    rows = []

    for fold in (1, 2, 3):
        fold_data = splits["folds"][f"fold{fold}"]
        if args.eval_key not in fold_data:
            raise ValueError(f"Formal nested CV requires {args.eval_key} in fold {fold}")
        val = fold_data[args.eval_key]
        cache = load_cache(val, data_dir, meta, 0.03)
        for method in methods:
            folder = runs / f"seed{args.seed}" / f"fold{fold}" / method
            ck = folder / "best_screened.pt"
            if not ck.exists():
                ck = folder / "best_raw.pt"
            if not ck.exists():
                print("MISSING", ck, flush=True)
                continue
            builder = teacher if method == "Teacher" else (lambda: student(args.student_width))
            model = load_model(ck, builder)
            model.eval()
            for case in val:
                gamma, mae = eval_case(model, cache[case])
                rows.append(
                    {
                        "seed": args.seed,
                        "fold": fold,
                        "method": method,
                        "case": case,
                        "gamma": gamma,
                        "mae_gy": mae,
                        "checkpoint": ck.name,
                    }
                )
            print("CV", args.seed, fold, method, "n", len(val), flush=True)
            del model
            torch.cuda.empty_cache()

    out = runs / "cv_results.csv"
    with out.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(
            fp,
            fieldnames=["seed", "fold", "method", "case", "gamma", "mae_gy", "checkpoint"],
        )
        w.writeheader()
        w.writerows(rows)
    print("WROTE", out)

    all_ids = sorted({r["case"] for r in rows})
    print("\n=== case coverage ===")
    print("unique_cases", len(all_ids))
    for method in methods:
        cases = [r["case"] for r in rows if r["method"] == method]
        print(method, "n", len(cases), "unique", len(set(cases)))

    print("\n=== pooled mean over all cases (each case once) ===")
    summary = {}
    for method in methods:
        vals = [r for r in rows if r["method"] == method]
        if not vals:
            continue
        per_fold = {}
        for fold in (1, 2, 3):
            fv = [r for r in vals if r["fold"] == fold]
            if fv:
                per_fold[str(fold)] = {
                    "n": len(fv),
                    "gamma": float(np.mean([r["gamma"] for r in fv])),
                    "mae_gy": float(np.mean([r["mae_gy"] for r in fv])),
                }
        summary[method] = {
            "n": len(vals),
            "gamma": float(np.mean([r["gamma"] for r in vals])),
            "mae_gy": float(np.mean([r["mae_gy"] for r in vals])),
            "folds": per_fold,
        }
        print(
            method,
            "n=", len(vals),
            "gamma=", round(summary[method]["gamma"], 4),
            "mae_gy=", round(summary[method]["mae_gy"], 4),
        )
    (runs / "cv_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
