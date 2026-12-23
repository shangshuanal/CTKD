"""Outer 3-fold CV: outer test folds are also split into inner train/val."""
import argparse
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="clinical_cache_128")
    ap.add_argument("--splits", default="splits.json")
    ap.add_argument("--inner-val-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    data = Path(args.data)
    split_path = Path(args.splits)
    if not split_path.is_absolute():
        split_path = data / split_path
    old = json.loads(split_path.read_text(encoding="utf-8"))
    out = {}
    all_ids = set()
    for fi in (1, 2, 3):
        fold = old["folds"][f"fold{fi}"]
        outer_test = sorted(fold["validation"])
        outer_train = sorted(fold["train"])
        all_ids.update(outer_test)
        all_ids.update(outer_train)
        rng = random.Random(args.seed + fi)
        inner_val = sorted(rng.sample(outer_train, args.inner_val_size))
        inner_train = sorted(x for x in outer_train if x not in set(inner_val))
        assert not (set(inner_train) & set(inner_val))
        assert not (set(inner_train) & set(outer_test))
        assert not (set(inner_val) & set(outer_test))
        out[f"fold{fi}"] = {
            "train": inner_train,
            "validation": inner_val,
            "outer_train": outer_train,
            "outer_test": outer_test,
        }
    assert len(all_ids) >= 3
    result = {
        "n": len(all_ids),
        "seed": args.seed,
        "protocol": "outer_3fold_inner_validation",
        "inner_val_size": args.inner_val_size,
        "folds": out,
    }
    dst = Path(args.out) if args.out else data / f"splits_nested{args.inner_val_size}.json"
    dst.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("WROTE", dst)
    for fi in (1, 2, 3):
        f = out[f"fold{fi}"]
        print(
            f"fold{fi}",
            "inner_train", len(f["train"]),
            "inner_val", len(f["validation"]),
            "outer_test", len(f["outer_test"]),
        )


if __name__ == "__main__":
    raise SystemExit(main())
