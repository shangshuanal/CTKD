"""Create a held-out test set plus a 3-fold CV split on the remaining cases."""
import argparse
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="clinical_cache_128")
    ap.add_argument("--test-size", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    data = Path(args.data)
    meta = json.loads((data / "metadata.json").read_text(encoding="utf-8"))
    ids = sorted(meta["cases"])
    assert len(ids) > args.test_size + 2
    rng = random.Random(args.seed)
    rng.shuffle(ids)
    test = sorted(ids[: args.test_size])
    cv = ids[args.test_size :]
    folds = {}
    for i in range(3):
        val = sorted(cv[i::3])
        vals = set(val)
        train = sorted(x for x in cv if x not in vals)
        folds[f"fold{i + 1}"] = {"train": train, "validation": val}
    split = {
        "n": len(ids),
        "seed": args.seed,
        "test_size": args.test_size,
        "test": test,
        "cv_n": len(cv),
        "folds": folds,
    }
    out = Path(args.out) if args.out else data / f"splits_test{args.test_size}.json"
    out.write_text(json.dumps(split, indent=2), encoding="utf-8")
    print("WROTE", out)
    print("TEST", len(test), test)
    for k, v in folds.items():
        print(k, "train", len(v["train"]), "validation", len(v["validation"]))


if __name__ == "__main__":
    raise SystemExit(main())
