"""Final outer-test evaluation for the original (no warmup / no post-processing) PTV models.

Test cases come from nnunet_outer_test_folds.json, not from splits_final.json val.
Each model is trained only on that fold's inner_train (42 cases); its corresponding
outer_test has 26 cases.  All 78 outer-test cases are unique.

Inference is final-checkpoint, raw prediction (threshold 0.5), same nnUNetPredictor
settings as the validation evaluation. No warmup, no LargestCC, no TTA changes beyond
the predictor defaults.  No test-based model selection is performed.

Run in two GPU shards for speed:
    python ptv_test_eval.py --shard 0 2
    python ptv_test_eval.py --shard 1 2
Then aggregate:
    python ptv_test_eval.py --report
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np

BASE = Path(os.environ.get("PTV_BASE", ".")).resolve()
PREFIX = "nnUNet_results_PTV_MONAI_DynUNet_Res_"
MAIN_SUFFIX = "_Student4Stage_1of8_VoxelMean_Alpha05"
DATA = "Dataset501_PTV78"
RAW = BASE / "nnUNet_raw" / DATA
PRE = BASE / "nnUNet_preprocessed" / DATA
OUT = BASE / "PTV_TEST_v1"
MANIFEST = BASE / "data" / "nnunet_outer_test_folds.json"

SEEDS = (42, 52, 2026)
FOLDS = (0, 1, 2)
METHODS = ("Teacher", "Student")
TRAINER = {
    "Teacher": "nnUNetTrainer_PTVMONAITeacher100",
    "Student": "nnUNetTrainer_PTVMONAIStudent100",
    "KD": "nnUNetTrainer_PTVVoxelKD100",
    "CTKD": "nnUNetTrainer_PTVVoxelCTKD100",
}
TEST_VERSION = "ptv_test_v1"
BOOT_SEED = 20261217
BOOT_N = 10000


def check(cond, msg):
    if not cond:
        raise ValueError("TEST " + msg)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, obj):
    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=1,
                  default=lambda o: o.item() if isinstance(o, np.generic) else o)
    tmp.replace(p)


def method_root(seed, method):
    main = BASE / (PREFIX + f"Seed{seed}" + MAIN_SUFFIX)
    if seed == 2026 and method == "Student":
        return BASE / (PREFIX + "Seed2026_Student4Stage_1of8")
    if seed == 2026 and method == "Teacher":
        return BASE / (PREFIX + "Fold2_Seed2026_AllMethods")
    return main


def model_dir(seed, method):
    return method_root(seed, method) / DATA / (TRAINER[method] + "__nnUNetPlans__3d_fullres")


def all_tasks():
    return [(s, f, m) for s, f, m in product(SEEDS, FOLDS, METHODS)]


def read_test_sets():
    tests = load(MANIFEST)
    splits = load(PRE / "splits_final.json")
    entries = {int(e["fold"]): e for e in tests}
    check(set(entries) == set(FOLDS), "test manifest folds")
    test_by_fold = {}
    union = set()
    for f in FOLDS:
        ids = sorted(entries[f]["test"])
        check(len(ids) == 26 and len(set(ids)) == 26, "outer test case count")
        train = set(splits[f]["train"])
        val = set(splits[f]["val"])
        check(len(train) == 42 and len(val) == 10, "inner split counts")
        check(not (set(ids) & train) and not (set(ids) & val),
              "outer test overlaps inner split")
        check(len(set(ids)) == 26, "duplicate outer test ids")
        test_by_fold[f] = ids
        union |= set(ids)
    check(len(union) == 78, "outer test union is not 78")
    return test_by_fold


def task_cache_path(seed, fold, method):
    return OUT / f"task_{seed}_{fold}_{method}.json"


def task_signature(seed, fold, method, test_ids, ext, channel_keys, save_masks):
    import hashlib
    h = hashlib.sha256()
    h.update((TEST_VERSION + "|" + str(seed) + "|" + str(fold) + "|" + method
              + "|" + str(int(save_masks))).encode())
    files = [
        Path(__file__).resolve(),
        MANIFEST,
        PRE / "splits_final.json",
        PRE / "dataset.json",
        model_dir(seed, method) / f"fold_{fold}" / "checkpoint_final.pth",
        model_dir(seed, method) / "plans.json",
    ]
    for case in test_ids:
        files.append(RAW / "labelsTr" / (case + ext))
        for ch in channel_keys:
            files.append(RAW / "imagesTr" / f"{case}_{int(ch):04d}{ext}")
    for p in files:
        check(p.is_file(), "missing input for signature")
        st = p.stat()
        h.update(str((p.name, st.st_size, st.st_mtime_ns)).encode())
    return h.hexdigest()


def test_empty_dice(pred, gt):
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(gt & ~pred))
    denom = 2 * tp + fp + fn
    dice = (2.0 * tp / denom) if denom else 1.0
    return dice, tp, fp, fn


def infer_task(seed, fold, method, test_ids, ext, dataset, save_masks):
    cache_path = task_cache_path(seed, fold, method)
    channel_keys = sorted(dataset["channel_names"], key=int)
    if cache_path.is_file():
        c = load(cache_path)
        if c.get("version") == TEST_VERSION and len(c.get("cases", [])) == 26:
            # Recompute signature only when input checkpoints/config may have changed.
            try:
                sig = task_signature(
                    seed, fold, method, test_ids, ext, channel_keys, save_masks
                )
            except Exception:
                sig = None
            if sig is not None and c.get("signature") == sig:
                print(f"Seed {seed} Fold {fold} {method}: reuse cache", flush=True)
                return

    model_dir_path = model_dir(seed, method)
    check(
        (model_dir_path / f"fold_{fold}" / "checkpoint_final.pth").is_file(),
        f"missing final checkpoint: {model_dir_path / f'fold_{fold}' / 'checkpoint_final.pth'}",
    )
    custom = method_root(seed, method) / "trainers"
    check(
        (custom / "nnUNetTrainer_PTV_MONAIDynUNet.py").is_file(),
        f"missing custom trainer: {custom / 'nnUNetTrainer_PTV_MONAIDynUNet.py'}",
    )

    os.environ.update(
        nnUNet_raw=str(RAW.parent),
        nnUNet_preprocessed=str(PRE.parent),
        nnUNet_results=str(method_root(seed, method)),
        nnUNet_extTrainer=str(custom),
        nnUNet_compile="false",
        PTV_FIXED_SEED=str(seed),
    )
    sys.path.insert(0, str(custom))

    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    import SimpleITK as sitk

    predictor = nnUNetPredictor(verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(
        str(model_dir_path), use_folds=(fold,), checkpoint_name="checkpoint_final.pth"
    )

    rows = []
    mask_dir = OUT / "masks" / f"seed_{seed}" / f"fold_{fold}" / method
    if save_masks:
        mask_dir.mkdir(parents=True, exist_ok=True)

    for i, case in enumerate(test_ids):
        t0 = time.time()
        images = [RAW / "imagesTr" / f"{case}_{int(ch):04d}{ext}" for ch in channel_keys]
        for p in images:
            check(p.is_file(), "missing test image")
        img, props = SimpleITKIO().read_images([str(p) for p in images])
        _, probs = predictor.predict_single_npy_array(img.copy(), dict(props), None, None, True)
        check(probs.ndim == 4 and probs.shape[0] == 2, "probability shape")

        gt_img = sitk.ReadImage(str(RAW / "labelsTr" / (case + ext)))
        y = sitk.GetArrayFromImage(gt_img)
        check(np.all((y == 0) | (y == 1)) and y.any(), "test label")
        if y.ndim == 4 and y.shape[0] == 1:
            y = y[0]
        y = y.astype(bool)
        check(y.shape == tuple(probs.shape[1:]), "prediction/GT shape mismatch")
        pred = probs[1] > 0.5
        dice, tp, fp, fn = test_empty_dice(pred, y)

        if save_masks:
            mask_img = sitk.GetImageFromArray(pred.astype(np.uint8))
            mask_img.CopyInformation(gt_img)
            sitk.WriteImage(mask_img, str(mask_dir / f"case_{i:02d}{ext}"), True)

        rows.append({
            "case_index": int(i),
            "dice": float(dice),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "gt_voxels": int(np.count_nonzero(y)),
            "pred_voxels": int(np.count_nonzero(pred)),
        })
        print(f"Seed {seed} Fold {fold} {method} case {i + 1}/26 "
              f"({time.time() - t0:.1f}s)", flush=True)
        del probs, pred, y, gt_img

    sig = task_signature(seed, fold, method, test_ids, ext, channel_keys, save_masks)
    save(cache_path, {
        "version": TEST_VERSION,
        "signature": sig,
        "seed": int(seed),
        "fold": int(fold),
        "method": method,
        "save_masks": bool(save_masks),
        "cases": rows,
    })
    del predictor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_all_cases():
    test_sets = read_test_sets()
    all_data = {}
    missing = []
    for seed, fold, method in all_tasks():
        p = task_cache_path(seed, fold, method)
        if not p.is_file():
            missing.append((seed, fold, method))
            continue
        c = load(p)
        check(c.get("version") == TEST_VERSION, "cache version")
        check(len(c.get("cases", [])) == 26, "cache case count")
        expected = set(range(26))
        if {int(x["case_index"]) for x in c["cases"]} != expected:
            missing.append((seed, fold, method))
            continue
        for r in c["cases"]:
            key = (int(fold), int(r["case_index"]))
            all_data.setdefault((seed, fold, method), {})[key] = r
    if missing:
        raise FileNotFoundError(f"missing/invalid test caches: {missing}")
    return all_data


def mean(xs):
    xs = [float(x) for x in xs]
    return float(np.mean(xs)) if xs else None


def boot_ci(diffs):
    a = np.asarray(diffs, dtype=float)
    if len(a) == 0:
        return [None, None]
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(a), size=(BOOT_N, len(a)))
    means = a[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


def paired_stats(a, b):
    """a,b are dict key->dice for paired test cases."""
    check(set(a) == set(b), "paired case keys")
    keys = sorted(a)
    diffs = np.array([(a[k] - b[k]) * 100.0 for k in keys], dtype=float)
    return {
        "n": len(keys),
        "mean_pp": float(diffs.mean()),
        "median_pp": float(np.median(diffs)),
        "wins": int((diffs > 0).sum()),
        "losses": int((diffs < 0).sum()),
        "ties": int((diffs == 0).sum()),
        "ci95_pp": boot_ci(diffs),
    }


def make_report():
    all_data = load_all_cases()
    test_sets = read_test_sets()
    test_cases = [(f, i) for f in FOLDS for i in range(26)]

    # per-seed and per-fold means
    seed_means = {}
    per_fold = {}
    for seed in SEEDS:
        seed_means[str(seed)] = {}
        for fold in FOLDS:
            per_fold.setdefault(str(fold), {})
            for method in METHODS:
                vals = [all_data[(seed, fold, method)][(fold, i)]["dice"]
                        for i in range(26)]
                seed_means[str(seed)].setdefault(method, []).extend(vals)
                per_fold[str(fold)].setdefault(method, []).extend(vals)
    for seed in SEEDS:
        for method in METHODS:
            seed_means[str(seed)][method] = mean(seed_means[str(seed)][method])
    for fold in FOLDS:
        for method in METHODS:
            per_fold[str(fold)][method] = mean(per_fold[str(fold)][method])

    overall = {}
    for method in METHODS:
        vals = [seed_means[str(s)][method] for s in SEEDS]
        overall[method] = {
            "mean": float(np.mean(vals)),
            "seed_sd": float(np.std(vals, ddof=1)),
        }

    # Case-level metrics: one row per outer-test case, after averaging the 3 seeds.
    case_dice = {}
    case_rows = []
    for method in METHODS:
        case_dice[method] = {}
        for fold in FOLDS:
            for i in range(26):
                key = (fold, i)
                dvals = [all_data[(seed, fold, method)][key]["dice"] for seed in SEEDS]
                case_dice[method][key] = float(np.mean(dvals))
                for seed in SEEDS:
                    r = all_data[(seed, fold, method)][key]
                    case_rows.append({
                        "seed": int(seed), "fold": int(fold), "case_index": int(i),
                        "method": method, "dice": r["dice"], "tp": r["tp"],
                        "fp": r["fp"], "fn": r["fn"],
                    })

    comparisons = [("Student", "Teacher")]
    patient_paired = {}
    for a, b in comparisons:
        patient_paired[f"{a}-{b}"] = paired_stats(case_dice[a], case_dice[b])

    # Per-seed paired summaries and 95% CIs.
    per_seed_paired = {}
    for seed in SEEDS:
        per_seed_paired[str(seed)] = {}
        for a, b in comparisons:
            av = {k: all_data[(seed, k[0], a)][k]["dice"] for k in test_cases}
            bv = {k: all_data[(seed, k[0], b)][k]["dice"] for k in test_cases}
            per_seed_paired[str(seed)][f"{a}-{b}"] = paired_stats(av, bv)

    report = {
        "version": TEST_VERSION,
        "protocol": (
            "Final outer test; one-time evaluation; no warmup, no post-processing. "
            "Models trained on inner_train (42 cases) of the same fold; outer test "
            "cases are disjoint from that fold's inner train/val. Final checkpoints, "
            "raw predictions thresholded at 0.5 with the same nnUNetPredictor defaults "
            "used for validation. Test case identities are not written; only fold and "
            "positional case_index."
        ),
        "test_cases": {"n_unique": 78, "per_fold": {str(f): 26 for f in FOLDS}},
        "methods": list(METHODS),
        "seed_means": seed_means,
        "overall": overall,
        "per_fold": per_fold,
        "patient_level_paired": patient_paired,
        "per_seed_paired": per_seed_paired,
        "cases": case_rows,
    }
    save(OUT / "TEST_results.json", report)
    print_report(report)


def print_report(report):
    print("\n=== Test dice: seed means (78 unique cases per seed) ===", flush=True)
    print("Method    Seed42   Seed52   Seed2026   Overall   SeedSD", flush=True)
    for m in METHODS:
        sm = report["seed_means"]
        ov = report["overall"][m]
        print(f"{m:8s} {sm['42'][m]:.6f} {sm['52'][m]:.6f} {sm['2026'][m]:.6f} "
              f"{ov['mean']:.6f} {ov['seed_sd']:.6f}", flush=True)
    print("\n=== Per-fold dice (78 case-seed observations per fold) ===", flush=True)
    print("Fold    " + " ".join(f"{m:>9s}" for m in METHODS), flush=True)
    for f in FOLDS:
        print(f"{f:<6d} " + " ".join(f"{report['per_fold'][str(f)][m]:9.6f}"
                                      for m in METHODS), flush=True)
    print("\n=== Patient-level paired differences (seed-averaged, n=78) ===", flush=True)
    for k, v in report["patient_level_paired"].items():
        print(f"{k:12s} mean={v['mean_pp']:+.3f}pp CI=({v['ci95_pp'][0]:+.3f}, "
              f"{v['ci95_pp'][1]:+.3f}) wins={v['wins']} losses={v['losses']} "
              f"ties={v['ties']}", flush=True)
    print("\n=== Per-seed paired differences (n=78 each) ===", flush=True)
    for s in SEEDS:
        print(f"Seed {s}", flush=True)
        for k, v in report["per_seed_paired"][str(s)].items():
            print(f"  {k:12s} mean={v['mean_pp']:+.3f}pp "
                  f"CI=({v['ci95_pp'][0]:+.3f}, {v['ci95_pp'][1]:+.3f}) "
                  f"wins={v['wins']} losses={v['losses']}", flush=True)
    print("\nSAVED", OUT / "TEST_results.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", nargs=2, type=int, metavar=("INDEX", "TOTAL"))
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--no-save-masks", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.report:
        make_report()
        return
    dataset = load(PRE / "dataset.json")
    test_sets = read_test_sets()
    tasks = all_tasks()
    if args.shard:
        idx, total = args.shard
        check(0 <= idx < total and total > 0, "invalid shard")
        tasks = tasks[idx::total]
    save_masks = not args.no_save_masks
    for seed, fold, method in tasks:
        print(f"START seed={seed} fold={fold} method={method}", flush=True)
        infer_task(seed, fold, method, test_sets[fold], dataset["file_ending"],
                   dataset, save_masks)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print("STOP", type(e).__name__,
              [(x.name, x.lineno) for x in traceback.extract_tb(e.__traceback__)[-5:]],
              str(e) if str(e).startswith("TEST ") else "", flush=True)
        raise
