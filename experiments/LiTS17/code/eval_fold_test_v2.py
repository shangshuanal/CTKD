import json
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parent
old = here
sys.path.insert(0, str(old))
import patch502525 as d  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

BASE = here
SEED = int(sys.argv[1])
FOLD = int(sys.argv[2])
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else None
LABELS = {'teacher': 'Teacher', 'student': 'Student', 'kd': 'KD', 'ctkd': 'CTKD', 'ls': 'LS', 'ta': 'TA', 'robust': 'Robust KD'}
METHODS = tuple(LABELS)
FILTERS = [32, 64, 128, 256, 320]
TEACHER_PLAN = json.loads((old / "kits_plans.json").read_text())["teacher"]

lock = json.loads((BASE / f"split_lock_s42_f{FOLD}.json").read_text())
test_ids = lock["test"]
assert test_ids == d.splitmap()[f"s42_f{FOLD}"][2]
if LIMIT is not None:
    test_ids = test_ids[:LIMIT]


def clean(x):
    return None if x is None or not np.isfinite(x) else float(x)


def load_case(case_id):
    for sub in ("development", "test_holdout"):
        path = BASE / sub / f"case_{case_id:03d}.npz"
        if path.exists():
            with np.load(path) as a:
                assert np.allclose(a["spacing_zyx"], [2.0, 1.5, 1.5])
                x = a["ct"].astype(np.float32)
                y = a["seg"]
            assert x.shape == y.shape and x.ndim == 3
            return x, y
    raise FileNotFoundError(case_id)


def build_teacher():
    net = d.DynUNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=3,
        kernel_size=TEACHER_PLAN["kernel_size"],
        strides=TEACHER_PLAN["strides"],
        upsample_kernel_size=TEACHER_PLAN["strides"][1:],
        filters=FILTERS,
        norm_name="instance",
        act_name="leakyrelu",
        deep_supervision=True,
        deep_supr_num=3,
        res_block=False,
        trans_bias=True,
        deep_supr_output="list",
    )
    net.deep_supervision = True
    return net.cuda().eval()


@torch.no_grad()
def evaluate(net, case_ids):
    rows = []
    for k, case_id in enumerate(case_ids, 1):
        x, y = load_case(case_id)
        tx = torch.from_numpy(x)[None, None].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = d.sliding_window_inference(
                tx, d.PATCH, 4, net, overlap=0.5, mode="gaussian"
            )
        pred = z.argmax(1)[0].cpu().numpy()
        dices = {}
        for c in (1, 2):
            den = int((pred == c).sum()) + int((y == c).sum())
            dices[c] = float(2 * ((pred == c) & (y == c)).sum() / den) if den else None
        row = {
            "index": int(case_id),
            "liver": clean(dices[1]),
            "tumor": clean(dices[2]),
            "tumor_gt_voxels": int((y == 2).sum()),
            "tumor_pred_voxels": int((pred == 2).sum()),
        }
        rows.append(row)
        print(
            f"case {k}/{len(case_ids)} id={case_id} "
            f"liver={row['liver']} tumor={row['tumor']}",
            flush=True,
        )
        del tx, z, pred
    return rows


def aggregate(rows):
    out = {}
    positive = [r["tumor"] for r in rows if r["tumor_gt_voxels"] > 0]
    out["positive_n"] = len(positive)
    out["tumor_positive_dice"] = float(np.mean(positive)) if positive else None
    for key in ("liver", "tumor"):
        vals = np.array([r[key] for r in rows if r[key] is not None], dtype=float)
        out[key] = float(vals.mean()) if len(vals) else None
        out[key + "_n"] = int(len(vals))
        out[key + "_median"] = float(np.median(vals)) if len(vals) else None
        out[key + "_q25"] = float(np.percentile(vals, 25)) if len(vals) else None
        out[key + "_q75"] = float(np.percentile(vals, 75)) if len(vals) else None
    if out["liver"] is not None and out["tumor"] is not None:
        out["mean"] = (out["liver"] + out["tumor"]) / 2.0
    else:
        out["mean"] = None
    return out


def main():
    print(
        "seed", SEED, "fold", FOLD, "test_n", len(test_ids),
        "split_sha256", lock["split_sha256"], "limit", LIMIT, flush=True,
    )
    for method in METHODS:
        run = "strong_teacher_v1" if method in ("teacher","student") else "strong_softw2_v1" if method in ("kd","ctkd") else "strong_baselines_v1"
        out = BASE / run / f"s{SEED}_f{FOLD}" / method
        ckpt = out / "final.pt"
        if not ckpt.exists():
            raise FileNotFoundError(ckpt)
        if method == "teacher":
            net = build_teacher()
        else:
            net = d.model(method).cuda().eval()
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        net.eval()
        torch.cuda.synchronize()
        t0 = time.time()
        rows = evaluate(net, test_ids)
        torch.cuda.synchronize()
        agg = aggregate(rows)
        print(
            "RESULT", LABELS[method], "final",
            "metrics", {k: agg[k] for k in ("liver", "tumor", "mean", "liver_n", "tumor_n", "tumor_median", "tumor_q25", "tumor_q75")},
            "sec", round(time.time() - t0, 1),
            flush=True,
        )
        if LIMIT is None:
            payload = {
                "run": run,
                "seed": SEED,
                "fold": FOLD,
                "method": method, "display_name": LABELS[method],
                "split": f"s42_f{FOLD}",
                "split_sha256": lock["split_sha256"],
                "n_test": len(test_ids),
                "test_ids": test_ids,
                "official_checkpoint": "final",
                "checkpoint": str(ckpt),
                "epoch": 100,
                "metrics": agg,
                "per_case": rows,
                "test_evaluated": True,
            }
            (out / "test_metrics.json").write_text(json.dumps(payload, indent=2))
            print("WROTE", out / "test_metrics.json", flush=True)
        else:
            print("LIMIT_MODE_NO_SAVE", method, flush=True)
        del net
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
