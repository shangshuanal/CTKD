import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
old = here
sys.path.insert(0, str(old))
import patch502525 as d  # noqa: E402
import numpy as np  # noqa: E402

BASE = here


def find_source(case_id):
    for sub in ("development", "test_holdout"):
        p = BASE / sub / f"case_{case_id:03d}.npz"
        if p.exists():
            return p
    raise FileNotFoundError(f"case {case_id}")


def build_fold(fold):
    lock = json.loads((BASE / f"split_lock_s42_f{fold}.json").read_text())
    tr = lock["train"]
    val = lock["val"]
    assert len(tr) + len(val) + len(lock["test"]) == 131
    dest = BASE / f"work_f{fold}" / "cache"
    dest.mkdir(parents=True, exist_ok=True)
    for k, case_id in enumerate(tr + val, 1):
        with np.load(find_source(case_id)) as a:
            assert np.allclose(a["spacing_zyx"], [2.0, 1.5, 1.5])
            x = a["ct"]
            y = a["seg"]
        assert x.shape == y.shape and np.isfinite(x).all()
        assert 0 <= x.min() <= x.max() <= 1 and np.isin(y, [0, 1, 2]).all()
        training = case_id in tr
        if training:
            pad = [
                (max(0, p - n) // 2, (max(0, p - n) + 1) // 2)
                for n, p in zip(x.shape, d.PATCH)
            ]
            if any(a + b for a, b in pad):
                x = np.pad(x, pad)
                y = np.pad(y, pad)
            assert all(n >= p for n, p in zip(y.shape, d.PATCH))
        np.save(dest / f"ct{case_id}.npy", x)
        np.save(dest / f"seg{case_id}.npy", y)
        if training:
            for c in (1, 2):
                np.save(
                    dest / f"pos{case_id}_{c}.npy",
                    np.flatnonzero(y == c).astype("int32"),
                )
        if k % 10 == 0 or k == len(tr) + len(val):
            print(
                f"fold{fold} {k}/{len(tr)+len(val)} "
                f"train={len(tr)} val={len(val)}",
                flush=True,
            )
    n_ct = len(list(dest.glob("ct*.npy")))
    n_seg = len(list(dest.glob("seg*.npy")))
    assert n_ct == n_seg == len(tr) + len(val)
    print(
        f"CACHE_READY fold={fold} ct={n_ct} seg={n_seg} "
        f"train={len(tr)} val={len(val)}",
        flush=True,
    )


if __name__ == "__main__":
    for f in (0, 1, 2):
        build_fold(f)
