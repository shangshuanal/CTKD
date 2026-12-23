"""Build the uint8 image cache for all 7,023 four-class images."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
from cached_data import SIZE, preprocess  # noqa: E402

DATA_ROOT = (ROOT / 'data').resolve()

paths = set()
for fold in (1, 2, 3):
    manifest = json.loads((ROOT / "splits" / f"fold_{fold}.json").read_text(encoding="utf-8"))
    for key in ("train", "valid", "test"):
        for rel, _ in manifest["splits"][key]:
            paths.add(str((DATA_ROOT / rel).resolve()))
paths = sorted(paths)
print(f"{len(paths)} unique images", flush=True)

out_npy = ROOT / "cache_full_uint8.npy"
out_json = ROOT / "cache_full_index.json"
array = np.lib.format.open_memmap(out_npy, mode="w+", dtype=np.uint8,
                                  shape=(len(paths), SIZE, SIZE, 3))
t0 = time.time()
for i, path in enumerate(paths):
    array[i] = preprocess(Path(path))
    if (i + 1) % 500 == 0:
        print(f"{i + 1}/{len(paths)} ({time.time() - t0:.0f}s)", flush=True)
array.flush()
del array
out_json.write_text(json.dumps({p: i for i, p in enumerate(paths)}), encoding="utf-8")
print(f"done: {out_npy} ({out_npy.stat().st_size / 1e6:.0f} MB), {out_json}", flush=True)
