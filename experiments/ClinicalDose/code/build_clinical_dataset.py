"""Build fixed 128^3 clinical dose arrays from the remote DICOM dataset.

Inputs kept per case: CT, PTV mask, Bladder mask.
Target: sum of the 7 beam RTDOSE distributions.
The output grid follows each case's RTDOSE extent and is resampled to 128^3.
"""
import argparse
import json
import random
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import pydicom
from scipy.ndimage import map_coordinates


TARGET = 128
REQUIRED_ROIS = ("PTV", "Bladder")


def find_cases(root):
    cases = {}
    for f in root.rglob("RS*.dcm"):
        if any(part.startswith(".ipynb") for part in f.parts):
            continue
        cases[f.parent.name] = f.parent
    return dict(sorted(cases.items()))


def read_roi_contours(rs_path):
    ds = pydicom.dcmread(str(rs_path), force=True)
    num_to_name = {
        int(x.ROINumber): str(x.ROIName)
        for x in getattr(ds, "StructureSetROISequence", [])
    }
    out = defaultdict(list)
    for rc in getattr(ds, "ROIContourSequence", []):
        num = int(getattr(rc, "ReferencedROINumber", -1))
        name = num_to_name.get(num)
        if name is None:
            continue
        for c in getattr(rc, "ContourSequence", []):
            if not hasattr(c, "ContourData"):
                continue
            pts = np.asarray(c.ContourData, dtype=np.float32).reshape(-1, 3)
            if len(pts) >= 3:
                out[name].append(pts)
    return out


def normalize_dir(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def ct_volume(ct_files):
    headers = []
    for f in ct_files:
        ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
        headers.append((f, ds))
    groups = defaultdict(list)
    for f, ds in headers:
        groups[str(getattr(ds, "SeriesInstanceUID", ""))].append((f, ds))
    chosen = max(groups.values(), key=len)
    if len(groups) > 1:
        print("  WARNING multiple CT series; using largest", len(chosen), "of", [len(v) for v in groups.values()])
    ds0 = chosen[0][1]
    iop = np.asarray(ds0.ImageOrientationPatient, dtype=np.float64)
    # DICOM: first triplet is the direction along a row (increasing column),
    # second triplet is the direction down a column (increasing row).
    image_row_dir = normalize_dir(iop[:3])
    image_col_dir = normalize_dir(iop[3:])
    normal = normalize_dir(np.cross(image_row_dir, image_col_dir))
    pixel_spacing = [float(x) for x in ds0.PixelSpacing]
    items = []
    for f, ds in chosen:
        ipp = np.asarray(ds.ImagePositionPatient, dtype=np.float64)
        items.append((float(ipp @ normal), f, ds))
    items.sort(key=lambda x: x[0])
    positions = np.array([x[0] for x in items], dtype=np.float64)
    zsp = float(np.median(np.diff(positions))) if len(positions) > 1 else float(ds0.SliceThickness)
    origin = np.asarray(items[0][2].ImagePositionPatient, dtype=np.float64)
    arrs = []
    for _, f, ds_hdr in items:
        ds = pydicom.dcmread(str(f), force=True)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        arrs.append(ds.pixel_array.astype(np.float32) * slope + intercept)
    arr = np.stack(arrs, axis=0)
    assert arr.ndim == 3
    A = np.column_stack(
        [
            image_col_dir * pixel_spacing[0],
            image_row_dir * pixel_spacing[1],
            normal * zsp,
        ]
    )
    return arr, origin, A, dict(
        n_slices=int(arr.shape[0]),
        rows=int(arr.shape[1]),
        cols=int(arr.shape[2]),
        pixel_spacing=pixel_spacing,
        slice_spacing=zsp,
        series_count=len(groups),
        selected_series_slices=len(chosen),
    )


def dose_volume(rd_files):
    headers = []
    for f in rd_files:
        ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
        headers.append((f, ds))
    ds0 = headers[0][1]
    iop = np.asarray(ds0.ImageOrientationPatient, dtype=np.float64)
    image_row_dir = normalize_dir(iop[:3])
    image_col_dir = normalize_dir(iop[3:])
    normal = normalize_dir(np.cross(image_row_dir, image_col_dir))
    pixel_spacing = [float(x) for x in ds0.PixelSpacing]
    gfv = np.asarray(getattr(ds0, "GridFrameOffsetVector", []), dtype=np.float64)
    if len(gfv) > 1:
        zsp = float(np.median(np.diff(gfv)))
    else:
        zsp = float(ds0.SliceThickness)
    origin = np.asarray(ds0.ImagePositionPatient, dtype=np.float64)
    shape = (int(ds0.NumberOfFrames), int(ds0.Rows), int(ds0.Columns))
    A = np.column_stack(
        [
            image_col_dir * pixel_spacing[0],
            image_row_dir * pixel_spacing[1],
            normal * zsp,
        ]
    )
    total = None
    for f, hdr in headers:
        ds = pydicom.dcmread(str(f), force=True)
        assert (
            int(ds.NumberOfFrames),
            int(ds.Rows),
            int(ds.Columns),
        ) == shape, (f, "RTDOSE grid mismatch")
        assert getattr(ds, "DoseSummationType", None) == "BEAM", (f, "not BEAM dose")
        a = ds.pixel_array.astype(np.float32) * float(ds.DoseGridScaling)
        total = a if total is None else total + a
    return total, origin, A, dict(
        n_beams=len(headers),
        shape=list(shape),
        pixel_spacing=pixel_spacing,
        z_spacing=zsp,
        gfv_first=float(gfv[0]) if len(gfv) else 0.0,
        gfv_last=float(gfv[-1]) if len(gfv) else 0.0,
    )


def target_sampling_points(origin, A):
    f = np.arange(TARGET, dtype=np.float32)[:, None, None]
    r = np.arange(TARGET, dtype=np.float32)[None, :, None]
    c = np.arange(TARGET, dtype=np.float32)[None, None, :]
    P = np.empty((3, TARGET, TARGET, TARGET), dtype=np.float32)
    for k in range(3):
        P[k] = origin[k] + r * A[k, 0] + c * A[k, 1] + f * A[k, 2]
    return P


def sample_volume(arr, origin, A, P, order, cval):
    inv = np.linalg.inv(A)
    delta = P - origin.astype(np.float32)[:, None, None, None]
    idx = np.tensordot(inv.astype(np.float32), delta, axes=([1], [0]))
    coords = [idx[2], idx[0], idx[1]]
    return map_coordinates(
        arr,
        coords,
        order=order,
        mode="constant",
        cval=float(cval),
        prefilter=False,
    )


def fill_polygon(mask, r, c):
    """Even-odd scanline fill into a 2D bool mask; r rows, c cols."""
    if len(r) < 3:
        return
    r0 = r
    c0 = c
    r1 = np.roll(r, -1)
    c1 = np.roll(c, -1)
    rmin = max(int(np.floor(float(np.min(r)))), 0)
    rmax = min(int(np.ceil(float(np.max(r)))), mask.shape[0] - 1)
    for ri in range(rmin, rmax + 1):
        cond = ((r0 <= ri) & (ri < r1)) | ((r1 <= ri) & (ri < r0))
        if not cond.any():
            continue
        t = (ri - r0[cond]) / (r1[cond] - r0[cond])
        xs = c0[cond] + t * (c1[cond] - c0[cond])
        xs.sort()
        for k in range(0, len(xs) - 1, 2):
            lo = max(int(np.ceil(xs[k])), 0)
            hi = min(int(np.floor(xs[k + 1])), mask.shape[1] - 1)
            if lo <= hi:
                mask[ri, lo : hi + 1] ^= True


def rasterize_roi(contours, dose_origin, dose_A, dose_shape):
    """Rasterize on the native dose grid; nearest z-contour interpolation."""
    F, R, C = dose_shape
    inv = np.linalg.inv(dose_A)
    normal = normalize_dir(dose_A[:, 2])
    groups = defaultdict(list)
    for pts in contours:
        zproj = float(np.mean((pts - dose_origin) @ normal))
        groups[round(zproj, 4)].append(pts)
    if not groups:
        return np.zeros(dose_shape, dtype=np.uint8)
    zkeys = np.array(sorted(groups))
    group_masks = {}
    for zkey in zkeys:
        m = np.zeros((R, C), dtype=bool)
        for pts in groups[zkey]:
            xyz = pts.T.astype(np.float64)
            idx = inv @ (xyz - dose_origin[:, None])
            r, c = idx[0], idx[1]
            fill_polygon(m, r, c)
        group_masks[zkey] = m
    counts = defaultdict(list)
    zsp = float(np.linalg.norm(dose_A[:, 2]))
    for f in range(F):
        zf = float(f * zsp)
        if zf < zkeys[0] - 0.5 * zsp or zf > zkeys[-1] + 0.5 * zsp:
            continue
        nearest = zkeys[int(np.argmin(np.abs(zkeys - zf)))]
        counts[nearest].append(f)
    out = np.zeros(dose_shape, dtype=np.uint8)
    for zkey, fs in counts.items():
        m = group_masks[zkey]
        for f in fs:
            out[f] = m
    return out


def build_case(case_id, case_dir, out_dir, overwrite):
    target_file = out_dir / f"{case_id}.npz"
    if target_file.exists() and not overwrite:
        return {"case": case_id, "skipped": "exists"}
    rs_files = sorted(case_dir.glob("RS*.dcm"))
    rd_files = sorted(case_dir.glob("RD*.dcm"))
    ct_files = sorted(case_dir.glob("CT*.dcm"))
    if not (rs_files and rd_files and ct_files):
        return {"case": case_id, "skipped": "missing modality"}
    contours = read_roi_contours(rs_files[0])
    if any(name not in contours for name in REQUIRED_ROIS):
        return {
            "case": case_id,
            "skipped": "missing required ROI",
            "missing": [n for n in REQUIRED_ROIS if n not in contours],
        }
    ct, ct_origin, ct_A, ct_meta = ct_volume(ct_files)
    dose, dose_origin, dose_A, dose_meta = dose_volume(rd_files)
    F, R, C = dose.shape
    target_spacing = np.array(
        [
            float(np.linalg.norm(dose_A[:, 0])) * R / TARGET,
            float(np.linalg.norm(dose_A[:, 1])) * C / TARGET,
            float(np.linalg.norm(dose_A[:, 2])) * F / TARGET,
        ],
        dtype=np.float64,
    )
    row_axis_dir = normalize_dir(dose_A[:, 0])
    col_axis_dir = normalize_dir(dose_A[:, 1])
    normal = normalize_dir(dose_A[:, 2])
    target_A = np.column_stack(
        [
            row_axis_dir * target_spacing[0],
            col_axis_dir * target_spacing[1],
            normal * target_spacing[2],
        ]
    )
    P = target_sampling_points(dose_origin, target_A)
    ct_t = sample_volume(ct, ct_origin, ct_A, P, order=1, cval=-1024.0)
    ct_t = np.clip((ct_t + 1024.0) / 4095.0, 0.0, 1.0)
    dose_t = sample_volume(dose, dose_origin, dose_A, P, order=1, cval=0.0)
    masks = {}
    for name in REQUIRED_ROIS:
        native = rasterize_roi(contours[name], dose_origin, dose_A, dose.shape)
        m = sample_volume(native.astype(np.float32), dose_origin, dose_A, P, order=0, cval=0.0)
        masks[name] = (m > 0.5).astype(np.uint8)
    ptv = masks["PTV"] > 0
    bladder = masks["Bladder"] > 0
    np.savez(
        target_file,
        ct=ct_t.astype(np.float16),
        dose=dose_t.astype(np.float16),
        ptv=masks["PTV"],
        bladder=masks["Bladder"],
    )
    meta = {
        "case": case_id,
        "target_shape": [TARGET, TARGET, TARGET],
        "axis_order": ["z", "row", "col"],
        "target_spacing": target_spacing.tolist(),
        "target_origin": dose_origin.tolist(),
        "target_row_dir": row_axis_dir.tolist(),
        "target_col_dir": col_axis_dir.tolist(),
        "target_normal": normal.tolist(),
        "ct_meta": ct_meta,
        "dose_meta": dose_meta,
        "ptv_voxels": int(masks["PTV"].sum()),
        "bladder_voxels": int(masks["Bladder"].sum()),
        "ptv_dose_mean_gy": float(dose_t[ptv].mean()) if ptv.any() else None,
        "bladder_dose_mean_gy": float(dose_t[bladder].mean()) if bladder.any() else None,
        "dose_max_gy": float(dose_t.max()),
        "dose_mean_gy": float(dose_t.mean()),
        "ct_min_norm": float(ct_t.min()),
        "ct_max_norm": float(ct_t.max()),
    }
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default=None)
    ap.add_argument("--case", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    out_dir = Path(args.out) if args.out else root / "clinical_cache_128"
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = find_cases(root)
    if args.case:
        cases = {k: v for k, v in cases.items() if k == args.case}
        if not cases:
            print("CASE_NOT_FOUND", args.case)
            return 2
    print("CASE_DIRS", len(cases), flush=True)
    metas = {}
    failed = []
    for i, (case_id, case_dir) in enumerate(cases.items(), 1):
        print(f"START {i}/{len(cases)} {case_id}", flush=True)
        try:
            meta = build_case(case_id, case_dir, out_dir, args.overwrite)
            if meta.get("skipped"):
                print("SKIP", meta, flush=True)
                failed.append(meta)
            else:
                metas[case_id] = meta
                print(
                    "CASE",
                    case_id,
                    "ptv", meta["ptv_voxels"],
                    "bladder", meta["bladder_voxels"],
                    "ptv_mean", round(meta["ptv_dose_mean_gy"], 3) if meta["ptv_dose_mean_gy"] is not None else None,
                    "dose_max", round(meta["dose_max_gy"], 3),
                    flush=True,
                )
        except Exception:
            print("ERROR", case_id, flush=True)
            traceback.print_exc()
            failed.append({"case": case_id, "error": "exception"})
    meta_path = out_dir / "metadata.json"
    if meta_path.exists() and not args.overwrite:
        try:
            old = json.loads(meta_path.read_text())
            old["cases"].update(metas)
            metas = old["cases"]
        except Exception:
            pass
    meta_path.write_text(
        json.dumps(
            {
                "target_size": TARGET,
                "input_channels": ["ct", "ptv", "bladder"],
                "label": "sum_of_7_beam_rtdose_gy",
                "cases": metas,
                "skipped": failed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if not args.case and len(metas) >= 3:
        ids = sorted(metas)
        rng = random.Random(42)
        rng.shuffle(ids)
        folds = {"fold1": [], "fold2": [], "fold3": []}
        chunks = [ids[i::3] for i in range(3)]
        for fi, val in enumerate(chunks, 1):
            val_set = set(val)
            folds[f"fold{fi}"] = {"validation": sorted(val), "train": sorted(x for x in ids if x not in val_set)}
        (out_dir / "splits.json").write_text(
            json.dumps({"n": len(ids), "seed": 42, "folds": folds}, indent=2),
            encoding="utf-8",
        )
    print("DONE", len(metas), "ok,", len(failed), "skipped/failed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
