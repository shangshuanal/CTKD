"""Convert the 78-case preprocessed_5roi NPZ data into nnU-Net v2 format."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np


def spacing_xyz_from_npz(d, shape_zyx):
    """Infer the stored spacing order from the thick-slice axis (about 3 mm)."""
    key = next((k for k in ("spacing_zyx", "spacing_xyz", "spacing") if k in d), None)
    if key is None:
        raise ValueError("NPZ has no spacing field; refusing to invent physical spacing")
    s = np.asarray(d[key], dtype=np.float64).reshape(-1)
    if s.size != 3 or not np.all(np.isfinite(s)) or np.any(s <= 0):
        raise ValueError(f"Invalid {key}: {s}")
    # With Z,Y,X volumes, the through-plane spacing is clearly larger than in-plane.
    # Accept either ZYX or XYZ metadata ordering and convert it to NIfTI XYZ.
    if s[0] > 2.0 and s[1] < 2.0 and s[2] < 2.0:
        sz, sy, sx = s
    elif s[2] > 2.0 and s[0] < 2.0 and s[1] < 2.0:
        sx, sy, sz = s
    else:
        raise ValueError(f"Cannot identify thick-slice axis from {key}={s}; confirm spacing order")
    if len(shape_zyx) != 3:
        raise ValueError(f"Expected 3D image, got shape {shape_zyx}")
    return (float(sx), float(sy), float(sz)), key, s.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path(r"data/preprocessed_5roi"))
    ap.add_argument("--raw-root", type=Path, default=Path(r"nnUNet_raw"))
    ap.add_argument("--split-out", type=Path, default=Path(r"data/splits_3fold_nnunet.json"))
    ap.add_argument("--dataset-id", type=int, default=501)
    ap.add_argument("--dataset-name", default="PTV78")
    args = ap.parse_args()

    files = sorted(p for p in args.data.glob("*.npz")
                   if p.name != "preprocess_report.npz" and "error" not in p.stem.lower())
    if len(files) != 78:
        raise ValueError(f"Expected 78 cases, found {len(files)} in {args.data}")
    dataset = args.raw_root / f"Dataset{args.dataset_id:03d}_{args.dataset_name}"
    images = dataset / "imagesTr"
    labels_dir = dataset / "labelsTr"
    images.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    ids = []
    for i, path in enumerate(files, 1):
        case_id = path.stem
        ids.append(case_id)
        with np.load(path, allow_pickle=False) as d:
            image = np.asarray(d["image"], dtype=np.float32)
            mask = np.asarray(d["mask"])
            if image.ndim != 3:
                raise ValueError(f"{path.name}: image must be [Z,Y,X], got {image.shape}")
            if mask.ndim != 4 or mask.shape[:3] != image.shape:
                raise ValueError(f"{path.name}: expected mask [Z,Y,X,C], got {mask.shape}")
            roi_names = [str(x) for x in np.asarray(d["labels"]).reshape(-1)]
            ptv_indices = [j for j, name in enumerate(roi_names) if "ptv" in name.lower()]
            if len(ptv_indices) != 1:
                raise ValueError(f"{path.name}: cannot identify one PTV channel from {roi_names}")
            ptv = (mask[..., ptv_indices[0]] > 0).astype(np.uint8)
            spacing_xyz, spacing_key, spacing_raw = spacing_xyz_from_npz(d, image.shape)

        affine = np.diag([*spacing_xyz, 1.0])
        # NumPy volumes are Z,Y,X; NIfTI arrays are written as X,Y,Z.
        image_xyz = np.ascontiguousarray(np.nan_to_num(image).transpose(2, 1, 0))
        ptv_xyz = np.ascontiguousarray(ptv.transpose(2, 1, 0))
        nib.save(nib.Nifti1Image(image_xyz, affine), images / f"{case_id}_0000.nii.gz")
        nib.save(nib.Nifti1Image(ptv_xyz, affine), labels_dir / f"{case_id}.nii.gz")
        if i == 1:
            print(f"Example: {case_id}; shape ZYX={image.shape}; spacing field {spacing_key}={spacing_raw}; NIfTI XYZ spacing={spacing_xyz}; PTV channel={roi_names[ptv_indices[0]]}", flush=True)
        if i % 10 == 0 or i == len(files):
            print(f"Converted {i}/{len(files)} cases", flush=True)

    dataset_json = {
        "channel_names": {"0": "CBCT"},
        "labels": {"background": 0, "PTV": 1},
        "numTraining": len(ids),
        "file_ending": ".nii.gz",
    }
    (dataset / "dataset.json").write_text(json.dumps(dataset_json, indent=2), encoding="utf-8")

    rng = np.random.RandomState(42)
    fold_indices = np.array_split(rng.permutation(len(ids)), 3)
    splits = []
    all_indices = set(range(len(ids)))
    for val_idx in fold_indices:
        val_ids = [ids[int(i)] for i in val_idx]
        train_ids = [ids[i] for i in sorted(all_indices - set(map(int, val_idx)))]
        splits.append({"train": train_ids, "val": val_ids})
    args.split_out.parent.mkdir(parents=True, exist_ok=True)
    args.split_out.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    print(f"Dataset created: {dataset}", flush=True)
    print(f"3-fold split file: {args.split_out}", flush=True)
    print("Copy splits_3fold_nnunet.json to nnUNet_preprocessed/Dataset501_PTV78/splits_final.json after planning/preprocessing.", flush=True)


if __name__ == "__main__":
    main()
