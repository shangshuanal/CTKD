"""Build an nnU-Net v2 dataset from the original KiTS19 NIfTI volumes."""
from pathlib import Path
import json

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform


SOURCE = Path('data')
OUTPUT = Path('nnunet_raw/Dataset501_KiTS19')
TARGET_SHAPE = (128, 256, 256)  # (z, y, x), same axis order as source KiTS NIfTIs


def main():
    (OUTPUT / "imagesTr").mkdir(parents=True, exist_ok=True)
    (OUTPUT / "labelsTr").mkdir(parents=True, exist_ok=True)

    for i in range(210):
        case = f"case_{i:05d}"
        source_case = SOURCE / case
        image_nii = nib.load(source_case / "imaging.nii.gz")
        label_nii = nib.load(source_case / "segmentation.nii.gz")
        image = np.asarray(image_nii.dataobj, dtype=np.float32)
        label = np.asarray(label_nii.dataobj, dtype=np.uint8)
        if image.shape != label.shape:
            raise ValueError(f"{case}: image {image.shape} != label {label.shape}")

        scale = np.asarray(image.shape, dtype=np.float64) / np.asarray(TARGET_SHAPE)
        offset = (scale - 1) / 2  # align voxel centers while preserving the field of view
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = np.diag(scale)
        transform[:3, 3] = offset
        image = affine_transform(
            image, transform[:3, :3], offset=offset, output_shape=TARGET_SHAPE,
            order=1, mode="constant", cval=-1024, output=np.float32,
        )
        label = affine_transform(
            label, transform[:3, :3], offset=offset, output_shape=TARGET_SHAPE,
            order=0, mode="nearest", output=np.uint8,
        )
        if image.shape != TARGET_SHAPE or label.shape != TARGET_SHAPE:
            raise ValueError(f"{case}: wrong resampled shape {image.shape}, {label.shape}")
        if not np.isin(label, (0, 1, 2)).all():
            raise ValueError(f"{case}: unexpected labels {np.unique(label)}")

        # Preserve voxel-to-world geometry after resampling. Images remain in HU;
        # nnU-Net v2 will perform its own dataset-planned CT normalization.
        affine = image_nii.affine @ transform
        nib.save(nib.Nifti1Image(image.astype(np.int16), affine), OUTPUT / "imagesTr" / f"{case}_0000.nii.gz")
        nib.save(nib.Nifti1Image(label, affine), OUTPUT / "labelsTr" / f"{case}.nii.gz")

        if i % 10 == 0 or i == 209:
            print(f"{i + 1}/210 {case}", flush=True)

    metadata = {
        "channel_names": {"0": "CT"},
        "labels": {"background": 0, "kidney": [1, 2], "tumor": 2},
        "regions_class_order": [1, 2],
        "numTraining": 210,
        "file_ending": ".nii.gz",
    }
    (OUTPUT / "dataset.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"done: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
