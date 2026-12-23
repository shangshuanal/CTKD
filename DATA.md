# CTKD data setup

Keep your input data and generated artifacts outside Git. Only use data that you are authorized to access. Dataset owners set their own terms. The source links below identify the upstream releases. They do not grant redistribution rights.

## Select a source

Run commands in the repository root with Python 3.11 or 3.12. Install the task dependencies listed in [README](README.md) first. Use a new external workspace for each run. The default is a sibling folder named `CTKD-work/<task>`. Use `--work /path/to/new-folder` to change it.

| Task | Upstream source | Command to stage and check inputs |
|---|---|---|
| Brain3 | [Jun Cheng, brain tumor dataset](https://doi.org/10.6084/m9.figshare.1512427) | `python start.py Brain3 --official` |
| MRI4x | [Jun Cheng, same 3,064 MAT files](https://doi.org/10.6084/m9.figshare.1512427) | `python start.py MRI4x --official` |
| Brain4 | [Masoud Nickparvar, Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) | `python start.py Brain4 --official` |
| Breast10K | [Breast Histopathology Images](https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images) | `python start.py Breast10K --official` |
| KiTS19 | [KiTS19 labels](https://github.com/neheller/kits19) and [imaging](https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging) | `python start.py KiTS19 --official` |
| LiTS17 | [LiTS challenge](https://competitions.codalab.org/competitions/17094) | After approval and extraction, run `python start.py LiTS17 --input /path/to/training` |
| OpenKBP_L1 | [OpenKBP](https://github.com/ababier/open-kbp) | `python start.py OpenKBP_L1 --official` |

For Kaggle, install `python -m pip install -r requirements-download.txt` and authenticate through KaggleHub if prompted. Keep tokens outside the checkout. KiTS19 and OpenKBP require Git. Downloads may depend on network access, current host policies and the upstream version. If a host is inaccessible or has changed its layout, download the matching release from the link and use the extracted inputs below. Verify a match before comparing results.

## Use an existing copy

Replace `--official` with `--input DIR`. The launcher copies the selected files into the new workspace. It does not modify the original inputs.

| Task | Contents of DIR |
|---|---|
| Brain3 and MRI4x | Numeric MAT files 1 through 3064 directly in DIR. Only 512 × 512 slices enter the formal cohort. |
| Brain4 | Training and Testing directories. The launcher crops around the largest foreground contour and resizes to 256 × 256 before the existing cache step. For the previously cleaned images add `--cleaned` to skip this step. |
| Breast10K | The directory holding the 279 numbered patient folders, each with class subdirectories 0 and 1. Keep all 277,524 PNGs for the original sampling procedure. Each fold uses 9,957 patches. |
| KiTS19 | The upstream data directory with 210 labeled cases, numbered 00000 to 00209. Each case needs imaging.nii.gz and segmentation.nii.gz. |
| LiTS17 | All 131 volume and segmentation pairs numbered 0 to 130. Files may be nested. Use .nii or .nii.gz. Exclude the challenge test set. |
| OpenKBP_L1 | The provided-data directory with train-pats, validation-pats and test-pats. Keep the 100 independent test patients separate from the 240 development patients. |

## Use a local package

If you have authorized local ZIP parts and their matching index.json, put them together in a private directory and use `python start.py Brain3 --bundles /path/to/bundles`. The local installation also recognizes `<task>/bundles/` without flags. MRI4x can read the Brain3 archive directly. Each part is an independent ZIP. The launcher checks sizes and SHA-256 digests before extraction. Git excludes these folders. Never force-add them.

Raw inputs alone require about 19 GiB for KiTS19 and 50 GiB for LiTS17. Reserve additional disk space for download caches, preprocessing, checkpoints and outputs. Use Linux for KiTS19. On Windows, keep paths short. If a staging step fails, preserve its workspace for inspection and specify another empty location with `--work`.

## Prepare, train and evaluate

Add `--prepare` to the staging command to run preprocessing after validation. Without it, the launcher prints the commands for the remaining steps. Training can take substantial GPU time. Use one visible CUDA GPU, sufficient storage and a compatible environment. The full workflow runs all configured seeds, folds and methods. Only run the separate test command when the launcher lists one.

The saved split signatures compare membership, labels or order according to the task. They do not prove pixel equality. OpenKBP verifies the development split during preparation. MRI4x generates its mask and splits at runtime. Recomputed results should be reported separately if inputs, versions or model selection differ. CBCT, PTV and ClinicalDose require private inputs and have no public download command.
