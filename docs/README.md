# Training and evaluation

Use Python 3.11 or 3.12 in an environment **outside** the checkout. Run commands from the repository root. First inspect the intended commands without training.

```bash
python -B start.py check
python workflow.py Brain3 train --work ../private/brain3
```

The check uses the Python standard library. The smoke test uses temporary synthetic files and simulated subprocesses. It checks entry points and output locations without loading weights, training, or assessing accuracy.

Install a matched CUDA PyTorch and torchvision pair for your hardware. Use a separate environment for OpenKBP. The remaining requirements are dependency lists, not exact historical environment locks. For KiTS19 use Linux with symlink support. For both nnU-Net tasks the installed nnU-Net v2 must support custom trainers via `nnUNet_extTrainer` and provide `nnUNetv2_train` and `nnUNetv2_plan_and_preprocess` on PATH. Use one visible GPU per run. Pre-cache the torchvision ImageNet weights for the pretrained ResNets if offline.

| Task group | Install command |
|---|---|
| Brain3, Brain4, Breast10K, MRI4x, CBCT | `python -m pip install -r tools/requirements.txt` |
| LiTS17, ClinicalDose | `python -m pip install -r tools/requirements-medical.txt` |
| PTV, KiTS19 | `python -m pip install -r tools/requirements-nnunet.txt` |
| OpenKBP_L1 | `python -m pip install -r experiments/OpenKBP_L1/code/requirements.txt` |

## Dataset setup

Keep your input data and generated artifacts outside Git. Only use data that you are authorized to access. Dataset owners set their own terms. The source links below identify the upstream releases. They do not grant redistribution rights.

## Select a source

Run commands in the repository root with Python 3.11 or 3.12. Install the dependencies above first. Use a new external workspace for each run. The default is a sibling folder named `CTKD-work/<task>`. Use `--work /path/to/new-folder` to change it.

| Task | Upstream source | Command to stage and check inputs |
|---|---|---|
| Brain3 | [Jun Cheng, brain tumor dataset](https://doi.org/10.6084/m9.figshare.1512427) | `python start.py Brain3 --official` |
| MRI4x | [Jun Cheng, same 3,064 MAT files](https://doi.org/10.6084/m9.figshare.1512427) | `python start.py MRI4x --official` |
| Brain4 | [Masoud Nickparvar, Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) | `python start.py Brain4 --official` |
| Breast10K | [Breast Histopathology Images](https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images) | `python start.py Breast10K --official` |
| KiTS19 | [KiTS19 labels](https://github.com/neheller/kits19) and [imaging](https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging) | `python start.py KiTS19 --official` |
| LiTS17 | [LiTS challenge](https://competitions.codalab.org/competitions/17094) | After approval and extraction, run `python start.py LiTS17 --input /path/to/training` |
| OpenKBP_L1 | [OpenKBP](https://github.com/ababier/open-kbp) | `python start.py OpenKBP_L1 --official` |

For Kaggle, install `python -m pip install -r tools/requirements-download.txt` and authenticate through KaggleHub if prompted. Keep tokens outside the checkout. KiTS19 and OpenKBP require Git. Downloads may depend on network access, current host policies and the upstream version. If a host is inaccessible or has changed its layout, download the matching release from the link and use the extracted inputs below. Verify a match before comparing results.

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

If you have authorized local ZIP parts and their matching index.json, put them together in a private directory and use `python start.py Brain3 --bundles /path/to/bundles`. The local installation also recognizes `experiments/<task>/bundles/` without flags. MRI4x can read the Brain3 archive directly. Each part is an independent ZIP. The launcher checks sizes and SHA-256 digests before extraction. Git excludes these folders. Never force-add them.

Raw inputs alone require about 19 GiB for KiTS19 and 50 GiB for LiTS17. Reserve additional disk space for download caches, preprocessing, checkpoints and outputs. Use Linux for KiTS19. On Windows, keep paths short. If a staging step fails, preserve its workspace for inspection and specify another empty location with `--work`.

## Prepare, train and evaluate

Add `--prepare` to the staging command to run preprocessing after validation. Without it, the launcher prints the commands for the remaining steps. Training can take substantial GPU time. Use one visible CUDA GPU, sufficient storage and a compatible environment. The full workflow runs all configured seeds, folds and methods. Only run the separate test command when the launcher lists one.

The saved split signatures compare membership, labels or order according to the task. They do not prove pixel equality. OpenKBP verifies the development split during preparation. MRI4x generates its mask and splits at runtime. Recomputed results should be reported separately if inputs, versions or model selection differ. CBCT, PTV and ClinicalDose require private inputs and have no public download command.

## Manual workflow for a fresh workspace

Use a different fresh working directory for every task. The examples use Bash. The launcher prints commands unless given `--execute`. The training stage schedules all three seeds, all folds and all methods sequentially. Plan storage and GPU time before executing it. A failing child process stops the workflow.

```bash
TASK=Brain3
WORK="$PWD/../private/$TASK"
python workflow.py "$TASK" init --work "$WORK" --execute
# Place authorized inputs under WORK as listed below before continuing.
python workflow.py "$TASK" prepare --work "$WORK" --execute
python workflow.py "$TASK" train --work "$WORK" --execute
python workflow.py "$TASK" test --work "$WORK" --execute
```

The launcher copies the task source into the private directory and checks it before later stages. Keep that directory in place because some local manifests and caches include resolved paths. Do not combine historical and newly generated checkpoints. Use a fresh directory after code changes or an incomplete run. Individual trainers have different resume policies. Never use Python optimization flags that disable assertions.

## Input contract

All paths below are relative to the private working directory. No patient lists, raw images, credentials or trained models are distributed. Use authorized copies of the matching data with the original naming and preprocessing conventions. Keep case-level outputs, logs and manifests private.

| Task | Training seeds | Required inputs and split protocol |
|---|---|---|
| Brain3 | 62, 72, 82 | `data/*.mat`, numeric HDF5 names with cjdata/image, label and PID. Keep 512×512 images. Split 232 patients with seed 42. |
| Brain4 | 42, 52, 62 | 7,023 cleaned images in `data/{Training,Testing}/{glioma,meningioma,notumor,pituitary}/`. Stratify at image level across both source subsets. Teacher training labels alone receive 5% noise. |
| Breast10K | 62, 72, 82 | IDC PNG files in `data/dataset/<patient>/{0,1}/`. Sample 100 of 279 patients with seed 20261130. Outer seed 42, inner seeds 43–45. One continuous sampling stream with seed 20261205 produces 9,957 patches per fold. No private ZIP is required. |
| MRI4x | 42, 52, 62 | Numeric `data/*.mat` brain images with cjdata/image and PID. Fixed 4× mask, seed 42. Patient folds use each training seed. |
| CBCT | 42, 52, 62 | Paired 16-view and reference slice arrays in `16/<case>/<number>.npy` and `32ViewPairToFull/<case>/<number>.npy`. Requires the matching private preprocessed cohort. |
| KiTS19 | 2024, 42, 3407 | 210 cases in `data/case_#####/{imaging,segmentation}.nii.gz`. Fixed seed 42, train/validation/test sizes 119/21/70. |
| LiTS17 | 42, 62, 82 | `data/ct/volume-<i>.nii` and `data/seg/segmentation-<i>.nii`, indices 0–130. All runs share split seed 42. |
| PTV | 42, 52, 2026 | 78 private `data/preprocessed_5roi/*.npz` records with image [Z,Y,X], mask [Z,Y,X,C], labels and physical spacing. One identifiable PTV channel. Split 42/10/26. |
| ClinicalDose | 42, 143, 3407 | 91 authorized case folders under `data/` with CT, RS and RD DICOM files. The dataset builder creates outer folds. The nested split uses ten inner validation cases. |
| OpenKBP_L1 | 42, 143, 3407 | Original OpenKBP CSV structure under `provided-data/{train-pats,validation-pats,test-pats}/pt_*`. Three folds on 240 development patients and a separate fixed 100-patient test cohort. |

## Results and limitations

The classifiers, MRI4x and CBCT write test metrics during training. For the other tasks run the test stage after all folds finish. For PTV use the combined SoftConf B2 and baseline report. For ClinicalDose use each seed's baseline_results.csv, which includes the four main methods. For KiTS19 combine the main and baseline test CSVs. For LiTS17 use the final checkpoint at epoch 100. OpenKBP saves one test summary per seed and fold. Compare with [aggregate results](../results/REFERENCE.csv). Average folds within a seed, then average seeds. ClinicalDose instead weights the 91 cases equally within each seed. Gamma is a percentage, clinical MAE is in Gy, and accuracy and Dice are fractions.

The seven tasks with archived fold manifests use aggregate SHA-256 signatures for membership and order. Replacing private case names can change the signature. Reproducing those tasks requires the same authorized cohort. CBCT, MRI4x and OpenKBP compute their own split checks. Do not use independent test metrics to tune models. Some archived scores were selected after test inspection, including selected repeat checkpoints. A fresh run trains each configuration once and cannot reconstruct that selection or guarantee identical scores. No full GPU reproduction was performed for this release.

No redistribution rights for third-party datasets or models are implied.

## Implementation notes

### Training environments

The KiTS19 training environment used nnU-Net v2 (`nnunetv2` 2.8.1) and MONAI 1.6.2. The LiTS17 and OpenKBP configurations also specified MONAI 1.6.2. These records cover only part of the training environment. Supplementary Table S4 lists the available batch sizes and hardware records.

### Comparing runs

The launcher stages a separate copy of the code under each external workspace. Use the same partitions and teacher within a matched KD and CTKD comparison. The four-class brain MRI experiment uses image-level splits. The PTV comparison uses the SoftConf B2 configuration for KD and CTKD. OpenKBP uses the same test panel across development folds. The three training seeds for reconstruction also change the folds.

For OpenKBP, replacing the original Student and CTKD student runs at seed 42, fold 3 reversed their ranking by mean gamma passing rate. See Supplementary Section S2 for the comparison and the [results page](../results/) for the settings affected by test-informed selection.

The offline check verifies the source snapshot and exercises the launchers on synthetic files. It does not reproduce model performance. The original training environment was not preserved in full.
