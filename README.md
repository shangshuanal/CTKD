# Corrective Knowledge Distillation for Medical Image Analysis

CTKD uses training references to correct a teacher’s predictions before a compact student learns from them. It exchanges class probabilities for classification and segmentation and adjusts continuous predictions for dose prediction and image reconstruction. Only the student runs at inference.

[Offline check](#quick-start) · [Dataset setup](DATA.md) · [Results](REFERENCE.csv) · [Implementation notes](AUDIT.md)

## Experiment coverage

The manuscript evaluates **11 settings across four applications**. This release covers **10 settings** with three training seeds and three folds each. Brain tumor MRI segmentation is the additional setting in the manuscript. Its code and results are absent from this release.

Each link opens the corresponding test workbook. The two student columns show means from [the archived results](REFERENCE.csv). The student architecture is the same in both columns.

| Application | Experiment | Metric | KD student | CTKD student |
| --- | --- | --- | ---: | ---: |
| Classification | [Three-class brain MRI](Brain3/Brain3_results.xlsx) | Accuracy (%) | 84.21 | 84.70 |
| Classification | [Four-class brain MRI](Brain4/Brain4_results.xlsx) | Accuracy (%) | 93.21 | 94.02 |
| Classification | [Breast pathology slides](Breast10K/Breast10K_results.xlsx) | Patch accuracy (%) | 79.99 | 82.42 |
| Segmentation | [KiTS19](KiTS19/KiTS19_results.xlsx) | Tumor Dice (%) | 68.42 | 68.98 |
| Segmentation | [LiTS17](LiTS17/LiTS17_results.xlsx) | Tumor Dice (%) | 46.40 | 47.31 |
| Segmentation | [Planning target volume](PTV/PTV_results.xlsx) | Dice (%) | 84.96 | 85.13 |
| Dose prediction | [Clinical cohort](ClinicalDose/ClinicalDose_results.xlsx) | Gamma passing rate (%) | 45.25 | 45.43 |
| Dose prediction | [OpenKBP](OpenKBP_L1/OpenKBP_L1_results.xlsx) | Gamma passing rate (%) | 55.23 | 55.26 |
| Reconstruction | [Undersampled MR](MRI4x/MRI4x_results.xlsx) | PSNR (dB) | 31.90 | 31.92 |
| Reconstruction | [16-view CBCT](CBCT/CBCT_results.xlsx) | PSNR (dB) | 30.52 | 30.53 |

**Interpretation.** Test results informed some choices of repeat runs and the PTV method. Treat those comparisons as exploratory. The folds share training cases, so the nine scores per method and setting are correlated.

The workbooks also include the teacher, the student trained with direct supervision, label smoothing, teacher assistant distillation and a task-specific baseline. The archived column `Robust KD` refers to decoupled knowledge distillation (`dkd`) for the brain classifiers and weighted losses for the other settings.

## Quick start

From a fresh clone or an extracted GitHub ZIP, run the offline self-test with Python 3.11 or 3.12. This command uses the standard library and requires no dataset or GPU.

```bash
python -B start.py check
```

To run an experiment, install the dependencies below and follow [dataset setup](DATA.md). For example, the following command fetches Brain3 from Figshare, checks the cohort and prepares all three folds. It prints the training command without starting GPU training.

```bash
python start.py Brain3 --official --prepare
```

Seven settings support upstream downloads or local data import. CBCT, PTV and ClinicalDose require separately authorized private inputs. Neither raw inputs nor trained weights are part of the Git checkout.

Use Python 3.11 or 3.12 in an environment **outside** the checkout. Run commands from the repository root. First inspect the intended commands without training.

```bash
python -B verify_formal.py
python -B smoke_test.py
python workflow.py Brain3 train --work ../private/brain3
```

The first two commands use the Python standard library. The smoke test uses temporary synthetic files and simulated subprocesses. It checks entry points and output locations without loading weights, training, or assessing accuracy.

Install a matched CUDA PyTorch and torchvision pair for your hardware. Use a separate environment for OpenKBP. The remaining requirements are dependency lists, not exact historical environment locks. For KiTS19 use Linux with symlink support. For both nnU-Net tasks the installed nnU-Net v2 must support custom trainers via `nnUNet_extTrainer` and provide `nnUNetv2_train` and `nnUNetv2_plan_and_preprocess` on PATH. Use one visible GPU per run. Pre-cache the torchvision ImageNet weights for the pretrained ResNets if offline.

| Task group | Install command |
|---|---|
| Brain3, Brain4, Breast10K, MRI4x, CBCT | `python -m pip install -r requirements.txt` |
| LiTS17, ClinicalDose | `python -m pip install -r requirements-medical.txt` |
| PTV, KiTS19 | `python -m pip install -r requirements-nnunet.txt` |
| OpenKBP_L1 | `python -m pip install -r OpenKBP_L1/code/requirements.txt` |

### Manual workflow for a fresh workspace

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

The classifiers, MRI4x and CBCT write test metrics during training. For the other tasks run the test stage after all folds finish. For PTV use the combined SoftConf B2 and baseline report. For ClinicalDose use each seed's baseline_results.csv, which includes the four main methods. For KiTS19 combine the main and baseline test CSVs. For LiTS17 use the final checkpoint at epoch 100. OpenKBP saves one test summary per seed and fold. Compare with [aggregate results](REFERENCE.csv). Average folds within a seed, then average seeds. ClinicalDose instead weights the 91 cases equally within each seed. Gamma is a percentage, clinical MAE is in Gy, and accuracy and Dice are fractions.

The seven tasks with archived fold manifests use aggregate SHA-256 signatures for membership and order. Replacing private case names can change the signature. Reproducing those tasks requires the same authorized cohort. CBCT, MRI4x and OpenKBP compute their own split checks. Do not use independent test metrics to tune models. Some archived scores were selected after test inspection, including selected repeat checkpoints. A fresh run trains each configuration once and cannot reconstruct that selection or guarantee identical scores. No full GPU reproduction was performed for this release.

See [implementation notes](AUDIT.md) for the formal methods and checks. No redistribution rights for third-party datasets or models are implied.

### Reading the workbooks

Each task directory contains a workbook. Seed summary compares seven methods across three training seeds. Folds contains all 63 test records per task and keeps the original fold numbering. Filter by seed, fold or method. OpenKBP also reports validation Gamma separately. The workbooks contain aggregate scores only. Keep raw data outside the checkout.
