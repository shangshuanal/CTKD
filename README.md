# Corrective Knowledge Distillation with Teacher Error Rectification for Medical Image Analysis

Corrective Knowledge Distillation (CTKD) uses training references to correct a teacher’s predictions before a compact student learns from them. It exchanges class probabilities for classification and segmentation and adjusts continuous predictions for dose prediction and image reconstruction. Only the student runs at inference.

[Experiment code](experiments/) · [Results, absolute changes and workbooks](results/) · [Data setup](docs/README.md#select-a-source) · [Training and evaluation](docs/README.md)

## Quick start

From the repository root, check the installation with Python 3.11 or 3.12. This offline check uses the standard library and requires no GPU or dataset.

```bash
python -B start.py check
```

After [installing the dependencies](docs/README.md), prepare the three-class brain MRI example. This downloads and checks the data, prepares the folds and prints the training command.

```bash
python start.py Brain3 --official --prepare
```

## Manuscript coverage

This release includes **10 of the 11 experimental settings** in the manuscript. The omitted setting is brain tumor MRI segmentation. Each setting compares seven methods across three seeds and three folds. OpenKBP uses the same test cases across development folds.

| Application | Experiments |
| --- | --- |
| Classification | [Three-class brain MRI](experiments/Brain3/), [four-class brain MRI](experiments/Brain4/), [breast pathology slides](experiments/Breast10K/) |
| Segmentation | [KiTS19](experiments/KiTS19/), [LiTS17](experiments/LiTS17/), [planning target volume](experiments/PTV/) |
| Dose prediction | [Clinical cohort](experiments/ClinicalDose/), [OpenKBP](experiments/OpenKBP_L1/) |
| Reconstruction | [Undersampled MR](experiments/MRI4x/), [16-view CBCT](experiments/CBCT/) |

Raw inputs and model weights are excluded. The clinical dose, planning target volume and CBCT experiments require authorized data. Test results informed some repeat-run and method choices, so those comparisons remain exploratory. See the [implementation notes](docs/README.md#implementation-notes).
