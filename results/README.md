# Results

Each link opens the corresponding test workbook. The two student columns show means from [the archived results](REFERENCE.csv). The student architecture is the same in both columns.

| Application | Experiment | Metric | KD student | CTKD student |
| --- | --- | --- | ---: | ---: |
| Classification | [Three-class brain MRI](Brain3_results.xlsx) | Accuracy (%) | 84.21 | 84.70 |
| Classification | [Four-class brain MRI](Brain4_results.xlsx) | Accuracy (%) | 93.21 | 94.02 |
| Classification | [Breast pathology slides](Breast10K_results.xlsx) | Patch accuracy (%) | 79.99 | 82.42 |
| Segmentation | [KiTS19](KiTS19_results.xlsx) | Tumor Dice (%) | 68.42 | 68.98 |
| Segmentation | [LiTS17](LiTS17_results.xlsx) | Tumor Dice (%) | 46.40 | 47.31 |
| Segmentation | [Planning target volume](PTV_results.xlsx) | Dice (%) | 84.96 | 85.13 |
| Dose prediction | [Clinical cohort](ClinicalDose_results.xlsx) | Gamma passing rate (%) | 45.25 | 45.43 |
| Dose prediction | [OpenKBP](OpenKBP_L1_results.xlsx) | Gamma passing rate (%) | 55.23 | 55.26 |
| Reconstruction | [Undersampled MR](MRI4x_results.xlsx) | PSNR (dB) | 31.90 | 31.92 |
| Reconstruction | [16-view CBCT](CBCT_results.xlsx) | PSNR (dB) | 30.52 | 30.53 |

**Interpretation.** Test results informed some choices of repeat runs and the PTV method. Treat those comparisons as exploratory. The folds share training cases, so the nine scores per method and setting are correlated.

The workbooks also include the teacher, the student trained with direct supervision, label smoothing, teacher assistant distillation and a task-specific baseline. The archived column `Robust KD` refers to decoupled knowledge distillation (`dkd`) for the brain classifiers and weighted losses for the other settings.

Each workbook covers one setting. Seed summary compares seven methods across three training seeds. Folds contains all 63 test records per task and keeps the original fold numbering. Filter by seed, fold or method. OpenKBP also reports validation Gamma separately. The workbooks contain aggregate scores only. Keep raw data outside the checkout.
