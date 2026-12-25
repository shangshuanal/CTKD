# Results

The table below compares the same student architecture trained with standard knowledge distillation (KD) and corrective knowledge distillation (CTKD). Select an experiment to download its workbook. The manuscript reports classification in Table 3, segmentation in Table 4, and dose prediction and reconstruction in Table 5.

**Absolute change** is the CTKD mean minus the KD mean, calculated from [unrounded scores](REFERENCE.csv). Changes in accuracy, Dice and gamma passing rate are in percentage points. Changes in peak signal-to-noise ratio (PSNR) are in dB. Subtracting the displayed means can give a slightly different result.

| Application | Experiment | Metric | KD student | CTKD student | Absolute change |
| --- | --- | --- | ---: | ---: | ---: |
| Classification | [Three-class brain MRI](Brain3_results.xlsx) | Accuracy (%) | 84.21 | 84.70 | +0.4896 |
| Classification | [Four-class brain MRI](Brain4_results.xlsx) | Accuracy (%) | 93.21 | 94.02 | +0.8069 |
| Classification | [Breast pathology slides](Breast10K_results.xlsx) | Patch accuracy (%) | 79.99 | 82.42 | +2.424 |
| Segmentation | [KiTS19](KiTS19_results.xlsx) | Tumor Dice (%) | 68.42 | 68.98 | +0.5570 |
| Segmentation | [LiTS17](LiTS17_results.xlsx) | Tumor Dice (%) | 46.40 | 47.31 | +0.9091 |
| Segmentation | [Planning target volume](PTV_results.xlsx) | Dice (%) | 84.96 | 85.13 | +0.1669 |
| Dose prediction | [Clinical cohort](ClinicalDose_results.xlsx) | Gamma passing rate (%) | 45.25 | 45.43 | +0.1812 |
| Dose prediction | [OpenKBP](OpenKBP_L1_results.xlsx) | Gamma passing rate (%) | 55.23 | 55.26 | +0.03536 |
| Reconstruction | [Undersampled MR](MRI4x_results.xlsx) | PSNR (dB) | 31.90 | 31.92 | +0.01731 |
| Reconstruction | [16-view CBCT](CBCT_results.xlsx) | PSNR (dB) | 30.52 | 30.53 | +0.01013 |

**Interpretation.** For undersampled MR reconstruction, PSNR increased for one seed and decreased slightly for the other two. Test scores informed repeat-run selection for KiTS19, LiTS17, clinical dose prediction and OpenKBP, and method selection for planning target volume segmentation. These five comparisons are exploratory. The folds share training cases, so the nine scores per method and setting are correlated.

The workbooks also include the teacher, the student trained with direct supervision, label smoothing, teacher assistant distillation and a task-specific baseline. The archived column `Robust KD` refers to decoupled knowledge distillation (`dkd`) for the brain classifiers and weighted losses for the other settings.

Each workbook covers one setting. Seed summary compares seven methods across three training seeds. Folds contains all 63 test records per task and keeps the original fold numbering. Filter by seed, fold or method. OpenKBP also reports validation Gamma separately. The workbooks contain aggregate scores only. Keep raw data outside the checkout.
