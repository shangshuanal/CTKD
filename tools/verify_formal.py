#!/usr/bin/env python3
"""Read-only integrity and formal-profile checks for this code snapshot.

This does not import torch/MONAI and does not train models. It checks syntax,
JSON, the delivered SHA-256 manifest and markers for the adopted code paths.
"""
import hashlib
import os
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
errors = []


def check(condition, message):
    if not condition:
        errors.append(message)


def text(rel):
    return (EXPERIMENTS / rel).read_text(encoding="utf-8-sig")


def require(rel, *needles):
    body = text(rel)
    for needle in needles:
        check(needle in body, f"{rel}: missing marker {needle!r}")


def forbid(rel, *needles):
    body = text(rel)
    for needle in needles:
        check(needle not in body, f"{rel}: stale marker {needle!r}")


def source_files():
    for folder, dirs, files in os.walk(ROOT):
        # Local dataset archives have their own checksums. Never scan patient files.
        if Path(folder).parent == EXPERIMENTS and Path(folder).name in {
            "Brain3", "Brain4", "Breast10K", "MRI4x", "OpenKBP_L1", "KiTS19", "LiTS17"
        }:
            dirs[:] = [d for d in dirs if d != "bundles"]
        dirs[:] = [d for d in dirs if d not in {".git", ".venv", "__pycache__", ".ruff_cache", ".pytest_cache"}]
        for name in files:
            if not name.endswith(".pyc") and name != ".git":
                yield Path(folder) / name


snapshot = sorted(source_files())
py_files = [p for p in snapshot if p.suffix == ".py"]
for path in py_files:
    rel = path.relative_to(ROOT).as_posix()
    try:
        compile(path.read_text(encoding="utf-8-sig"), str(path), "exec")
    except Exception as exc:
        errors.append(f"{rel}: syntax error {exc!r}")

for path in (p for p in snapshot if p.suffix == ".json"):
    try:
        json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        errors.append(f"{path.relative_to(ROOT)}: invalid JSON {exc!r}")

# Manifest must describe exactly the delivered files (ignoring Python caches).
manifest_path = ROOT / "tools/SHA256SUMS.txt"
if not manifest_path.exists():
    errors.append("SHA256SUMS.txt: missing")
else:
    listed = {}
    for lineno, line in enumerate(manifest_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            errors.append(f"SHA256SUMS.txt:{lineno}: malformed entry")
            continue
        listed[parts[1].replace("\\", "/")] = parts[0].lower()
    delivered = {
        p.relative_to(ROOT).as_posix(): p for p in snapshot
        if p.is_file() and p.name != "SHA256SUMS.txt"
        and "__pycache__" not in p.parts and p.suffix != ".pyc"
    }
    for rel in sorted(set(listed) - set(delivered)):
        errors.append(f"manifest lists missing file: {rel}")
    for rel in sorted(set(delivered) - set(listed)):
        errors.append(f"file not covered by manifest: {rel}")
    for rel in sorted(set(listed) & set(delivered)):
        digest = hashlib.sha256(delivered[rel].read_bytes()).hexdigest()
        check(digest == listed[rel], f"{rel}: SHA-256 mismatch")

# Brain3: three-class GAP teacher and Robust KD's adopted non-target weight.
require("Brain3/code/train_teacher.py", "choices=['gap']", "default='gap'", "AttentionCNNGapTeacher")
require("Brain3/code/train_three_class_baselines.py", 'default=2.', 'choices=["student","label","kd","ctkd","dkd"]')
require("Brain3/code/train_label_smoothing.py", 'def __init__(self, classes: int=3):')
forbid("Brain3/code/train_label_smoothing.py", "FOUR_CLASS_ROOT", "original four-class")
forbid("Brain3/code/train_three_class_baselines.py", "--original-student-lr")

# Brain4: only the adopted torchvision teacher/student/assistant settings.
require("Brain4/code/train_four_class_vgg_all.py", "choices=['resnet101']", "choices=['resnet18']", "choices=['resnet50']", "choices=[0.05]")
forbid("Brain4/code/train_four_class_vgg_all.py", "no_teacher_pretrain", "RESNET_CHOICES")

# Breast10K: pinned adopted profile, without silently overriding an explicit
# conflicting CLI alpha.
breast = "Breast10K/code/train_breast_softbce.py"
require(breast, "fixed_alpha = 0.5 if a.method in ('teacher', 'student') else 0.7", "if a.alpha is not None and a.alpha != fixed_alpha:", "'unweighted_hard': True", "F.binary_cross_entropy_with_logits(logits, targets)")
forbid(breast, "source_pos_weight", "adapter = None", "a.alpha = 0.5 if")

# CBCT: A_clean has no old correction/audit; DT_MR has only unconditional D(T).
clean = "CBCT/code/run_cbct_A_clean.py"
require(clean, "METHODS = ('student', 'kd')")
forbid(clean, "CTKDFusion3D", "zero_check", "_audit.json")
dt = "CBCT/code/run_cbct_DT_MR.py"
require(dt, "def make_disc():", "disc=make_disc().to(dev)", "inp=t")
forbid(dt, "def make_disc(conditional)", "if conditional:")

# ClinicalDose: nested outer-test defaults and adopted target only.
clinical = "ClinicalDose/code/train_clinical_dose.py"
require(clinical, '--splits", default="splits_nested10.json"', '--mae-limit", type=float, default=7.5', 'choices=("best_mae",)', 'Formal nested CV requires outer_test')
forbid(clinical, 'target_ckpt == "best_screened"', 'ap.add_argument("--splits", default="splits.json")')
require("ClinicalDose/code/train_clinical_baselines.py", '"ls_eps": 0.10', 'default="splits_nested10.json"')
eval_cv = "ClinicalDose/code/evaluate_clinical_cv.py"
require(eval_cv, 'default="splits_nested10.json"', 'Formal nested CV requires {args.eval_key}')
forbid(eval_cv, 'val = fold_data["validation"]', 'default="splits.json"')

# KiTS19: three-class trainers only.
kits = "KiTS19/code/nnUNetTrainer_KD.py"
require(kits, "class nnUNetTrainer_3clsTeacher", "class nnUNetTrainer_3clsKD", "class nnUNetTrainer_3clsCTKD", "checkpoint_final.pth")
forbid(kits, "class _KDTrainer", "_ctkd_region_probs", "region BCE")

# LiTS17: adopted soft weights [1, 1, 2], correct run provenance, no old
# two-channel teacher branch in the Student script.
softw = "LiTS17/code/strong_softw2_train.py"
require(softw, "SOFT_CLASS_WEIGHTS = [1.0, 1.0, 2.0]", "tumor=2]", "'run': 'strong_softw2_v1'")
forbid(softw, "tumor=5]", "'run': 'strong_teacher_v1'", "def step_student(")
require("LiTS17/code/strong_v2_train.py", "assert METHOD == 'student'", "CLASS_WEIGHTS = [1.0, 5.0]")
forbid("LiTS17/code/strong_v2_train.py", "def make_teacher(", "def step_distill(")
plans = json.loads(text("LiTS17/code/kits_plans.json"))
check(plans["teacher"]["filters"] == [32, 64, 128, 256, 320], "LiTS17 teacher plan filters differ from adopted TeacherUNet")

# MRI4x: formal D(T), formal CTKD_GROUP output group, correct teacher metadata.
mri_train = "MRI4x/code/train.py"
require(mri_train, "os.environ['CTKD_GROUP']", "dprob = disc(fake)", "fused, w_map = fusion.fuse(t, y, disc(t))", "choices=['verylight4']", "choices=[0]")
require("MRI4x/code/baseline.py", "os.environ['CTKD_GROUP']", "choices=['label', 'takd', 'robust']")
forbid(mri_train, "variant = a.method")
forbid("MRI4x/code/baseline.py", "variant = a.method")
require("MRI4x/code/teacher_train.py", "arch_name = 'TeacherUNet'")
forbid("MRI4x/code/teacher_train.py", "arch_name = 'StudentUNet_VeryLight4'")

# OpenKBP: Python 3.9-compatible digest helper, derived-file anchors,
# no unreachable old 143 route in the generic baseline.
okbp = "OpenKBP_L1/code/dose_multiseed_v4.py"
require(okbp, "def digest(path):", "h.update(chunk)", "return h.hexdigest()", 'soft_target\'] = \'v4_gamma_gated\'')
forbid(okbp, "hashlib.file_digest")
for rel in ("rescos.py", "teacher_plus_f1/train.py", "ctkd_v3_f1.py"):
    actual = hashlib.sha256((EXPERIMENTS / "OpenKBP_L1/code" / rel).read_bytes()).hexdigest()
    key = {"rescos.py": "RESCO_SHA", "teacher_plus_f1/train.py": "TEACHER_TRAIN_SHA", "ctkd_v3_f1.py": "CTKD_V3_SHA"}[rel]
    check(f"{key} = '{actual}'" in text(okbp), f"OpenKBP_L1 derived digest anchor mismatch for {rel}")
forbid("OpenKBP_L1/code/dose_baselines.py", "if seed == 143:")
require("OpenKBP_L1/code/dose_baselines_s143.py", "SEED_SPECS = {143: (143, 143)}")
require("OpenKBP_L1/code/reproduce.py", "choices=['check','main','baseline','test']")

# PTV: Trainer/Student/KD classes live in DynUNet; baseline patch validates
# the actual class definition and still generates LS/Robust/Assistant/TA.
ptv = "PTV/code/nnUNetTrainer_PTV_MONAIDynUNet.py"
require(ptv, "class nnUNetTrainer_PTVMONAITeacher100", "class nnUNetTrainer_PTVMONAIStudent100", "class nnUNetTrainer_PTVVoxelKD100", "class nnUNetTrainer_PTVVoxelCTKD100", "def build_teacher_network_architecture(")
distill = "PTV/code/nnUNetTrainer_PTV_Distill.py"
require(distill, "class _PTVDistillationMixin", "alpha_hard = 0.5", "temperature = 1.0", "valid.sum().clamp_min(1)")
forbid(distill, "class nnUNetTrainer_PTVTeacher100", "class nnUNetTrainer_PTVStudent100")
baseline = "PTV/code/run_ptv_baselines.py"
require(baseline, '"def build_teacher_network_architecture("', "class nnUNetTrainer_PTVLS100", "class nnUNetTrainer_PTVRobust100", "class nnUNetTrainer_PTVAssistant100", "class nnUNetTrainer_PTVTA100")
require("PTV/code/ptv_test_eval.py", 'METHODS = ("Teacher", "Student")', 'comparisons = [("Student", "Teacher")]')

# Formal seed and checkpoint routing.
for rel in ("Brain3/code/run_patient_entry.py", "Brain3/code/train_teacher.py",
            "Brain3/code/train_three_class_baselines.py", "Brain3/code/train_three_takd.py",
            "Breast10K/code/train_breast_softbce.py"):
    require(rel, "required=True, choices=(62, 72, 82)")
require("PTV/code/run_ptv_locked_seed.py", "SEEDS = (42, 52, 2026)", "choices=SEEDS",
        "Fold2_Seed2026_AllMethods", "Seed2026_Student4Stage_1of8", "PTV_BASE")
require("PTV/code/ptv_test_eval.py", 'custom = method_root(seed, method) / "trainers"')
require("PTV/code/run_ptv_baselines.py", 'folder(teachers, "MONAITeacher", fold) / "validation"')
require("KiTS19/code/run_supervised_2024.py", 'KITS_SEED="2024"', 'KITS_BATCH_SIZE="16"',
        'KITS_NUM_EPOCHS="100"', 'KITS_NUM_ITERS="150"', 'KITS_NUM_VAL_ITERS="50"',
        "s2024_fold0_student_repeat2", "s2024_locked_final_best", "nnUNet_results_dyn/seed_2024")
if errors:
    print(f"FAILED ({len(errors)}):")
    for error in errors:
        print(" -", error)
    sys.exit(1)
print(f"OK: {len(py_files)} Python files compile; JSON valid; manifest and formal-profile checks passed.")
