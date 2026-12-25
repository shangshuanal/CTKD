"""PTV residual baselines. Run in clinical-seg on the Windows training machine."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import shutil
import sys

BASE = Path(os.environ.get("PTV_BASE", ".")).resolve()
PREFIX = "nnUNet_results_PTV_MONAI_DynUNet_Res_"
SUFFIX = "_Student4Stage_1of8_VoxelMean_Alpha05"
DATA = "Dataset501_PTV78"
METHODS = ("LS", "Robust", "Assistant", "TA")


def trainer(method):
    return "nnUNetTrainer_PTV" + method + "100"


def folder(root, method, fold):
    return root / DATA / (trainer(method) + "__nnUNetPlans__3d_fullres") / f"fold_{fold}"


EXTRA = r"""


class nnUNetTrainer_PTVLS100(nnUNetTrainer_PTVMONAIStudent100):
    # Preserve the nnU-Net Dice term, ignore label and CE class weights.
    def _build_loss(self):
        loss = super()._build_loss()
        if not isinstance(getattr(loss, "ce", None), torch.nn.CrossEntropyLoss):
            raise RuntimeError("LS requires binary class training with Dice + CE")
        loss.ce.label_smoothing = 0.05
        return loss


class nnUNetTrainer_PTVRobust100(nnUNetTrainer_PTVVoxelKD100):
    # Project baseline: normalized reliability-weighted soft CE, no label flip.
    def _class_balanced_soft_loss(self, student_logits, teacher_logits, target, correct_teacher):
        gt = target[:, 0].long()
        valid = (gt == 0) | (gt == 1)
        if student_logits.shape[1] != 2 or teacher_logits.shape != student_logits.shape:
            raise ValueError("Robust expects matched binary logits")
        q = torch.softmax(teacher_logits.detach().float(), dim=1)
        w = torch.exp(-(q[:, 1] - gt.float()).abs()) * valid
        ce = -(q * torch.log_softmax(student_logits.float(), dim=1)).sum(dim=1)
        return (ce * w).sum() / w.sum().clamp_min(1e-6)


class nnUNetTrainer_PTVAssistant100(nnUNetTrainer_PTVVoxelKD100):
    # Teacher -> medium assistant, using the original voxel KD loss.
    width_divisor = 4
    num_stages = 5


class nnUNetTrainer_PTVTA100(nnUNetTrainer_PTVVoxelKD100):
    # Frozen assistant -> original four-stage student.
    @staticmethod
    def build_teacher_network_architecture(plans_manager, configuration_manager,
                                           num_input_channels, num_output_channels,
                                           enable_deep_supervision=True):
        return _build_dynunet(configuration_manager, num_input_channels, num_output_channels,
                              width_divisor=4, num_stages=5)
"""


def patch(source):
    markers = ("width_divisor = 8", "num_stages = 4", "res_block=True",
               "class nnUNetTrainer_PTVVoxelKD100(", "PTV_FIXED_SEED",
               "cls.width_divisor, cls.num_stages", "width_divisor=1, num_stages=6",
               "def build_teacher_network_architecture(")
    for marker in markers:
        if marker not in source:
            raise ValueError("Check baseline source, missing " + marker)
    return source + EXTRA


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=[2026, 42, 52], nargs="?", default=2026)
    parser.add_argument("folds", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--methods", nargs="+", choices=["LS","Robust","TA"], default=["LS","Robust","TA"])
    a = parser.parse_args()
    if not set(a.folds) <= {0, 1, 2}:
        parser.error("Use fold numbers 0 1 2")
    exe = shutil.which('nnUNetv2_train')
    if not exe:
        raise FileNotFoundError('nnUNetv2_train missing from the active environment')
    exe = Path(exe)
    if not exe.is_file():
        raise FileNotFoundError(exe)
    ref = BASE / (PREFIX + "Seed" + str(a.seed) + SUFFIX)
    teachers = BASE / (PREFIX + "Fold2_Seed2026_AllMethods") if a.seed == 2026 else ref
    out = ref.with_name(ref.name + "_Baselines_v1")
    custom = out / "trainers"
    custom.mkdir(parents=True, exist_ok=True)
    for name in ("nnUNetTrainer_PTV_Distill.py", "nnUNetTrainer_PTV_MONAIDynUNet.py"):
        source = (Path(__file__).resolve().parent / name).read_text(encoding="utf-8-sig")
        if "DynUNet" in name:
            source = patch(source)
        elif not all(x in source for x in ("alpha_hard = 0.5", "temperature = 1.0",
                                            "valid.sum().clamp_min(1)")):
            raise ValueError("Unexpected distillation settings")
        compile(source, name, "exec")
        dest = custom / name
        if dest.exists():
            if dest.read_text(encoding="utf-8") != source:
                raise RuntimeError(f"Different experiment code already exists in {dest}")
        else:
            dest.write_text(source, encoding="utf-8")
    prep = BASE / "nnUNet_preprocessed"
    splits = json.loads((prep / DATA / "splits_final.json").read_text(encoding="utf-8-sig"))
    env = dict(os.environ, nnUNet_raw=str(BASE / "nnUNet_raw"), nnUNet_preprocessed=str(prep),
               nnUNet_results=str(out), nnUNet_extTrainer=str(custom), PYTHONPATH=str(custom),
               PTV_FIXED_SEED=str(a.seed), PYTHONUNBUFFERED="1", PYTHONUTF8="1",
               nnUNet_compile="false", nnUNet_n_proc_DA="8")
    print("Residual ON | LS / Robust / TA |", out, flush=True)
    if len(splits) != 3:
        raise ValueError("Expected three folds")
    plan = json.loads((prep / DATA / "nnUNetPlans.json").read_text(encoding="utf-8-sig"))
    refplan = folder(teachers, "MONAITeacher", 0).parent / "plans.json"
    saved = json.loads(refplan.read_text(encoding="utf-8-sig"))
    if plan["configurations"]["3d_fullres"] != saved["configurations"]["3d_fullres"]:
        raise ValueError("3d_fullres plans differ from reference")
    methods = [m for m in METHODS if m in a.methods or (m == "Assistant" and "TA" in a.methods)]
    results = {m: [] for m in methods}
    for fold in dict.fromkeys(a.folds):
        ck = folder(teachers, "MONAITeacher", fold) / "checkpoint_best.pth"
        refsummary = folder(teachers, "MONAITeacher", fold) / "validation" / "summary.json"
        original = json.loads(refsummary.read_text(encoding="utf-8-sig"))
        expected = {Path(x["reference_file"]).name.split(".")[0] for x in original["metric_per_case"]}
        if expected != set(splits[fold]["val"]):
            raise ValueError(f"Reference split differs in fold {fold}")
        if methods != ["LS"] and not ck.is_file():
            raise FileNotFoundError(ck)
        for method in methods:
            env.pop("NNUNET_TEACHER_CHECKPOINT", None)
            if method != "LS":
                src = folder(out, "Assistant", fold) / "checkpoint_best.pth" if method == "TA" else ck
                if not src.is_file():
                    raise FileNotFoundError(src)
                env["NNUNET_TEACHER_CHECKPOINT"] = str(src)
                print(f"{method} source {src}", flush=True)
            d = folder(out, method, fold)
            final = d / "checkpoint_final.pth"
            summary = d / "validation" / "summary.json"
            if not (final.is_file() and summary.is_file()):
                cmd = [str(exe), "501", "3d_fullres", str(fold), "-tr", trainer(method)]
                if final.is_file():
                    cmd.append("--val")
                elif (d / "checkpoint_latest.pth").is_file():
                    cmd.append("--c")
                log = out / f"{method}_fold{fold}.log"
                print("START", method, fold, "Log", log, flush=True)
                with log.open("a", encoding="utf-8") as fp:
                    with subprocess.Popen(cmd, cwd=custom, env=env, stdout=subprocess.PIPE,
                                          stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                          errors="replace") as proc:
                        for line in proc.stdout:
                            fp.write(line)
                            fp.flush()
                            if re.search(r"Epoch \d+|Loaded frozen|Validation Dice|Error|Exception|Traceback", line):
                                print(line.rstrip(), flush=True)
                        if proc.wait():
                            raise RuntimeError(f"Training failed. See {log}")
            if not final.is_file():
                raise FileNotFoundError(final)
            j = json.loads(summary.read_text(encoding="utf-8-sig"))
            ids = {Path(x["reference_file"]).name.split(".")[0] for x in j["metric_per_case"]}
            dice = float(j["foreground_mean"]["Dice"])
            if ids != set(splits[fold]["val"]) or not math.isfinite(dice):
                raise ValueError(f"Invalid validation results in {summary}")
            results[method].append(dice)
            print(f"Seed {a.seed} {method} Fold {fold} Dice={dice:.6f}", flush=True)


    for m, values in results.items():
        print(f"Seed {a.seed} {m} folds={len(values)} mean Dice={sum(values)/len(values):.6f}")


if __name__ == "__main__":
    main()
