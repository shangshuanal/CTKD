"""nnU-Net v2 three-class (background / kidney / tumor) trainers.

Teacher and Student use the three-class supervised loss. KD and CTKD add a
teacher soft loss with warmup: CTKD swaps the teacher's true-class and
argmax logits at teacher errors. TA and Robust KD subclass these trainers in
nnUNetTrainer_DynUNet.py.
"""
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_100epochs(nnUNetTrainer):
    """Standard nnU-Net trainer with a 100-epoch budget for the CV study."""

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        super().__init__(plans=plans, configuration=configuration, fold=fold, dataset_json=dataset_json, device=device)
        self.num_epochs = int(os.environ.get("KITS_NUM_EPOCHS", "100"))








# ---------------------------------------------------------------------------
# Three-class softmax trainers (background / kidney / tumor)
# ---------------------------------------------------------------------------
class _ThreeClassMixin:
    """Force nnU-Net to use three class labels instead of regions."""

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        dataset_json = dict(dataset_json)
        dataset_json["labels"] = {"background": 0, "kidney": 1, "tumor": 2}
        dataset_json["regions_class_order"] = None
        super().__init__(plans, configuration, fold, dataset_json, device)

    def initialize(self):
        super().initialize()
        iters = int(os.environ.get("KITS_NUM_ITERS", "0"))
        val_iters = int(os.environ.get("KITS_NUM_VAL_ITERS", "0"))
        if iters > 0:
            self.num_iterations_per_epoch = iters
        if val_iters > 0:
            self.num_val_iterations_per_epoch = val_iters
        self.print_to_log_file(
            f"iterations_per_epoch={self.num_iterations_per_epoch} "
            f"val_iterations_per_epoch={self.num_val_iterations_per_epoch}"
        )


class nnUNetTrainer_3clsTeacher(_ThreeClassMixin, nnUNetTrainer_100epochs):
    pass


class nnUNetTrainer_3clsStudent(_ThreeClassMixin, nnUNetTrainer_100epochs):
    pass


class _KD3Trainer(_ThreeClassMixin, nnUNetTrainer_100epochs):
    correct_wrong_teacher_logits = False

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.kd_alpha = float(os.environ.get("KITS_KD_ALPHA", "0.3"))
        self.kd_temperature = float(os.environ.get("KITS_KD_TEMPERATURE", "1.0"))
        self.teacher_model_folder = os.environ.get("KITS_TEACHER_MODEL_FOLDER")
        self.teacher = None
        self.warmup_enabled = int(os.environ.get("KITS_WARMUP_ENABLED", "0")) == 1
        self.warmup_hard_epochs = int(os.environ.get("KITS_WARMUP_HARD_EPOCHS", "20"))
        self.warmup_ramp_epochs = int(os.environ.get("KITS_WARMUP_RAMP_EPOCHS", "20"))
        if self.warmup_hard_epochs < 0 or self.warmup_ramp_epochs < 0:
            raise ValueError(
                "KITS_WARMUP_HARD_EPOCHS and KITS_WARMUP_RAMP_EPOCHS must be non-negative"
            )
        save_every = int(os.environ.get("KITS_SAVE_EVERY", "0"))
        if save_every > 0:
            self.save_every = save_every

    def initialize(self):
        super().initialize()
        if self.warmup_enabled:
            self.print_to_log_file(
                f"KITS_WARMUP enabled hard_epochs={self.warmup_hard_epochs} "
                f"ramp_epochs={self.warmup_ramp_epochs} target_alpha={self.kd_alpha}"
            )
        if self.save_every != 50:
            self.print_to_log_file(f"KITS_SAVE_EVERY={self.save_every}")
        if not self.teacher_model_folder:
            raise RuntimeError("Set KITS_TEACHER_MODEL_FOLDER to the matching teacher result folder")
        teacher_path = Path(self.teacher_model_folder)
        if not teacher_path.is_dir():
            raise FileNotFoundError(f"Teacher model folder not found: {teacher_path}")
        predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=False,
            perform_everything_on_device=False,
            device=self.device,
            verbose=False,
            verbose_preprocessing=False,
        )
        predictor.initialize_from_trained_model_folder(
            str(teacher_path), use_folds=(int(self.fold),), checkpoint_name="checkpoint_final.pth"
        )
        self.teacher = predictor.network.to(self.device).eval()
        self.teacher.requires_grad_(False)
        self.print_to_log_file(
            f"Loaded checkpoint_final.pth 3-class fold {self.fold} teacher from {teacher_path}; "
            f"KD alpha={self.kd_alpha}, temperature={self.kd_temperature}, "
            f"CTKD={self.correct_wrong_teacher_logits}"
        )
        del predictor

    def _kd_alpha_for_epoch(self, epoch):
        """Return the soft-loss weight for a zero-based epoch."""
        if not self.warmup_enabled:
            return self.kd_alpha
        if epoch < self.warmup_hard_epochs:
            return 0.0
        if epoch < self.warmup_hard_epochs + self.warmup_ramp_epochs:
            if self.warmup_ramp_epochs == 0:
                return self.kd_alpha
            step = epoch - self.warmup_hard_epochs + 1
            return self.kd_alpha * min(1.0, step / self.warmup_ramp_epochs)
        return self.kd_alpha

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        if self.warmup_enabled:
            alpha = self._kd_alpha_for_epoch(self.current_epoch)
            self.print_to_log_file(
                f"KITS_WARMUP epoch={self.current_epoch + 1} alpha={alpha:.6f}"
            )

    @staticmethod
    def _first(output):
        return output[0] if isinstance(output, (tuple, list)) else output

    def _soft_distillation_loss(self, student_logits, teacher_logits, target):
        temperature = self.kd_temperature
        target = target.long()
        if target.dim() == 5 and target.shape[1] == 1:
            y = target[:, 0]
        elif target.dim() == 4:
            y = target
        else:
            raise RuntimeError(
                f"Unexpected target shape for 3-class CTKD: {tuple(target.shape)}"
            )
        teacher_logits = teacher_logits.detach()

        if self.correct_wrong_teacher_logits:
            m = teacher_logits.argmax(dim=1)
            wrong = m.ne(y)
            y_idx = y.unsqueeze(1)
            m_idx = m.unsqueeze(1)
            ty = teacher_logits.gather(1, y_idx)
            tm = teacher_logits.gather(1, m_idx)
            corrected = teacher_logits.clone()
            corrected.scatter_(1, y_idx, torch.where(wrong.unsqueeze(1), tm, ty))
            corrected.scatter_(1, m_idx, torch.where(wrong.unsqueeze(1), ty, tm))
        else:
            corrected = teacher_logits

        student_log = torch.log_softmax(student_logits / temperature, dim=1)
        teacher_log = torch.log_softmax(corrected / temperature, dim=1)
        kl = F.kl_div(student_log, teacher_log, log_target=True, reduction="none")
        return kl.sum(dim=1).mean() * (temperature ** 2)

    def train_step(self, batch: dict) -> dict:
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        if isinstance(target, (tuple, list)):
            target = [t.to(self.device, non_blocking=True) for t in target]
            target_full = target[0]
        else:
            target = target.to(self.device, non_blocking=True)
            target_full = target

        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
            student_output = self.network(data)
            supervised_loss = self.loss(student_output, target)
            student_full = self._first(student_output)
            alpha = self._kd_alpha_for_epoch(self.current_epoch)
            if alpha > 0:
                with torch.no_grad():
                    teacher_logits = self.teacher(data)
                    teacher_logits = self._first(teacher_logits)
                soft_loss = self._soft_distillation_loss(student_full, teacher_logits, target_full)
                loss = (1 - alpha) * supervised_loss + alpha * soft_loss
            else:
                loss = supervised_loss

        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()

        return {"loss": loss.detach().cpu().numpy()}


class nnUNetTrainer_3clsKD(_KD3Trainer):
    pass


class nnUNetTrainer_3clsCTKD(_KD3Trainer):
    correct_wrong_teacher_logits = True
