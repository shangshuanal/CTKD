"""Shared PTV distillation mixin for the MONAI trainers."""
from copy import deepcopy
import os

import torch
import torch.nn.functional as F
from torch import nn
from torch import autocast

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans


class _PTVDistillationMixin:
    alpha_hard = 0.5
    temperature = 1.0

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 100
        self.teacher_checkpoint = os.environ.get("NNUNET_TEACHER_CHECKPOINT", "")
        self.teacher_network = None

    def on_train_start(self):
        super().on_train_start()
        if not self.teacher_checkpoint or not os.path.isfile(self.teacher_checkpoint):
            raise FileNotFoundError(
                "Set NNUNET_TEACHER_CHECKPOINT to the corresponding fold's "
                f"teacher checkpoint. Current value: {self.teacher_checkpoint!r}"
            )

        # Build the same full-width architecture used by the teacher trainer.
        self.teacher_network = self.build_teacher_network_architecture(
            self.plans_manager,
            self.configuration_manager,
            self.num_input_channels,
            self.label_manager.num_segmentation_heads,
            self.enable_deep_supervision,
        ).to(self.device)
        checkpoint = torch.load(self.teacher_checkpoint, map_location="cpu", weights_only=False)
        teacher_state = checkpoint.get("network_weights", checkpoint.get("state_dict"))
        if teacher_state is None:
            raise RuntimeError(
                f"No network_weights/state_dict in teacher checkpoint: {self.teacher_checkpoint}"
            )
        self.teacher_network.load_state_dict(teacher_state, strict=True)
        self.teacher_network.eval()
        for parameter in self.teacher_network.parameters():
            parameter.requires_grad_(False)
        self.print_to_log_file(
            f"Loaded frozen teacher: {self.teacher_checkpoint}",
            also_print_to_console=True,
        )

    @staticmethod
    def _highest_resolution(value):
        return value[0] if isinstance(value, (list, tuple)) else value

    def _class_balanced_soft_loss(self, student_logits, teacher_logits, target, correct_teacher):
        """Soft CE averaged over valid voxels."""
        temperature = float(self.temperature)
        student_log_probs = F.log_softmax(student_logits.float() / temperature, dim=1)
        teacher_probs = F.softmax(teacher_logits.float() / temperature, dim=1).detach()

        # This is the user's hard correction: flip the teacher's binary soft
        # target only where its predicted class disagrees with the ground truth.
        if not correct_teacher:
            gt = target[:, 0].long()
            teacher_pred = teacher_probs.argmax(dim=1)
            wrong = teacher_pred.ne(gt).unsqueeze(1)
            teacher_probs = torch.where(wrong, teacher_probs.flip(1), teacher_probs)

        per_voxel = -(teacher_probs * student_log_probs).sum(dim=1)
        gt = target[:, 0].long()
        valid = gt.eq(0) | gt.eq(1)
        return (per_voxel * valid).sum() / valid.sum().clamp_min(1)

    def train_step(self, batch: dict) -> dict:
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        if isinstance(target, (list, tuple)):
            target_device = [item.to(self.device, non_blocking=True) for item in target]
        else:
            target_device = target.to(self.device, non_blocking=True)
        target_top = self._highest_resolution(target_device)

        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=self.device.type == "cuda"):
            student_output = self.network(data)
            # Keep nnU-Net's native Dice + CE hard loss and deep supervision.
            hard_loss = self.loss(student_output, target_device)
            with torch.no_grad():
                teacher_output = self.teacher_network(data)
            student_top = self._highest_resolution(student_output)
            teacher_top = self._highest_resolution(teacher_output)
            soft_loss = self._class_balanced_soft_loss(
                student_top, teacher_top, target_top,
                correct_teacher=self.method_name == "kd"
            )
            total_loss = self.alpha_hard * hard_loss + (1.0 - self.alpha_hard) * soft_loss

        if self.grad_scaler is not None:
            self.grad_scaler.scale(total_loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        # nnU-Net versions that bundle collate_outputs without torch.Tensor
        # support expect host-side scalar/array values from train_step.
        return {"loss": float(total_loss.detach().cpu().item())}





