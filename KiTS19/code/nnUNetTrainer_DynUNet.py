import importlib.util
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from monai.networks.nets import DynUNet

_KD_PATH = Path(__file__).resolve().parent / 'nnUNetTrainer_KD.py'
_spec = importlib.util.spec_from_file_location('_kd3_mod', str(_KD_PATH))
_kd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_kd)


class DynUNetDS(DynUNet):
    """DynUNet that returns the deep-supervision list in eval mode as well."""

    def forward(self, x):
        out = self.skip_layers(x)
        out = self.output_block(out)
        if self.deep_supervision:
            return [out] + list(self.heads)
        return out


def _build(plans_manager, configuration_manager, num_input_channels,
           num_output_channels, enable_deep_supervision, res_block):
    arch = configuration_manager.network_arch_init_kwargs
    strides = [list(s) for s in arch['strides']]
    kernels = [list(k) for k in arch['kernel_sizes']]
    filters = [int(f) for f in arch['features_per_stage']]
    deep_supr_num = max(1, len(strides) - 2)
    # Always instantiate the deep-supervision heads so that checkpoints saved
    # with DS can be loaded into inference networks (strict state_dict).
    net = DynUNetDS(
        spatial_dims=len(strides[0]),
        in_channels=num_input_channels,
        out_channels=num_output_channels,
        kernel_size=kernels,
        strides=strides,
        upsample_kernel_size=strides[1:],
        filters=filters,
        norm_name='instance',
        act_name='leakyrelu',
        deep_supervision=True,
        deep_supr_num=deep_supr_num,
        res_block=res_block,
        trans_bias=True,
        deep_supr_output='list',
    )
    net.deep_supervision = enable_deep_supervision
    return net


class _DynMixin:
    def initialize(self):
        bs = int(os.environ.get('KITS_BATCH_SIZE', '0'))
        if bs > 0:
            self.configuration_manager.configuration['batch_size'] = bs
        seed = int(os.environ.get('KITS_SEED', '0'))
        if seed > 0:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            self.print_to_log_file(f"KITS_SEED={seed}")
        super().initialize()

    @staticmethod
    def _build_dyn(plans_manager, configuration_manager, num_input_channels,
                   num_output_channels, enable_deep_supervision, res_block):
        return _build(plans_manager, configuration_manager, num_input_channels,
                      num_output_channels, enable_deep_supervision, res_block)

    def set_deep_supervision_enabled(self, enabled: bool):
        if self.is_ddp:
            mod = self.network.module
        else:
            mod = self.network
        try:
            from torch._dynamo.eval_frame import OptimizedModule
            if isinstance(mod, OptimizedModule):
                mod = mod._orig_mod
        except Exception:
            pass
        mod.deep_supervision = enabled


class nnUNetTrainer_DynTeacher(_DynMixin, _kd.nnUNetTrainer_3clsTeacher):
    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager,
                                   num_input_channels, num_output_channels,
                                   enable_deep_supervision=True):
        return _build(plans_manager, configuration_manager, num_input_channels,
                      num_output_channels, enable_deep_supervision, res_block=False)


class nnUNetTrainer_DynStudent(_DynMixin, _kd.nnUNetTrainer_3clsStudent):
    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager,
                                   num_input_channels, num_output_channels,
                                   enable_deep_supervision=True):
        return _build(plans_manager, configuration_manager, num_input_channels,
                      num_output_channels, enable_deep_supervision, res_block=False)


class nnUNetTrainer_DynKD(_DynMixin, _kd.nnUNetTrainer_3clsKD):
    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager,
                                   num_input_channels, num_output_channels,
                                   enable_deep_supervision=True):
        return _build(plans_manager, configuration_manager, num_input_channels,
                      num_output_channels, enable_deep_supervision, res_block=False)


class nnUNetTrainer_DynCTKD(_DynMixin, _kd.nnUNetTrainer_3clsCTKD):
    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager,
                                   num_input_channels, num_output_channels,
                                   enable_deep_supervision=True):
        return _build(plans_manager, configuration_manager, num_input_channels,
                      num_output_channels, enable_deep_supervision, res_block=False)


class _NoDS:
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.enable_deep_supervision = False

    def initialize(self):
        super().initialize()
        assert not self.enable_deep_supervision and not self.network.deep_supervision
        self.print_to_log_file("NoDS verified: full-resolution output only")

class nnUNetTrainer_DynNoDSStudent(_NoDS, nnUNetTrainer_DynStudent):
    pass

class nnUNetTrainer_DynNoDSKD(_NoDS, nnUNetTrainer_DynKD):
    pass

class nnUNetTrainer_DynNoDSCTKD(_NoDS, nnUNetTrainer_DynCTKD):
    pass


class nnUNetTrainer_DynNoDSLS(nnUNetTrainer_DynNoDSStudent):
    """Label-smoothing Student baseline (hard loss only)."""

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.ls_epsilon = float(os.environ.get("KITS_LS_EPSILON", "0.1"))
        if not 0.0 <= self.ls_epsilon < 1.0:
            raise ValueError("KITS_LS_EPSILON must be in [0, 1)")

    def initialize(self):
        super().initialize()
        self.print_to_log_file(f"KITS_LS epsilon={self.ls_epsilon:.6f}")

    def _build_loss(self):
        loss = super()._build_loss()
        if self.enable_deep_supervision or not hasattr(loss, "ce"):
            raise RuntimeError("KITS LS expects the single-resolution NoDS loss")
        loss.ce.label_smoothing = self.ls_epsilon
        return loss


class nnUNetTrainer_DynNoDSRobust(nnUNetTrainer_DynNoDSKD):
    """Robust KD baseline: confidence-weighted KL from Teacher final."""

    def initialize(self):
        super().initialize()
        self.print_to_log_file("KITS_ROBUST confidence_weighted_kl=True")

    def _soft_distillation_loss(self, student_logits, teacher_logits, target):
        temperature = self.kd_temperature
        if target.dim() == 5 and target.shape[1] == 1:
            y = target[:, 0].long()
        elif target.dim() == 4:
            y = target.long()
        else:
            raise RuntimeError(
                f"Unexpected target shape for robust KD: {tuple(target.shape)}"
            )
        teacher_logits = teacher_logits.detach()
        student_log = torch.log_softmax(student_logits / temperature, dim=1)
        teacher_log = torch.log_softmax(teacher_logits / temperature, dim=1)
        with torch.no_grad():
            teacher_probs = torch.softmax(teacher_logits / temperature, dim=1)
            confidence = teacher_probs.gather(1, y.unsqueeze(1)).squeeze(1)
        kl = torch.nn.functional.kl_div(
            student_log, teacher_log, log_target=True, reduction="none"
        ).sum(dim=1)
        return (confidence * kl).mean() * (temperature ** 2)


class nnUNetTrainer_DynNoDSAssistant(nnUNetTrainer_DynNoDSKD):
    """TA first stage: train the intermediate-capacity assistant from Teacher."""

    def initialize(self):
        super().initialize()
        self.print_to_log_file("KITS_TA_STAGE=assistant")


class nnUNetTrainer_DynNoDSTA(nnUNetTrainer_DynNoDSKD):
    """TA second stage: distill Assistant final into Student."""

    def initialize(self):
        super().initialize()
        self.print_to_log_file("KITS_TA_STAGE=student")
