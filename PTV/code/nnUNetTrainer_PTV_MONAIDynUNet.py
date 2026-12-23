"""PTV nnU-Net trainers backed by MONAI DynUNet.

Teacher: six planned resolution levels at full planned width.
Student/KD/CTKD: four levels at one-eighth planned width.
Deep supervision is disabled so all trainers return one full-resolution logits tensor.
"""
import random
import os
import numpy as np
import torch
from monai.networks.nets import DynUNet
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnUNetTrainer_PTV_Distill import _PTVDistillationMixin


PTV_FIXED_SEED = int(os.environ.get("PTV_FIXED_SEED", "2026"))


def _seed_ptv_training(seed=PTV_FIXED_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class _DynUNetNNUNetAdapter(torch.nn.Module):
    """Expose the decoder deep-supervision switch expected by nnU-Net."""
    def __init__(self, network):
        super().__init__()
        self.network = network
        self.decoder = torch.nn.Module()
        self.decoder.deep_supervision = False

    def forward(self, x):
        return self.network(x)


def _build_dynunet(configuration_manager, num_input_channels,
                   num_output_channels, width_divisor=1, num_stages=None):
    kwargs = configuration_manager.network_arch_init_kwargs
    features = list(kwargs["features_per_stage"])
    kernels = [tuple(int(x) for x in k) for k in kwargs["kernel_sizes"]]
    plan_strides = [tuple(int(x) for x in s) for s in kwargs["strides"]]
    planned_stages = len(features)
    stages = planned_stages if num_stages is None else int(num_stages)
    if stages < 3 or stages > planned_stages:
        raise ValueError(f"DynUNet stages must be in [3, {planned_stages}], got {stages}")
    if len(kernels) != planned_stages or len(plan_strides) != planned_stages:
        raise ValueError("features, kernel_sizes, and strides must have the same planned length")

    # nnU-Net plans give one stride per resolution level, including every
    # downsampling step. DynUNet additionally needs a stride-1 bottleneck.
    kernels = kernels[:stages] + [kernels[stages - 1]]
    strides = plan_strides[:stages] + [(1, 1, 1)]
    base_filters = [max(8, int(v) // width_divisor) for v in features[:stages]]
    filters = base_filters + [base_filters[-1]]
    upsample_kernel_size = strides[1:]
    if any(any(v < 1 for v in s) for s in strides):
        raise ValueError(f"Invalid DynUNet strides: {strides}")
    network = DynUNet(
        spatial_dims=3,
        in_channels=num_input_channels,
        out_channels=num_output_channels,
        kernel_size=kernels,
        strides=strides,
        upsample_kernel_size=upsample_kernel_size,
        filters=filters,
        deep_supervision=False,
        norm_name=("INSTANCE", {"affine": True}),
        act_name=("leakyrelu", {"inplace": True, "negative_slope": 0.01}),
        res_block=True,
    )
    return _DynUNetNNUNetAdapter(network)


class _PTVMONAIBase(nnUNetTrainer):
    width_divisor = 1
    num_stages = None

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 100
        self.enable_deep_supervision = False

    def initialize(self):
        _seed_ptv_training()
        super().initialize()
        self.print_to_log_file(f"Fixed training seed: {PTV_FIXED_SEED}")

    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager,
                                   num_input_channels, num_output_channels,
                                   enable_deep_supervision=True):
        return _build_dynunet(
            configuration_manager, num_input_channels, num_output_channels,
            cls.width_divisor, cls.num_stages)


class nnUNetTrainer_PTVMONAITeacher100(_PTVMONAIBase):
    """Full-width six-level MONAI DynUNet Teacher, trained for 100 epochs."""
    width_divisor = 1
    num_stages = 6


class nnUNetTrainer_PTVMONAIStudent100(_PTVMONAIBase):
    """One-eighth-width four-level MONAI DynUNet Student, trained for 100 epochs."""
    width_divisor = 8
    num_stages = 4


class _PTVMONAIDistillationMixin(_PTVDistillationMixin):
    width_divisor = 8
    num_stages = 4

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 100
        self.enable_deep_supervision = False

    def initialize(self):
        _seed_ptv_training()
        super().initialize()
        self.print_to_log_file(f"Fixed training seed: {PTV_FIXED_SEED}")

    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager,
                                   num_input_channels, num_output_channels,
                                   enable_deep_supervision=True):
        return _build_dynunet(
            configuration_manager, num_input_channels, num_output_channels,
            cls.width_divisor, cls.num_stages)

    @staticmethod
    def build_teacher_network_architecture(plans_manager, configuration_manager,
                                           num_input_channels, num_output_channels,
                                           enable_deep_supervision=True):
        return _build_dynunet(
            configuration_manager, num_input_channels, num_output_channels,
            width_divisor=1, num_stages=6)


class nnUNetTrainer_PTVVoxelKD100(_PTVMONAIDistillationMixin, nnUNetTrainer):
    """One-eighth-width four-level MONAI DynUNet KD Student."""
    method_name = "kd"


class nnUNetTrainer_PTVVoxelCTKD100(_PTVMONAIDistillationMixin, nnUNetTrainer):
    """One-eighth-width four-level MONAI DynUNet CTKD Student."""
    method_name = "ctkd"
