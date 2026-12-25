from __future__ import annotations
from pathlib import Path
import h5py
import torch
from torch import Tensor, nn

class KerasTrainingBatchNorm2d(nn.BatchNorm2d):
    """Keras population-variance running updates with compatible BN state keys."""

    def forward(self, x: Tensor) -> Tensor:
        if not self.training:
            return nn.functional.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, False, 0.0, self.eps)
        mean = x.mean(dim=(0, 2, 3))
        var = x.var(dim=(0, 2, 3), unbiased=False)
        with torch.no_grad():
            self.num_batches_tracked.add_(1)
            self.running_mean.mul_(1.0 - self.momentum).add_(mean.detach(), alpha=self.momentum)
            self.running_var.mul_(1.0 - self.momentum).add_(var.detach(), alpha=self.momentum)
        return (x - mean[None, :, None, None]) * torch.rsqrt(var[None, :, None, None] + self.eps) * self.weight[None, :, None, None] + self.bias[None, :, None, None]

def validate_teacher_split(checkpoint: Path | None, splits) -> None:
    if checkpoint is None:
        return
    import hashlib
    digest = hashlib.sha256('\n'.join((str(path) for split in splits for path, _ in split)).encode()).hexdigest()
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if state.get('split_sha256') != digest:
        raise ValueError('Teacher checkpoint split does not match current data split.')

class AttentionCNNGapTeacher(nn.Module):
    """AttentionCNN with the 33.5M Flatten->FC(256) head replaced by GAP + FC(128, 3).

    Same six conv/BN blocks and channel attention as the original teacher, but
    only ~0.29M parameters, which stops the head from memorising the training set.
    """

    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(1, 32, 3, padding=1), nn.Conv2d(32, 32, 3, padding=1), nn.Conv2d(32, 64, 3, padding=1), nn.Conv2d(64, 64, 3, padding=1), nn.Conv2d(64, 128, 3, padding=1), nn.Conv2d(128, 128, 3, padding=1)])
        self.bns = nn.ModuleList([KerasTrainingBatchNorm2d(c, eps=0.001, momentum=0.01) for c in (32, 32, 64, 64, 128, 128)])
        self.attention1, self.attention2 = (nn.Linear(32, 2), nn.Linear(2, 32))
        self.fc = nn.Linear(128, 3)

    def forward(self, x: Tensor) -> Tensor:
        x = self.bns[0](torch.relu(self.convs[0](x)))
        x = self.bns[1](torch.relu(self.convs[1](x)))
        x = nn.functional.max_pool2d(x, 2)
        avg, maximum = (x.mean((2, 3)), x.amax((2, 3)))
        weight = torch.sigmoid(self.attention2(torch.relu(self.attention1(avg))) + self.attention2(torch.relu(self.attention1(maximum)))).unsqueeze(-1).unsqueeze(-1)
        x = x * weight
        x = self.bns[2](torch.relu(self.convs[2](x)))
        x = self.bns[3](torch.relu(self.convs[3](x)))
        x = nn.functional.max_pool2d(x, 2)
        x = self.bns[4](torch.relu(self.convs[4](x)))
        x = self.bns[5](torch.relu(self.convs[5](x)))
        x = nn.functional.max_pool2d(x, 2)
        return self.fc(x.mean((2, 3)))

def three_class_teacher(checkpoint: Path | None=None) -> tuple[nn.Module, Path]:
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if state.get('task') != 'three-class':
            raise ValueError('Not a three-class teacher checkpoint')
        arch = state.get('arch', 'attention')
        assert arch == 'gap'
        teacher = AttentionCNNGapTeacher()
        teacher.load_state_dict(state['state_dict'])
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        return (teacher, checkpoint)
    raise ValueError('Supply the trained GAP Teacher checkpoint')
