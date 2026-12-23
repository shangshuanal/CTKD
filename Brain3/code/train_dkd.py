from __future__ import annotations
import torch
import torch.nn.functional as F

def dkd_loss(student: torch.Tensor, teacher: torch.Tensor, labels: torch.Tensor, t: float, tckd_weight: float, nckd_weight: float) -> torch.Tensor:
    """CE + target-class KD + non-target-class KD (Zhao et al., CVPR 2022)."""
    gt = torch.zeros_like(student).scatter_(1, labels[:, None], 1.0)
    student_log = F.log_softmax(student / t, 1)
    teacher_log = F.log_softmax(teacher / t, 1)
    selected = gt.bool()
    student_two_log = torch.cat((student_log.gather(1, labels[:, None]), torch.logsumexp(student_log.masked_fill(selected, float('-inf')), dim=1, keepdim=True)), 1)
    teacher_two_log = torch.cat((teacher_log.gather(1, labels[:, None]), torch.logsumexp(teacher_log.masked_fill(selected, float('-inf')), dim=1, keepdim=True)), 1)
    tckd = F.kl_div(student_two_log, teacher_two_log, reduction='batchmean', log_target=True) * t * t
    mask_logits = 1000.0 * gt
    nckd = F.kl_div(F.log_softmax(student / t - mask_logits, 1), F.softmax(teacher / t - mask_logits, 1), reduction='batchmean') * t * t
    return F.cross_entropy(student, labels) + tckd_weight * tckd + nckd_weight * nckd
