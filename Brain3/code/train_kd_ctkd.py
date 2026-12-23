from __future__ import annotations
import torch
import torch.nn.functional as F

def kd_loss(student_logits: torch.Tensor, labels: torch.Tensor, teacher_logits: torch.Tensor, alpha: float, temperature: float) -> torch.Tensor:
    hard = F.cross_entropy(student_logits, labels)
    soft = F.kl_div(F.log_softmax(student_logits / temperature, dim=1), F.softmax(teacher_logits / temperature, dim=1), reduction='batchmean') * temperature ** 2
    return alpha * hard + (1.0 - alpha) * soft

def ctkd_loss(student_logits: torch.Tensor, labels: torch.Tensor, teacher_logits: torch.Tensor, alpha: float, label_smoothing: float=0.0) -> torch.Tensor:
    """The paper's correction: swap teacher mass at GT and teacher argmax when they disagree."""
    target = F.softmax(teacher_logits, dim=1).detach().clone()
    teacher_label = target.argmax(dim=1)
    mask = teacher_label.ne(labels)
    rows = torch.arange(labels.shape[0], device=labels.device)[mask]
    gt, predicted = (labels[mask], teacher_label[mask])
    target[rows, gt], target[rows, predicted] = (target[rows, predicted].clone(), target[rows, gt].clone())
    hard = F.cross_entropy(student_logits, labels, label_smoothing=label_smoothing)
    corrected_soft = -(target * F.log_softmax(student_logits, dim=1)).sum(dim=1).mean()
    return alpha * hard + (1.0 - alpha) * corrected_soft
