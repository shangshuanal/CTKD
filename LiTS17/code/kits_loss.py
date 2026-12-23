import torch
import torch.nn.functional as F
def _soft_distillation_loss(self, student_logits, teacher_logits, target):
    temperature = self.kd_temperature
    target = target.long()
    if target.dim() == 5 and target.shape[1] == 1:
        y = target[:, 0]
    elif target.dim() == 4:
        y = target
    else:
        raise RuntimeError(f'Unexpected target shape for 3-class CTKD: {tuple(target.shape)}')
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
    kl = F.kl_div(student_log, teacher_log, log_target=True, reduction='none')
    return kl.sum(dim=1).mean() * temperature ** 2
