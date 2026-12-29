import torch.nn.functional as F

def distillation_loss(
    student_logits,
    teacher_logits,
    targets,
    temperature=2.0,
    alpha=0.5
):
    soft_loss = F.kl_div(
        F.log_softmax(
            student_logits / temperature,
            dim=-1
        ),
        F.softmax(
            teacher_logits.detach() / temperature,
            dim=-1
        ),
        reduction="batchmean"
    ) * temperature**2

    hard_loss = F.cross_entropy(
        student_logits,
        targets
    )
    return alpha * soft_loss + (1-alpha) * hard_loss
