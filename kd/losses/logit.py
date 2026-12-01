"""Output (logit) KD for anchor-based YOLO heads.

Follows Mehta & Ozturk, "Object detection at 200 FPS" (2018): cls and box terms
are weighted by teacher objectness so background anchors don't dominate.
Assumes student and teacher share anchors (the trainer syncs them).
"""
import torch
import torch.nn.functional as F

from kd.losses.base import BuildContext, KDLoss, register


def soft_bce(student_logits, teacher_logits, temperature: float = 1.0):
    """Bernoulli KL(teacher || student) * T^2. Same grads as BCE, but 0 at a perfect match."""
    T = temperature
    p = torch.sigmoid(teacher_logits / T)
    bce = F.binary_cross_entropy_with_logits(student_logits / T, p, reduction="none")
    entropy = F.binary_cross_entropy_with_logits(teacher_logits / T, p, reduction="none")
    return (bce - entropy) * T * T


def _weighted_mean(values, weights):
    return (values * weights).sum() / weights.sum().clamp(min=1e-6)


@register("logit")
class LogitKD(KDLoss):
    kind = "logit"

    def __init__(self, ctx: BuildContext, obj: float = 1.0, cls: float = 1.0, box: float = 0.5,
                 temperature: float = 1.0):
        super().__init__(ctx)
        self.w_obj, self.w_cls, self.w_box, self.T = obj, cls, box, temperature

    def forward(self, inputs):
        s_heads, t_heads = inputs.student_heads, inputs.teacher_heads
        if len(s_heads) != len(t_heads):
            raise ValueError(f"logit KD: student has {len(s_heads)} detection levels, teacher {len(t_heads)}")
        obj = cls = box = 0.0
        with torch.autocast(device_type="cuda", enabled=False):
            for s, t in zip(s_heads, t_heads):
                if s.shape != t.shape:
                    raise ValueError(f"logit KD: head shape mismatch student {tuple(s.shape)} vs teacher {tuple(t.shape)}")
                s, t = s.float(), t.float().detach()
                t_obj = torch.sigmoid(t[..., 4])
                obj = obj + soft_bce(s[..., 4], t[..., 4], self.T).mean()
                cls = cls + _weighted_mean(soft_bce(s[..., 5:], t[..., 5:], self.T).mean(-1), t_obj)
                box_err = F.mse_loss(torch.sigmoid(s[..., :4]), torch.sigmoid(t[..., :4]), reduction="none").mean(-1)
                box = box + _weighted_mean(box_err, t_obj)
        n = len(s_heads)
        return {"obj": self.w_obj * obj / n, "cls": self.w_cls * cls / n, "box": self.w_box * box / n}
