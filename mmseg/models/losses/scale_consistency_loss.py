# Copyright (c) OpenMMLab. All rights reserved.

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmseg.registry import MODELS


@MODELS.register_module()
class ScaleConsistencyLoss(nn.Module):
    """Scale consistency loss with KL divergence on softmax probabilities.

    The loss is computed between two logits of the *same* image under different
    scales:
    - teacher_logits: usually from main view (optionally detached)
    - student_logits: from scaled view (resized back to teacher resolution)

    KL( softmax(student) || softmax(teacher) )

    Optional confidence mask is derived from teacher max probability.
    """

    def __init__(self,
                 use_confidence_mask: bool = True,
                 confidence_threshold: float = 0.7,
                 detach_teacher: bool = True,
                 eps: float = 1e-8,
                 loss_weight: float = 1.0) -> None:
        super().__init__()
        self.use_confidence_mask = use_confidence_mask
        self.confidence_threshold = float(confidence_threshold)
        self.detach_teacher = detach_teacher
        self.eps = float(eps)
        self.loss_weight = float(loss_weight)

    def forward(self,
                student_logits: torch.Tensor,
                teacher_logits: torch.Tensor,
                confidence_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute pixel-wise KL and reduce to scalar.

        Args:
            student_logits (Tensor): (N, C, H, W)
            teacher_logits (Tensor): (N, C, H, W)
            confidence_mask (Tensor, optional): (N, 1, H, W) or (N, H, W)
                with 0/1 values. If None and use_confidence_mask is True,
                derive from teacher.
        """
        assert student_logits.shape == teacher_logits.shape, \
            f'logits shape mismatch: {student_logits.shape} vs {teacher_logits.shape}'

        if self.detach_teacher:
            teacher_logits = teacher_logits.detach()

        # student: p_s, teacher: p_t
        log_p_s = F.log_softmax(student_logits, dim=1)
        p_s = log_p_s.exp()
        log_p_t = F.log_softmax(teacher_logits, dim=1)

        # KL(p_s || p_t) = sum_c p_s * (log p_s - log p_t)
        kl = (p_s * (log_p_s - log_p_t)).sum(dim=1)  # (N, H, W)

        if self.use_confidence_mask:
            if confidence_mask is None:
                with torch.no_grad():
                    p_t = F.softmax(teacher_logits, dim=1)
                    conf, _ = p_t.max(dim=1)  # (N, H, W)
                    confidence_mask = (conf > self.confidence_threshold).to(
                        dtype=kl.dtype)
            else:
                if confidence_mask.dim() == 4:
                    confidence_mask = confidence_mask.squeeze(1)
                confidence_mask = confidence_mask.to(dtype=kl.dtype)

            denom = confidence_mask.sum().clamp_min(self.eps)
            loss = (kl * confidence_mask).sum() / denom
        else:
            loss = kl.mean()

        return loss * self.loss_weight

