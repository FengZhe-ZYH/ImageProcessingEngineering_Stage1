# Copyright (c) OpenMMLab. All rights reserved.

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from mmseg.registry import MODELS
from mmseg.utils import SampleList
from ..utils import resize
from .encoder_decoder import EncoderDecoder


@MODELS.register_module()
class EncoderDecoderWithScaleConsistency(EncoderDecoder):
    """EncoderDecoder with scale consistency loss on both source and target.

    Training expects a data_batch like:
        dict(src=<labeled batch>, tgt=<unlabeled batch>)

    Each sub-batch should be in the standard MMSeg format after PackSegInputs:
        dict(inputs=Tensor, data_samples=List[SegDataSample])

    Total loss:
        L = L_sup^src + λ_src * L_sc^src + λ_tgt * L_sc^tgt
    """

    def __init__(self,
                 *args,
                 scale_consistency_loss: Dict,
                 scale_consistency_weight_src: float = 0.0,
                 scale_consistency_weight_tgt: float = 1.0,
                 scale_range: Tuple[float, float] = (0.85, 1.25),
                 use_confidence_mask: bool = True,
                 confidence_threshold: float = 0.7,
                 detach_teacher: bool = True,
                 **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # Build loss module (registered in MODELS)
        self.scale_consistency_loss = MODELS.build(scale_consistency_loss)
        # Keep also these knobs here for clarity (and easy cfg overrides)
        self.scale_consistency_weight_src = float(scale_consistency_weight_src)
        self.scale_consistency_weight_tgt = float(scale_consistency_weight_tgt)
        self.scale_range = tuple(scale_range)
        self.use_confidence_mask = bool(use_confidence_mask)
        self.confidence_threshold = float(confidence_threshold)
        self.detach_teacher = bool(detach_teacher)

    def _round_to_multiple(self, x: int, divisor: int) -> int:
        return max(divisor, int(math.ceil(x / divisor) * divisor))

    def _get_patch_divisor(self) -> int:
        # For ViT-like backbones, enforce divisibility by patch size.
        ps = getattr(self.backbone, 'patch_size', None)
        if ps is None:
            return 1
        try:
            return int(ps)
        except Exception:
            return 1

    def _forward_logits(self, inputs: Tensor) -> Tensor:
        feats = self.extract_feat(inputs)
        logits = self.decode_head.forward(feats)
        # Align to input spatial size (N, C, H, W)
        logits = resize(
            logits,
            size=inputs.shape[2:],
            mode='bilinear',
            align_corners=getattr(self.decode_head, 'align_corners', False))
        return logits

    def _make_scaled_view(self, inputs: Tensor) -> Tensor:
        n, c, h, w = inputs.shape
        s_min, s_max = self.scale_range
        scale = float(torch.empty(1, device=inputs.device).uniform_(s_min, s_max).item())
        new_h = max(1, int(round(h * scale)))
        new_w = max(1, int(round(w * scale)))
        divisor = self._get_patch_divisor()
        if divisor > 1:
            new_h = self._round_to_multiple(new_h, divisor)
            new_w = self._round_to_multiple(new_w, divisor)
        return F.interpolate(inputs, size=(new_h, new_w), mode='bilinear', align_corners=False)

    def _scale_consistency(self, inputs: Tensor) -> Tensor:
        # teacher: main view
        logits_main = self._forward_logits(inputs)
        logits_teacher = logits_main.detach() if self.detach_teacher else logits_main

        # student: scaled view
        inputs_scaled = self._make_scaled_view(inputs)
        logits_scaled = self._forward_logits(inputs_scaled)
        logits_scaled = resize(
            logits_scaled,
            size=logits_main.shape[2:],
            mode='bilinear',
            align_corners=getattr(self.decode_head, 'align_corners', False))

        # confidence mask from teacher (optional)
        confidence_mask = None
        if self.use_confidence_mask:
            with torch.no_grad():
                prob = torch.softmax(logits_teacher, dim=1)
                conf, _ = prob.max(dim=1)  # (N,H,W)
                confidence_mask = (conf > self.confidence_threshold).to(prob.dtype)

        return self.scale_consistency_loss(
            student_logits=logits_scaled,
            teacher_logits=logits_teacher,
            confidence_mask=confidence_mask)

    def train_step(self, data_batch: dict, optim_wrapper) -> dict:
        """Custom train step to consume dual-stream batches."""
        assert isinstance(data_batch, dict) and 'src' in data_batch, \
            'Dual-stream training expects data_batch with key "src".'

        src_batch = data_batch['src']
        tgt_batch = data_batch.get('tgt', None)

        # Apply data preprocessor separately (keeps MMSeg style).
        src_batch = self.data_preprocessor(src_batch, training=True)
        if tgt_batch is not None:
            tgt_batch = self.data_preprocessor(tgt_batch, training=True)

        src_inputs: Tensor = src_batch['inputs']
        src_samples: SampleList = src_batch['data_samples']

        losses = super().loss(src_inputs, src_samples)  # keep supervised loss unchanged

        if self.scale_consistency_weight_src > 0:
            loss_sc_src = self._scale_consistency(src_inputs)
            losses['loss_scale_consistency_src'] = loss_sc_src * self.scale_consistency_weight_src

        if tgt_batch is not None and self.scale_consistency_weight_tgt > 0:
            tgt_inputs: Tensor = tgt_batch['inputs']
            loss_sc_tgt = self._scale_consistency(tgt_inputs)
            losses['loss_scale_consistency_tgt'] = loss_sc_tgt * self.scale_consistency_weight_tgt

        parsed_losses, log_vars = self.parse_losses(losses)
        # Ensure all log_vars are scalar torch tensors (numel==1) for MMEngine
        # MessageHub (PyTorch 2.6 / MMEngine will assert this in some cases).
        for k, v in list(log_vars.items()):
            val: float
            if isinstance(v, (int, float)):
                val = float(v)
            elif hasattr(v, 'detach') and hasattr(v, 'numel'):
                if v.numel() == 1:
                    val = float(v.detach().cpu().item())
                else:
                    val = float(v.detach().float().mean().cpu().item())
            else:
                try:
                    import numpy as np
                    if isinstance(v, np.ndarray):
                        val = float(v.mean())
                    else:
                        val = float(v)
                except Exception:
                    log_vars.pop(k, None)
                    continue
            log_vars[k] = torch.tensor(val)
        optim_wrapper.update_params(parsed_losses)

        # Return a flat dict of scalars to be compatible with MMEngine
        # RuntimeInfoHook, which assumes every output item is scalar.
        out = dict(loss=parsed_losses, num_samples=torch.tensor(float(len(src_samples))))
        out.update(log_vars)
        return out

