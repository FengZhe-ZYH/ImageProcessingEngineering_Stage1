# Copyright (c) OpenMMLab. All rights reserved.

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn
from mmengine.model import BaseModule

from mmseg.registry import MODELS


@MODELS.register_module()
class DINOv3ViTBackbone(BaseModule):
    """DINOv3 ViT backbone (HuggingFace) for MMSeg.

    Wraps ``transformers``' DINOv3ViTModel and returns multi-level feature maps
    (B, C, H, W) for decoder heads like UPerNet.

    - Hidden states are taken from transformer layers and reshaped to a patch
      grid.
    - CLS token and register tokens are removed before reshaping.
    - By default, backbone is frozen (no grad).
    """

    def __init__(
        self,
        pretrained: str,
        out_indices: Sequence[int] = (5, 11, 17, 23),
        freeze: bool = True,
        interpolate_pos_encoding: bool | None = None,
        init_cfg=None,
    ) -> None:
        super().__init__(init_cfg=init_cfg)

        try:
            from transformers import AutoModel
        except Exception as e:  # pragma: no cover
            raise ImportError(
                'DINOv3ViTBackbone requires `transformers` installed.') from e

        self.pretrained = pretrained
        self.out_indices = tuple(out_indices)
        self.freeze = freeze
        self.interpolate_pos_encoding = interpolate_pos_encoding

        self.model = AutoModel.from_pretrained(
            pretrained, trust_remote_code=True)

        self.patch_size = int(getattr(self.model.config, 'patch_size', 16))
        self.embed_dims = int(getattr(self.model.config, 'hidden_size', 1024))
        self.num_layers = int(
            getattr(self.model.config, 'num_hidden_layers', 24))
        self.num_register_tokens = int(
            getattr(self.model.config, 'num_register_tokens', 0))

        if self.freeze:
            for p in self.model.parameters():
                p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.model.eval()
        return self

    def _infer_hw(self, x: torch.Tensor) -> Tuple[int, int]:
        h, w = x.shape[-2:]
        if h % self.patch_size != 0 or w % self.patch_size != 0:
            raise ValueError(
                f'Input size {(h, w)} must be divisible by patch_size '
                f'{self.patch_size}.')
        return h // self.patch_size, w // self.patch_size

    def forward(self, x: torch.Tensor):
        ctx = torch.no_grad() if self.freeze else torch.enable_grad()
        with ctx:
            kwargs = dict(output_hidden_states=True)
            if self.interpolate_pos_encoding is not None:
                kwargs['interpolate_pos_encoding'] = self.interpolate_pos_encoding
            out = self.model(pixel_values=x, **kwargs)

        hidden_states = out.hidden_states  # len = num_layers + 1
        ph, pw = self._infer_hw(x)

        num_special = 1 + self.num_register_tokens  # CLS + registers
        feats = []
        for i in self.out_indices:
            if i < 0 or i >= self.num_layers:
                raise IndexError(
                    f'out_indices {self.out_indices} out of range for '
                    f'num_layers={self.num_layers}')
            hs = hidden_states[i + 1]  # embedding output is hidden_states[0]
            patch_tokens = hs[:, num_special:, :]
            if patch_tokens.shape[1] != ph * pw:
                raise RuntimeError(
                    f'Unexpected token length {patch_tokens.shape[1]} vs '
                    f'expected {ph*pw}.')
            feat = patch_tokens.transpose(1, 2).reshape(
                -1, self.embed_dims, ph, pw)
            feats.append(feat)

        return tuple(feats)

