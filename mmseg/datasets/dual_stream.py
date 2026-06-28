# Copyright (c) OpenMMLab. All rights reserved.

from __future__ import annotations

import copy
from typing import Optional

from mmengine.dataset import force_full_init

from mmseg.registry import DATASETS


@DATASETS.register_module()
class DualStreamDataset:
    """A minimal dual-stream dataset wrapper for domain adaptation.

    It returns a dict with two sub-samples:
    - 'src': labeled source sample (with gt_seg_map)
    - 'tgt': unlabeled target sample (image only)

    Notes:
    - This is a minimal implementation to keep training loop unchanged:
      a single dataloader yields both streams per iteration.
    - Source/target datasets can have different pipelines and metainfo.
      The wrapper exposes source metainfo by default.
    """

    def __init__(self,
                 source: dict,
                 target: dict,
                 length: str = 'max',
                 metainfo: Optional[dict] = None,
                 lazy_init: bool = False) -> None:
        self.source = DATASETS.build(source)
        self.target = DATASETS.build(target)

        self._metainfo = metainfo if metainfo is not None else self.source.metainfo

        assert length in ['max', 'min', 'source', 'target']
        self.length = length

        self._fully_initialized = False
        if not lazy_init:
            self.full_init()

    @property
    def metainfo(self) -> dict:
        return copy.deepcopy(self._metainfo)

    def full_init(self) -> None:
        if self._fully_initialized:
            return
        self.source.full_init()
        self.target.full_init()
        self._fully_initialized = True

    @force_full_init
    def __len__(self) -> int:
        ls, lt = len(self.source), len(self.target)
        if self.length == 'source':
            return ls
        if self.length == 'target':
            return lt
        if self.length == 'min':
            return min(ls, lt)
        return max(ls, lt)

    @force_full_init
    def __getitem__(self, idx: int):
        ls, lt = len(self.source), len(self.target)
        src_idx = idx % ls
        tgt_idx = idx % lt
        return dict(src=self.source[src_idx], tgt=self.target[tgt_idx])

