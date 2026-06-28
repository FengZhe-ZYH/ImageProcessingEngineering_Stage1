# Copyright (c) OpenMMLab. All rights reserved.

from __future__ import annotations

import logging
import os.path as osp
from typing import List

import mmengine
from mmengine.logging import print_log

from mmseg.registry import DATASETS
from .basesegdataset import BaseSegDataset


@DATASETS.register_module()
class OpenEarthMapDataset(BaseSegDataset):
    """OpenEarthMap (OEM) semantic segmentation dataset.

    Expected structure (official release):

    - data_root/
        - train.txt / val.txt / test.txt  (each line is a filename like
          "mexico_city_123.tif")
        - region-folder (e.g. "mexico_city")
            - images/<filename>.tif
            - labels/<filename>.tif

    The region folder is inferred from filename by ``rsplit('_', 1)[0]`` to
    support regions that contain underscores (e.g. "mexico_city").
    """

    # 8 classes with labels 1..8 observed in provided OEM masks.
    METAINFO = dict(
        classes=(
            'bareland',
            'rangeland',
            'developed_space',
            'road',
            'tree',
            'water',
            'agricultural_land',
            'building',
        ),
        palette=[
            [128, 0, 0],      # bareland      #800000
            [0, 255, 36],     # rangeland     #00FF24
            [148, 148, 148],  # developed_space #949494
            [255, 255, 255],  # road          #FFFFFF
            [34, 97, 38],     # tree          #226126
            [0, 69, 255],     # water         #0045FF
            [75, 181, 73],    # agricultural_land #4BB549
            [222, 31, 7],     # building      #DE1F07
        ],
    )

    def __init__(self, img_suffix: str = '.tif', seg_map_suffix: str = '.tif',
                 reduce_zero_label: bool = True, **kwargs) -> None:
        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            reduce_zero_label=reduce_zero_label,
            **kwargs,
        )

    def load_data_list(self) -> List[dict]:
        data_list: List[dict] = []
        missing = 0

        if not self.ann_file:
            raise ValueError(
                '`ann_file` must be provided for OpenEarthMapDataset, e.g. '
                '"train.txt" / "val.txt" / "test.txt".')

        ann_path = self.ann_file
        if self.data_root is not None and not osp.isabs(ann_path):
            ann_path = osp.join(self.data_root, ann_path)
        assert osp.isfile(ann_path), f'Failed to load ann_file: {ann_path}'

        lines = mmengine.list_from_file(ann_path, backend_args=self.backend_args)
        for line in lines:
            fname = line.strip()
            if not fname:
                continue
            region = fname.rsplit('_', 1)[0]
            img_path = osp.join(self.data_root, region, 'images', fname)
            seg_map_path = osp.join(self.data_root, region, 'labels', fname)
            # Some OEM entries (e.g. xBD RGB) may be missing until users
            # download external imagery. Skip missing pairs to keep training
            # robust.
            if not (osp.isfile(img_path) and osp.isfile(seg_map_path)):
                missing += 1
                continue
            data_list.append(
                dict(
                    img_path=img_path,
                    seg_map_path=seg_map_path,
                    label_map=self.label_map,
                    reduce_zero_label=self.reduce_zero_label,
                    seg_fields=[],
                ))

        data_list = sorted(data_list, key=lambda x: x['img_path'])
        if missing > 0:
            print_log(
                f'OpenEarthMapDataset skipped {missing} samples due to '
                'missing image/label files. If you use xBD regions, please '
                'download and place the RGB imagery as described in OEM '
                'readme.',
                logger='current',
                level=logging.WARNING)
        return data_list

