# Copyright (c) OpenMMLab. All rights reserved.

from __future__ import annotations

import argparse
import os
import os.path as osp
from typing import List

import torch
import numpy as np
from mmengine.config import Config
from mmengine.registry import init_default_scope
from PIL import Image

import mmcv
from mmseg.apis import init_model, inference_model
from mmseg.registry import TRANSFORMS


@TRANSFORMS.register_module()
class PadToMultiple:
    """Pad image to multiple of a divisor (no resize).

    Required Keys:
    - img
    Modified Keys:
    - img, img_shape, pad_shape
    """

    def __init__(self, size_divisor: int = 16, pad_val: int = 0) -> None:
        self.size_divisor = int(size_divisor)
        self.pad_val = int(pad_val)

    def __call__(self, results: dict) -> dict:
        img = results['img']
        img = mmcv.impad_to_multiple(img, self.size_divisor, pad_val=self.pad_val)
        results['img'] = img
        results['img_shape'] = img.shape[:2]
        results['pad_shape'] = img.shape[:2]
        return results


def _list_label_filenames(labels_dir: str) -> List[str]:
    names = [n for n in os.listdir(labels_dir) if not n.startswith('.')]
    names = [n for n in names if osp.isfile(osp.join(labels_dir, n))]
    names = sorted(names)
    return names


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _save_mask_tif(mask: np.ndarray, out_path: str) -> None:
    # Expected: HxW, uint8/uint16. Save as single-channel TIFF.
    if mask.ndim != 2:
        raise ValueError(f'Expected 2D mask, got shape={mask.shape}')
    if mask.dtype != np.uint8:
        # OEM has 9 classes; uint8 is enough.
        mask = mask.astype(np.uint8)
    Image.fromarray(mask, mode='L').save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Generate pseudo labels for DFC25 Track1 using RGB images.')
    parser.add_argument(
        '--data-root',
        default='/hdd1/zyh/IGRSS/Datasets/dfc25_track1/train',
        help='DFC25 track1 train folder containing rgb_images/labels/.')
    parser.add_argument(
        '--rgb-dirname',
        default='rgb_images',
        help='RGB image folder name under data-root.')
    parser.add_argument(
        '--labels-dirname',
        default='labels',
        help='Reference labels folder name under data-root (filenames only).')
    parser.add_argument(
        '--out-dirname',
        default='labels_pl',
        help='Output pseudo-label folder name under data-root.')
    parser.add_argument(
        '--config',
        default=
        '/hdd1/zyh/Cursor_IGRSS/mmsegmentation/work_dirs/dinov3_upernet_oem/upernet_dinov3-vitl16_frozen_2xb2-80k_oem-512x512.py',
        help='MMSeg config used for training.')
    parser.add_argument(
        '--checkpoint',
        default=
        '/hdd1/zyh/Cursor_IGRSS/mmsegmentation/work_dirs/dinov3_upernet_oem/iter_80000.pth',
        help='Checkpoint to load.')
    parser.add_argument(
        '--device',
        default='cuda:0',
        help='Device for inference, e.g. cuda:0 or cpu.')
    parser.add_argument(
        '--max-items',
        type=int,
        default=-1,
        help='If >0, only process first N files (debug).')
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Overwrite existing outputs.')
    parser.add_argument(
        '--log-interval',
        type=int,
        default=50,
        help='Log progress every N images.')
    args = parser.parse_args()

    data_root = args.data_root
    rgb_dir = osp.join(data_root, args.rgb_dirname)
    labels_dir = osp.join(data_root, args.labels_dirname)
    out_dir = osp.join(data_root, args.out_dirname)

    assert osp.isdir(rgb_dir), f'RGB dir not found: {rgb_dir}'
    assert osp.isdir(labels_dir), f'Labels dir not found: {labels_dir}'
    _ensure_dir(out_dir)

    # Build model from training config, but avoid any resize in test pipeline.
    # For ViT patch size=16, we pad (not resize) to a multiple of 16.
    cfg = Config.fromfile(args.config)
    init_default_scope(cfg.get('default_scope', 'mmseg'))

    # Minimal test pipeline: load -> pad to multiple -> pack
    cfg.test_pipeline = [
        dict(type='LoadImageFromFile'),
        dict(type='PadToMultiple', size_divisor=16, pad_val=0),
        dict(type='PackSegInputs'),
    ]

    # NOTE: In PyTorch 2.6+, torch.load defaults to weights_only=True, which
    # often fails on mmengine checkpoints. We intentionally load with
    # weights_only=False here (trusted local checkpoint) and then load the
    # state_dict into the model.
    model = init_model(cfg, checkpoint=None, device=args.device)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    state_dict = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f'Warning: missing keys: {len(missing)}')
    if unexpected:
        print(f'Warning: unexpected keys: {len(unexpected)}')
    model.eval()

    names = _list_label_filenames(labels_dir)
    if args.max_items and args.max_items > 0:
        names = names[:args.max_items]

    total = len(names)
    print(f'Total files to process: {total}')

    for idx, name in enumerate(names, start=1):
        rgb_path = osp.join(rgb_dir, name)
        out_path = osp.join(out_dir, name)

        if not osp.isfile(rgb_path):
            raise FileNotFoundError(f'Missing RGB image: {rgb_path}')

        if (not args.overwrite) and osp.isfile(out_path):
            if idx % args.log_interval == 0 or idx == total:
                print(f'[{idx}/{total}] exists, skip: {name}')
            continue

        # Remember original size for cropping padded predictions.
        with Image.open(rgb_path) as im:
            ori_w, ori_h = im.size

        result = inference_model(model, rgb_path)
        pred = result.pred_sem_seg.data
        pred = pred.squeeze(0).detach().cpu().numpy()
        pred = pred[:ori_h, :ori_w]

        _save_mask_tif(pred, out_path)

        if idx % args.log_interval == 0 or idx == total:
            uniq = np.unique(pred)
            u_preview = uniq[:20].tolist()
            print(
                f'[{idx}/{total}] saved {name} '
                f'(shape={pred.shape}, uniq_preview={u_preview})')

    print(f'Done. Pseudo labels saved to: {out_dir}')


if __name__ == '__main__':
    main()

