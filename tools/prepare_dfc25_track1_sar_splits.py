# Copyright (c) OpenMMLab. All rights reserved.

from __future__ import annotations

import argparse
import os
import os.path as osp
from typing import List, Tuple


def _list_tif_names(dir_path: str) -> List[str]:
    names = [n for n in os.listdir(dir_path) if n.lower().endswith('.tif')]
    names = [n for n in names if osp.isfile(osp.join(dir_path, n))]
    return sorted(names)


def _split(names: List[str], val_every: int) -> Tuple[List[str], List[str]]:
    train, val = [], []
    for i, n in enumerate(names):
        # deterministic split by index
        if val_every > 0 and (i % val_every) == 0:
            val.append(n)
        else:
            train.append(n)
    return train, val


def _write_list(path: str, names: List[str]) -> None:
    os.makedirs(osp.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        for n in names:
            f.write(n + '\n')


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Prepare DFC25 Track1 SAR splits using labels_pl names.')
    parser.add_argument(
        '--data-root',
        default='/hdd1/zyh/IGRSS/Datasets/dfc25_track1/train',
        help='Folder containing sar_images/ and labels_pl/.')
    parser.add_argument(
        '--out-dir',
        default='data/dfc25_track1/splits',
        help='Output dir (relative to repo root by default).')
    parser.add_argument(
        '--val-every',
        type=int,
        default=5,
        help='Put 1 out of every N samples into val (deterministic).')
    args = parser.parse_args()

    labels_pl = osp.join(args.data_root, 'labels_pl')
    sar_dir = osp.join(args.data_root, 'sar_images')
    assert osp.isdir(labels_pl), f'Missing labels_pl: {labels_pl}'
    assert osp.isdir(sar_dir), f'Missing sar_images: {sar_dir}'

    names = _list_tif_names(labels_pl)
    # Keep only names that also exist in sar_images.
    names = [n for n in names if osp.isfile(osp.join(sar_dir, n))]
    train, val = _split(names, args.val_every)

    repo_root = osp.dirname(osp.dirname(__file__))
    out_dir = args.out_dir
    if not osp.isabs(out_dir):
        out_dir = osp.join(repo_root, out_dir)
    train_path = osp.join(out_dir, 'train.txt')
    val_path = osp.join(out_dir, 'val.txt')

    _write_list(train_path, train)
    _write_list(val_path, val)
    print(f'Wrote train={len(train)} to {train_path}')
    print(f'Wrote val={len(val)} to {val_path}')


if __name__ == '__main__':
    main()

