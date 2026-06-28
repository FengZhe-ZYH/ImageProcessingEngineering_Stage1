_base_ = [
    '../upernet/upernet_dinov3-vitl16_frozen_2xb2-80k_oem-512x512.py',
]

# -------------------------------------------------------------------------
# Domain Adaptation: OEM RGB (source, labeled) -> DFC25 Track1 RGB (target, unlabeled)
# Add scale consistency loss on both source and target.
# -------------------------------------------------------------------------

crop_size = (512, 512)

# Use the new segmentor
model = dict(
    type='EncoderDecoderWithScaleConsistency',
    # keep everything else from base model (backbone/neck/heads)
    scale_consistency_loss=dict(
        type='ScaleConsistencyLoss',
        use_confidence_mask=True,
        confidence_threshold=0.6,
        detach_teacher=True,
        loss_weight=1.0),
    scale_consistency_weight_src=0.05,
    scale_consistency_weight_tgt=0.1,
    scale_range=(0.85, 1.25),
    use_confidence_mask=True,
    confidence_threshold=0.7,
    detach_teacher=True,
    decode_head=dict(num_classes=8),
    auxiliary_head=dict(num_classes=8),
)

# Dataset uses 8 classes with label ids 1..8. We set reduce_zero_label=True to
# map 1..8 -> 0..7 (0 treated as ignore).
num_classes = 8
metainfo_8c = dict(
    classes=(
        # from your metainfo (excluding background), corresponds to label ids 1..8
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
        [128, 64, 128],
        [244, 35, 232],
        [70, 70, 70],
        [220, 20, 60],
        [107, 142, 35],
        [0, 0, 142],
        [152, 251, 152],
        [0, 0, 230],
    ])

# -------------------------
# Source dataset (OEM RGB)
# -------------------------
source_dataset = dict(
    type='OpenEarthMapDataset',
    data_root='/hdd1/zyh/IGRSS/Datasets/OpenEarthMap',
    ann_file='train.txt',
    reduce_zero_label=True,
    metainfo=metainfo_8c,
    pipeline=[
        dict(type='LoadImageFromFile'),
        dict(type='LoadAnnotations'),
        dict(
            type='RandomResize',
            scale=(1024, 1024),
            ratio_range=(0.8, 1.4),
            keep_ratio=True),
        dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
        dict(type='RandomFlip', prob=0.5),
        dict(type='PhotoMetricDistortion'),
        dict(type='PackSegInputs'),
    ])

# -------------------------
# Target dataset (DFC25 RGB, unlabeled)
# -------------------------
target_dataset = dict(
    type='BaseSegDataset',
    data_root='/hdd1/zyh/IGRSS/Datasets/dfc25_track1/train',
    data_prefix=dict(img_path='rgb_images'),
    ann_file='/hdd1/zyh/Cursor_IGRSS/mmsegmentation/data/dfc25_track1/splits/train.txt',
    img_suffix='',
    pipeline=[
        dict(type='LoadImageFromFile'),
        # Unlabeled target: avoid seg-dependent transforms like RandomCrop.
        dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
        dict(type='RandomFlip', prob=0.5),
        dict(type='PhotoMetricDistortion'),
        dict(type='PackSegInputs'),
    ])

# Dual-stream training dataloader
# Dual-stream training dataloader
train_dataloader = dict(
    _delete_=True,
    batch_size=2,
    num_workers=0,
    persistent_workers=False,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type='DualStreamDataset',
        source=source_dataset,
        target=target_dataset,
        length='max'))

# Keep val/test as OEM RGB val to monitor segmentation performance on source domain
val_dataloader = dict(
    _delete_=True,
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='OpenEarthMapDataset',
        data_root='/hdd1/zyh/IGRSS/Datasets/OpenEarthMap',
        ann_file='val.txt',
        reduce_zero_label=True,
        metainfo=metainfo_8c,
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
            dict(type='ResizeToMultiple', size_divisor=16),
            dict(type='LoadAnnotations'),
            dict(type='PackSegInputs'),
        ]))

test_dataloader = val_dataloader
val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
test_evaluator = val_evaluator

