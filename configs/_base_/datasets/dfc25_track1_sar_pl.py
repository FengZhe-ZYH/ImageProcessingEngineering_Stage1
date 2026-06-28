# dataset settings (DFC25 Track1 SAR + pseudo labels)
dataset_type = 'BaseSegDataset'
data_root = '/hdd1/zyh/IGRSS/Datasets/dfc25_track1/'

crop_size = (512, 512)

train_pipeline = [
    dict(type='LoadImageFromFile', color_type='unchanged'),
    dict(type='LoadAnnotations', reduce_zero_label=True),
    dict(
        type='RandomResize',
        scale=(2048, 512),
        ratio_range=(0.5, 2.0),
        keep_ratio=True),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    # SAR: avoid RGB-specific photometric distortion
    dict(type='PackSegInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile', color_type='unchanged'),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=False),
    dict(type='LoadAnnotations', reduce_zero_label=True),
    dict(type='PackSegInputs'),
]

metainfo = dict(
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

train_dataloader = dict(
    batch_size=2,
    num_workers=0,
    persistent_workers=False,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        reduce_zero_label=True,
        data_root=data_root + 'train',
        data_prefix=dict(img_path='sar_images', seg_map_path='labels_pl'),
        ann_file='/hdd1/zyh/Cursor_IGRSS/mmsegmentation/data/dfc25_track1/splits/train.txt',
        img_suffix='',
        seg_map_suffix='',
        pipeline=train_pipeline))

val_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        reduce_zero_label=True,
        data_root=data_root + 'val',
        data_prefix=dict(img_path='sar_images', seg_map_path='labels'),
        ann_file='/hdd1/zyh/Cursor_IGRSS/mmsegmentation/data/dfc25_track1/splits/val.txt',
        img_suffix='',
        seg_map_suffix='',
        pipeline=test_pipeline))

test_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        reduce_zero_label=True,
        data_root=data_root + 'train',
        data_prefix=dict(img_path='sar_images', seg_map_path='labels'),
        ann_file='/hdd1/zyh/Cursor_IGRSS/mmsegmentation/data/dfc25_track1/splits/train.txt',
        img_suffix='',
        seg_map_suffix='',
        pipeline=test_pipeline))

val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
test_evaluator = val_evaluator


