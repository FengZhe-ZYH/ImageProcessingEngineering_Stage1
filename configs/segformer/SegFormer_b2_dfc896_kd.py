norm_cfg = dict(type='SyncBN', requires_grad=True)
num_classes = 8
teacher_num_classes = 9
crop_size = (896, 896)
mit_b2_pretrained = '/hdd2/ayf/ayf_code/mmsegmentation/weight/mit_b2_20220624-66e8bf70.pth'
teacher_checkpoint = '/hdd2/ayf/ayf_code/dfc2025/weights/convb_segformer_openerathmap_768.pth'
class_weight = [1.9444, 0.5, 0.5727, 1.9191, 0.5588, 0.5, 0.5, 1.9444]
teacher = dict(
    type='EncoderDecoder',
    pretrained=None,
    backbone=dict(
        type='ConvNeXt',
        depths=[3, 3, 27, 3],
        dims=[128, 256, 512, 1024],
        drop_path_rate=0.4,
        layer_scale_init_value=1.0,
        out_indices=[0, 1, 2, 3],
        pretrained=None),
    decode_head=dict(
        type='SegformerHead',
        in_channels=[128, 256, 512, 1024],
        in_index=[0, 1, 2, 3],
        channels=512,
        dropout_ratio=0.1,
        num_classes=9,
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        align_corners=False,
        sampler=dict(type='OHEMPixelSampler', thresh=0.7, min_kept=100000),
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=1.0,
            use_lovasz=True,
            lovasz_loss_weight=0.6)),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))
model = dict(
    type='EncoderDecoderKD',
    teacher=dict(
        type='EncoderDecoder',
        pretrained=None,
        backbone=dict(
            type='ConvNeXt',
            depths=[3, 3, 27, 3],
            dims=[128, 256, 512, 1024],
            drop_path_rate=0.4,
            layer_scale_init_value=1.0,
            out_indices=[0, 1, 2, 3],
            pretrained=None),
        decode_head=dict(
            type='SegformerHead',
            in_channels=[128, 256, 512, 1024],
            in_index=[0, 1, 2, 3],
            channels=512,
            dropout_ratio=0.1,
            num_classes=9,
            norm_cfg=dict(type='SyncBN', requires_grad=True),
            align_corners=False,
            sampler=dict(type='OHEMPixelSampler', thresh=0.7, min_kept=100000),
            loss_decode=dict(
                type='CrossEntropyLoss',
                use_sigmoid=False,
                loss_weight=1.0,
                use_lovasz=True,
                lovasz_loss_weight=0.6)),
        train_cfg=dict(),
        test_cfg=dict(mode='whole')),
    teacher_checkpoint=
    '/hdd2/ayf/ayf_code/dfc2025/weights/convb_segformer_openerathmap_768.pth',
    kd_cfg=dict(
        temperature=4.0,
        loss_weight=0.1,
        teacher_conf_thresh=0.7,
        drop_teacher_bg=True),
    pretrained=None,
    backbone=dict(
        type='MixVisionTransformer',
        in_channels=3,
        embed_dims=64,
        num_stages=4,
        num_layers=[3, 4, 6, 3],
        num_heads=[1, 2, 5, 8],
        patch_sizes=[7, 3, 3, 3],
        strides=[4, 2, 2, 2],
        sr_ratios=[8, 4, 2, 1],
        out_indices=(0, 1, 2, 3),
        mlp_ratio=4,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        init_cfg=dict(
            type='Pretrained',
            checkpoint=
            '/hdd2/ayf/ayf_code/mmsegmentation/weight/mit_b2_20220624-66e8bf70.pth'
        )),
    decode_head=dict(
        type='SegformerHead',
        in_channels=[64, 128, 320, 512],
        in_index=[0, 1, 2, 3],
        channels=256,
        dropout_ratio=0.1,
        num_classes=8,
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            class_weight=[
                1.9444, 0.5, 0.5727, 1.9191, 0.5588, 0.5, 0.5, 1.9444
            ],
            use_lovasz=True,
            lovasz_loss_weight=1.0,
            loss_weight=1.0)),
    train_cfg=dict(),
    test_cfg=dict(mode='slide', crop_size=(896, 896), stride=(512, 512)))
dataset_type = 'DFC25Track1V2'
dataset_root = '/hdd2/ayf/ayf_code/SegMAN-main/data/dfc25/'
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=True),
    dict(type='Resize', img_scale=(3584, 896), ratio_range=(0.5, 2.0)),
    dict(
        type='RareClassRandomCrop',
        crop_size=(896, 896),
        rare_classes=[2, 3, 4, 7],
        min_rare_ratio=0.01,
        max_tries=30,
        cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(
        type='Normalize',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True),
    dict(type='Pad', size=(896, 896), pad_val=0, seg_pad_val=255),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg'])
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(3584, 896),
        img_ratios=[0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='ResizeToMultiple', size_divisor=32),
            dict(type='RandomFlip'),
            dict(
                type='Normalize',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img'])
        ])
]
data = dict(
    samples_per_gpu=2,
    workers_per_gpu=2,
    train=dict(
        type='DFC25Track1V2',
        img_dir='/hdd2/ayf/ayf_code/SegMAN-main/data/dfc25/train/sar_images',
        ann_dir='/hdd2/ayf/ayf_code/SegMAN-main/data/dfc25/train/labels',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotations', reduce_zero_label=True),
            dict(type='Resize', img_scale=(3584, 896), ratio_range=(0.5, 2.0)),
            dict(
                type='RareClassRandomCrop',
                crop_size=(896, 896),
                rare_classes=[2, 3, 4, 7],
                min_rare_ratio=0.01,
                max_tries=30,
                cat_max_ratio=0.75),
            dict(type='RandomFlip', prob=0.5),
            dict(type='PhotoMetricDistortion'),
            dict(
                type='Normalize',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(type='Pad', size=(896, 896), pad_val=0, seg_pad_val=255),
            dict(type='DefaultFormatBundle'),
            dict(type='Collect', keys=['img', 'gt_semantic_seg'])
        ]),
    val=dict(
        type='DFC25Track1V2',
        img_dir='/hdd2/ayf/ayf_code/SegMAN-main/data/dfc25/val/sar_images',
        ann_dir='/hdd2/ayf/ayf_code/SegMAN-main/data/dfc25/val/labels',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(
                type='MultiScaleFlipAug',
                img_scale=(3584, 896),
                img_ratios=[0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
                flip=False,
                transforms=[
                    dict(type='Resize', keep_ratio=True),
                    dict(type='ResizeToMultiple', size_divisor=32),
                    dict(type='RandomFlip'),
                    dict(
                        type='Normalize',
                        mean=[123.675, 116.28, 103.53],
                        std=[58.395, 57.12, 57.375],
                        to_rgb=True),
                    dict(type='ImageToTensor', keys=['img']),
                    dict(type='Collect', keys=['img'])
                ])
        ]),
    test=dict(
        type='DFC25Track1V2',
        img_dir='/hdd2/ayf/ayf_code/SegMAN-main/data/dfc25/test/sar_images',
        ann_dir='/hdd2/ayf/ayf_code/SegMAN-main/data/dfc25/test/labels',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(
                type='MultiScaleFlipAug',
                img_scale=(3584, 896),
                img_ratios=[0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
                flip=False,
                transforms=[
                    dict(type='Resize', keep_ratio=True),
                    dict(type='ResizeToMultiple', size_divisor=32),
                    dict(type='RandomFlip'),
                    dict(
                        type='Normalize',
                        mean=[123.675, 116.28, 103.53],
                        std=[58.395, 57.12, 57.375],
                        to_rgb=True),
                    dict(type='ImageToTensor', keys=['img']),
                    dict(type='Collect', keys=['img'])
                ])
        ]))
log_config = dict(
    interval=50, hooks=[dict(type='TextLoggerHook', by_epoch=False)])
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = None
resume_from = None
workflow = [('train', 1)]
cudnn_benchmark = True
optimizer = dict(
    type='AdamW',
    lr=6e-05,
    betas=(0.9, 0.999),
    weight_decay=0.01,
    paramwise_cfg=dict(
        custom_keys=dict(
            pos_block=dict(decay_mult=0.0),
            norm=dict(decay_mult=0.0),
            head=dict(lr_mult=10.0))))
fp16 = dict()
optimizer_config = dict(type='Fp16OptimizerHook', loss_scale=512.0)
lr_config = dict(
    policy='poly',
    warmup='linear',
    warmup_iters=1000,
    warmup_ratio=1e-06,
    power=1.0,
    min_lr=1e-06,
    by_epoch=False)
max_epochs = 80
runner = dict(type='EpochBasedRunner', max_epochs=80)
checkpoint_config = dict(by_epoch=True, interval=4)
evaluation = dict(by_epoch=True, interval=2, metric='mIoU', pre_eval=True)
work_dir = 'weights/dfc2025/segformer_b2_dfc896_kd_e80'
auto_resume = False
find_unused_parameters = True
gpu_ids = range(0, 1)
