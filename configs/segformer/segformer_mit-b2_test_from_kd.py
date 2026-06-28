_base_ = [
    '../_base_/models/segformer_mit-b0.py',
    '../_base_/datasets/dfc25_track1_sar_pl.py',
    '../_base_/default_runtime.py',
]

crop_size = (896, 896)

# 改成和对方训练时一致的 3 通道预处理
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255
)

model = dict(
    data_preprocessor=data_preprocessor,
    backbone=dict(
        init_cfg=None,
        in_channels=3,
        embed_dims=64,
        num_heads=[1, 2, 5, 8],
        num_layers=[3, 4, 6, 3],
    ),
    decode_head=dict(
        num_classes=8,
        in_channels=[64, 128, 320, 512],
    ),
    test_cfg=dict(
        mode='slide',
        crop_size=(896, 896),
        stride=(512, 512),
    )
)

# 关键：确保测试时图像是按 3 通道读入
test_pipeline = [
    dict(type='LoadImageFromFile', color_type='color'),
    dict(type='Resize', scale=(3584, 896), keep_ratio=True),
    dict(type='LoadAnnotations', reduce_zero_label=True),  # 有 gt 时保留；纯提交可去掉
    dict(type='PackSegInputs')
]

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    dataset=dict(
        pipeline=test_pipeline
    )
)

test_dataloader = val_dataloader

# 可选：如果你想在 config 里直接写权重路径
load_from = "/hdd1/zyh/Cursor_IGRSS/mmsegmentation/epoch_80.pth"

# ---------- 只做测试：把训练相关配置全部关掉 ----------
train_dataloader = None
train_cfg = None
optim_wrapper = None
param_scheduler = None

# ---------- 顶层 runner 的测试循环 ----------
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')