CLIP_LEN = 30
CTRGCN_PROJECT = 'third_party/mmaction2/projects/ctrgcn'
MMACTION_PATH = 'third_party/mmaction2'
POSE_LAYOUT = 'coco'
REPO_ROOT = '.'
ann_file_train = './badminton_dataset_coco17_group24/badminton_train.pkl'
ann_file_val = './badminton_dataset_coco17_group24/badminton_val.pkl'
custom_imports = dict(
    allow_failed_imports=False, imports=[
        'models',
    ])
data_root = './badminton_dataset_coco17_group24'
dataset_type = 'PoseDataset'
default_hooks = dict(
    checkpoint=dict(
        interval=5,
        rule='greater',
        save_best='acc/mean1',
        type='CheckpointHook'),
    logger=dict(interval=20, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'))
default_scope = 'mmaction'
env_cfg = dict(
    cudnn_benchmark=False,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
launcher = 'none'
load_from = None
log_level = 'INFO'
model = dict(
    backbone=dict(
        graph_cfg=dict(layout='coco', mode='spatial'),
        in_channels=3,
        num_person=1,
        type='CTRGCN'),
    cls_head=dict(
        average_clips='prob',
        dropout=0.5,
        in_channels=256,
        loss_cls=dict(type='StableFocalLoss', gamma=1.0, class_weight=[0.716709, 0.716660, 0.716660, 0.716665, 4.000000, 0.731492, 0.719092, 0.716660, 0.716660, 0.902471, 0.716660, 0.716660, 0.726322, 0.716660, 0.716660, 0.716660, 0.772088, 0.716660, 0.794944, 0.720373, 0.716660, 0.716660, 0.716660, 0.716660]),
        num_classes=24,
        type='GCNHead'),
    data_preprocessor=dict(mean=None, std=None, type='ActionDataPreprocessor'),
    type='RecognizerGCN')
num_classes = 24
optim_wrapper = dict(
    optimizer=dict(
        lr=0.05, momentum=0.9, nesterov=True, type='SGD', weight_decay=0.0005))
param_scheduler = [
    dict(T_max=80, begin=0, by_epoch=True, end=80, type='CosineAnnealingLR'),
]
randomness = dict(deterministic=False, diff_rank_seed=False, seed=None)
resume = False
test_cfg = dict(type='TestLoop')
test_dataloader = dict(
    batch_size=16,
    dataset=dict(
        ann_file='./badminton_dataset_coco17_group24/badminton_val.pkl',
        pipeline=[
    dict(clip_len=30, num_clips=1, test_mode=True, type='UniformSampleFrames'),
    dict(type='PoseDecode'),
    dict(num_person=1, type='FormatGCNInput'),
    dict(type='PackActionInputs'),
],
        split=None,
        test_mode=True,
        type='PoseDataset'),
    num_workers=2,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
test_evaluator = dict(type='AccMetric')
train_cfg = dict(max_epochs=80, type='EpochBasedTrainLoop', val_interval=5)
train_dataloader = dict(
    batch_size=32,
    dataset=dict(
        ann_file='./badminton_dataset_coco17_group24/badminton_train.pkl',
        pipeline=[
    dict(clip_len=30, num_clips=1, type='UniformSampleFrames'),
    dict(type='PoseDecode'),
    dict(num_person=1, type='FormatGCNInput'),
    dict(type='PackActionInputs'),
],
        split=None,
        type='PoseDataset'),
    num_workers=2,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='DefaultSampler'))
train_pipeline = [
    dict(clip_len=30, num_clips=1, type='UniformSampleFrames'),
    dict(type='PoseDecode'),
    dict(num_person=1, type='FormatGCNInput'),
    dict(type='PackActionInputs'),
]
val_cfg = dict(type='ValLoop')
val_dataloader = dict(
    batch_size=16,
    dataset=dict(
        ann_file='./badminton_dataset_coco17_group24/badminton_val.pkl',
        pipeline=[
    dict(clip_len=30, num_clips=1, test_mode=True, type='UniformSampleFrames'),
    dict(type='PoseDecode'),
    dict(num_person=1, type='FormatGCNInput'),
    dict(type='PackActionInputs'),
],
        split=None,
        test_mode=True,
        type='PoseDataset'),
    num_workers=2,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
val_evaluator = dict(type='AccMetric')
val_pipeline = [
    dict(clip_len=30, num_clips=1, test_mode=True, type='UniformSampleFrames'),
    dict(type='PoseDecode'),
    dict(num_person=1, type='FormatGCNInput'),
    dict(type='PackActionInputs'),
]
visualizer = dict(
    type='ActionVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend'),
    ])
work_dir = './TrainingFileCOCO17/ctrgcn_exp8_cb_focal'
