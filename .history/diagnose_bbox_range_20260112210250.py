#!/usr/bin/env python3
"""
快速诊断：检查batch['bboxes']是归一化坐标还是像素坐标
这能判断BBox像素转换修复是否引入了bug
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

import torch
from ultralytics.data import build_dataloader
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import LOGGER

print("="*80)
print("🔍 诊断：batch['bboxes']的数值范围")
print("="*80)
print()

# 加载数据
data_yaml = '/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml'
print(f"加载数据: {data_yaml}")

# 使用YOLO的标准方式加载数据
from ultralytics import YOLO
import yaml

# 读取data配置
with open(data_yaml) as f:
    data_dict = yaml.safe_load(f)

print(f"  train路径: {data_dict['train']}")
print(f"  类别数: {data_dict['nc']}")
print()

# 创建一个临时模型来获取dataloader
print("创建临时模型...")
model = YOLO('ultralytics/cfg/models/v8/yolov8n.yaml')
model.model.args = {
    'data': data_yaml,
    'batch': 8,
    'imgsz': 640,
}

# 直接使用trainer的dataloader构建方法
from ultralytics.data.utils import check_det_dataset

# 检查并准备数据集
data_dict = check_det_dataset(data_yaml)
print(f"数据集路径已验证: {data_dict['train']}")

# 创建dataset（使用正确的路径）
dataset = YOLODataset(
    img_path=data_dict['train'],
    imgsz=640,
    batch_size=8,
    augment=False,
    hyp={},
    rect=False,
    cache=False,
    single_cls=False,
    stride=32,
    pad=0.5,
    prefix='train: ',
    data=data_dict,
)

# 创建dataloader
dataloader = build_dataloader(
    dataset,
    batch=8,
    workers=4,
    shuffle=True,
    rank=-1,
)[0]

print("获取第一个batch...")
batch = next(iter(dataloader))

print()
print("="*80)
print("📊 Batch数据分析")
print("="*80)

# 检查bboxes
if 'bboxes' in batch:
    bboxes = batch['bboxes']
    print(f"\nbboxes shape: {bboxes.shape}")
    print(f"bboxes dtype: {bboxes.dtype}")
    print(f"bboxes device: {bboxes.device}")
    print()
    print(f"bboxes范围:")
    print(f"  min: {bboxes.min():.4f}")
    print(f"  max: {bboxes.max():.4f}")
    print(f"  mean: {bboxes.mean():.4f}")
    print()
    
    # 判断类型
    if bboxes.max() <= 1.0:
        print("✅ 判断: bboxes是**归一化坐标** (0-1)")
        print("   → BBox像素转换修复是**正确的**")
    elif bboxes.max() > 10.0:
        print("❌ 判断: bboxes是**像素坐标** (0-640)")
        print("   → BBox像素转换修复是**错误的** (重复转换！)")
    else:
        print("⚠️  判断: 无法确定，需要更多样本")
    
    # 显示几个样本
    print()
    print("前5个bbox样本:")
    for i in range(min(5, len(bboxes))):
        print(f"  {i}: {bboxes[i].tolist()}")

else:
    print("❌ batch中没有'bboxes'键")

# 检查图像尺寸
if 'img' in batch:
    img = batch['img']
    print()
    print(f"\nimg shape: {img.shape}")
    print(f"  batch_size: {img.shape[0]}")
    print(f"  channels: {img.shape[1]}")
    print(f"  height: {img.shape[2]}")
    print(f"  width: {img.shape[3]}")

# 检查batch_idx
if 'batch_idx' in batch:
    batch_idx = batch['batch_idx']
    print(f"\nbatch_idx shape: {batch_idx.shape}")
    print(f"batch_idx唯一值: {batch_idx.unique().tolist()}")

print()
print("="*80)
print("🎯 诊断结论")
print("="*80)

if 'bboxes' in batch:
    if bboxes.max() <= 1.0:
        print("""
✅ BBox像素转换修复是**正确的**！

bboxes是归一化坐标，需要转换为像素坐标才能与傅里叶系数匹配。

问题可能在其他地方：
1. use_gradient_stop=False导致梯度冲突
2. 傅里叶权重设置不当
3. 其他未知bug
""")
    else:
        print("""
❌ BBox像素转换修复是**错误的**！

bboxes已经是像素坐标，再次转换导致数值错误10-100倍！

修复方案：
1. 注释掉 ultralytics/utils/end_to_end_fourier_loss_improved.py 第514-519行
2. 重新训练

这很可能是导致性能从0.612下降到0.460的根本原因！
""")

print("="*80)

