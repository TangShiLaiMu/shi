#!/usr/bin/env python3
"""
完整的Bbox诊断脚本：
1. 检查原始标注文件中的bbox分布
2. 检查数据加载后的bbox
3. 检查预处理后的bbox
"""

import numpy as np
from pathlib import Path
import yaml
import torch
from collections import defaultdict

print("=" * 80)
print("📊 完整Bbox诊断")
print("=" * 80)

# ==================== 阶段1：检查原始标注文件 ====================
print("\n【阶段1】检查原始.txt标注文件")
print("-" * 80)

label_dir = Path('/root/autodl-tmp/calibration_dataset/train/labels')
label_files = list(label_dir.glob('*.txt'))

bbox_widths = []
bbox_heights = []
bbox_areas = []
bbox_centers_x = []
bbox_centers_y = []
invalid_bboxes = []
class_distribution = defaultdict(int)

print(f"正在扫描 {len(label_files)} 个标注文件...")

for i, label_file in enumerate(label_files[:500]):  # 只检查前500个
    try:
        with open(label_file, 'r') as f:
            lines = f.readlines()
            
        for line_idx, line in enumerate(lines):
            parts = line.strip().split()
            if len(parts) < 5:
                continue
                
            cls_id = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])
            
            class_distribution[cls_id] += 1
            
            # 检查bbox有效性
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                invalid_bboxes.append({
                    'file': label_file.name,
                    'line': line_idx,
                    'bbox': (cx, cy, w, h)
                })
            
            bbox_widths.append(w)
            bbox_heights.append(h)
            bbox_areas.append(w * h)
            bbox_centers_x.append(cx)
            bbox_centers_y.append(cy)
            
    except Exception as e:
        print(f"⚠️  读取失败: {label_file.name} - {e}")

print(f"\n✅ 扫描完成：{len(bbox_widths)} 个bbox")
print(f"\n类别分布：")
for cls_id, count in sorted(class_distribution.items()):
    print(f"  类别{cls_id}: {count}个")

if invalid_bboxes:
    print(f"\n⚠️  发现 {len(invalid_bboxes)} 个无效bbox（超出[0,1]范围）：")
    for inv in invalid_bboxes[:10]:
        print(f"  {inv['file']} L{inv['line']}: {inv['bbox']}")
else:
    print(f"\n✅ 所有bbox都在有效范围内")

# 统计bbox大小分布
bbox_widths = np.array(bbox_widths)
bbox_heights = np.array(bbox_heights)
bbox_areas = np.array(bbox_areas)

print(f"\n【Bbox宽度分布】")
print(f"  均值: {bbox_widths.mean():.4f}")
print(f"  中位数: {np.median(bbox_widths):.4f}")
print(f"  最小: {bbox_widths.min():.4f}")
print(f"  最大: {bbox_widths.max():.4f}")
print(f"  <0.05 (极小): {(bbox_widths < 0.05).sum()} ({(bbox_widths < 0.05).sum()/len(bbox_widths)*100:.1f}%)")
print(f"  <0.10 (小): {(bbox_widths < 0.10).sum()} ({(bbox_widths < 0.10).sum()/len(bbox_widths)*100:.1f}%)")

print(f"\n【Bbox高度分布】")
print(f"  均值: {bbox_heights.mean():.4f}")
print(f"  中位数: {np.median(bbox_heights):.4f}")
print(f"  最小: {bbox_heights.min():.4f}")
print(f"  最大: {bbox_heights.max():.4f}")
print(f"  <0.05 (极小): {(bbox_heights < 0.05).sum()} ({(bbox_heights < 0.05).sum()/len(bbox_heights)*100:.1f}%)")
print(f"  <0.10 (小): {(bbox_heights < 0.10).sum()} ({(bbox_heights < 0.10).sum()/len(bbox_heights)*100:.1f}%)")

print(f"\n【Bbox面积分布】")
print(f"  均值: {bbox_areas.mean():.6f}")
print(f"  中位数: {np.median(bbox_areas):.6f}")
print(f"  最小: {bbox_areas.min():.6f}")
print(f"  最大: {bbox_areas.max():.6f}")
print(f"  <0.0025 (极小): {(bbox_areas < 0.0025).sum()} ({(bbox_areas < 0.0025).sum()/len(bbox_areas)*100:.1f}%)")
print(f"  <0.01 (小): {(bbox_areas < 0.01).sum()} ({(bbox_areas < 0.01).sum()/len(bbox_areas)*100:.1f}%)")

# ==================== 阶段2：检查数据加载后的batch ====================
print("\n" + "=" * 80)
print("【阶段2】检查数据加载后的batch")
print("-" * 80)

from ultralytics.data import build_yolo_dataset, build_dataloader
from ultralytics.utils import DEFAULT_CFG
from types import SimpleNamespace

# 读取数据集配置
with open('/root/autodl-tmp/ultralytics-main/datasets/safe.yaml', 'r', encoding='utf-8') as f:
    data_cfg = yaml.safe_load(f)

# 构造超参数
args = SimpleNamespace(
    task='detect',
    mode='train',
    model=None,
    data=data_cfg,
    imgsz=640,
    batch=4,
    workers=0,  # 单进程便于调试
    cache=False,
    rect=False,
    mosaic=0.0,
    mixup=0.0,
    copy_paste=0.0,
    degrees=0.0,
    translate=0.0,
    scale=0.0,
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.0,
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.0,
    augment=False,
    fraction=1.0,
    close_mosaic=0,
    overlap_mask=True,
    mask_ratio=4,
    dropout=0.0,
    val=True,
    split='train',
    save_json=False,
    save_hybrid=False,
    conf=None,
    iou=0.7,
    max_det=300,
    half=False,
    dnn=False,
    plots=False,
    device='0',
)

# 构造训练集
dataset = build_yolo_dataset(args, '/root/autodl-tmp/calibration_dataset/train/images', batch_size=4, data=data_cfg, mode='train', stride=32)
print(f"✅ 数据集加载成功：{len(dataset)} 张图片")

# 构造dataloader
loader = build_dataloader(dataset, batch=4, workers=0, shuffle=False, rank=-1)
print(f"✅ Dataloader创建成功")

# 检查第一个batch
print(f"\n正在获取第一个batch...")
batch = next(iter(loader))

print(f"\n【Batch信息】")
print(f"  图片shape: {batch['img'].shape}")
print(f"  Batch_idx shape: {batch['batch_idx'].shape}")
print(f"  Cls shape: {batch['cls'].shape}")
print(f"  Bboxes shape: {batch['bboxes'].shape}")

# 统计每张图片的目标数
for img_idx in range(4):
    mask = batch['batch_idx'] == img_idx
    n_objs = mask.sum().item()
    print(f"  图片{img_idx}: {n_objs}个目标")
    
    if n_objs > 0:
        bboxes_in_img = batch['bboxes'][mask]
        print(f"    Bbox范围: x=[{bboxes_in_img[:, 0].min():.4f}, {bboxes_in_img[:, 0].max():.4f}], "
              f"y=[{bboxes_in_img[:, 1].min():.4f}, {bboxes_in_img[:, 1].max():.4f}], "
              f"w=[{bboxes_in_img[:, 2].min():.4f}, {bboxes_in_img[:, 2].max():.4f}], "
              f"h=[{bboxes_in_img[:, 3].min():.4f}, {bboxes_in_img[:, 3].max():.4f}]")
        
        # 检查是否有异常bbox
        if (bboxes_in_img < 0).any() or (bboxes_in_img > 1).any():
            print(f"    ⚠️  发现超出[0,1]范围的bbox！")
        if (bboxes_in_img[:, 2:4] == 0).any():
            print(f"    ⚠️  发现宽度或高度为0的bbox！")

# ==================== 阶段3：检查预处理后的bbox ====================
print("\n" + "=" * 80)
print("【阶段3】检查预处理后的bbox（用于loss计算）")
print("-" * 80)

from ultralytics.utils.tal import make_anchors

# 模拟预处理（参考v8DetectionLoss）
batch_size = batch['img'].shape[0]
imgsz = torch.tensor([640, 640], device='cuda')
dtype = torch.float32

# 将数据移到GPU
gt_labels = batch['cls'].to('cuda', dtype=dtype)
gt_bboxes = batch['bboxes'].to('cuda', dtype=dtype)
batch_idx = batch['batch_idx'].to('cuda')

print(f"\n【GPU上的GT数据】")
print(f"  gt_labels shape: {gt_labels.shape}, 范围: [{gt_labels.min():.0f}, {gt_labels.max():.0f}]")
print(f"  gt_bboxes shape: {gt_bboxes.shape}")
print(f"  batch_idx shape: {batch_idx.shape}")

# 检查每个batch的目标
for b in range(batch_size):
    mask = batch_idx == b
    n_objs = mask.sum().item()
    print(f"\n  Batch {b}: {n_objs}个目标")
    
    if n_objs > 0:
        bboxes_b = gt_bboxes[mask]
        labels_b = gt_labels[mask]
        
        print(f"    类别: {labels_b.cpu().numpy()}")
        print(f"    Bbox前3个:")
        for i in range(min(3, n_objs)):
            bbox = bboxes_b[i].cpu().numpy()
            print(f"      [{i}] cx={bbox[0]:.4f}, cy={bbox[1]:.4f}, w={bbox[2]:.4f}, h={bbox[3]:.4f}")
        
        # 检查bbox有效性
        if (bboxes_b[:, 2:4] <= 0).any():
            print(f"    ⚠️  发现宽度或高度<=0的bbox！")
        if (bboxes_b < 0).any() or (bboxes_b > 1).any():
            print(f"    ⚠️  发现超出[0,1]范围的bbox！")

# 缩放到像素坐标
gt_bboxes_scaled = gt_bboxes * imgsz[[0, 1, 0, 1]]

print(f"\n【缩放到像素坐标后】")
for b in range(batch_size):
    mask = batch_idx == b
    n_objs = mask.sum().item()
    
    if n_objs > 0:
        bboxes_b = gt_bboxes_scaled[mask]
        print(f"  Batch {b} (前3个bbox像素坐标):")
        for i in range(min(3, n_objs)):
            bbox = bboxes_b[i].cpu().numpy()
            print(f"    [{i}] cx={bbox[0]:.1f}, cy={bbox[1]:.1f}, w={bbox[2]:.1f}, h={bbox[3]:.1f}")

print("\n" + "=" * 80)
print("✅ 诊断完成")
print("=" * 80)

