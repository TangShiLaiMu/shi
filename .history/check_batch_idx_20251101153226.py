#!/usr/bin/env python3
"""
检查dataloader输出的batch_idx是否正确
"""
from ultralytics import YOLO
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.utils import RANK
import torch

# 创建数据集和dataloader
model = YOLO('yolov8n.yaml')
model.model.yaml['nc'] = 8

from ultralytics.cfg import get_cfg
from ultralytics.utils import DEFAULT_CFG

args = get_cfg(DEFAULT_CFG)
args.data = '/root/autodl-tmp/ultralytics-main/datasets/safe.yaml'
args.batch = 4
args.imgsz = 640

# 构建数据集
dataset = build_yolo_dataset(args, 'datasets/train_json.txt', batch=args.batch, data=args, mode='train')

# 构建dataloader
dataloader = build_dataloader(dataset, batch=args.batch, workers=2, rank=RANK)

print("="*80)
print("🔍 检查batch_idx")
print("="*80)

# 获取第一个batch
for batch_idx, batch in enumerate(dataloader):
    if batch_idx >= 3:  # 只检查前3个batch
        break
    
    print(f"\n[Batch {batch_idx+1}]")
    print(f"  Image tensor shape: {batch['img'].shape}")
    print(f"  batch_idx tensor: {batch['batch_idx']}")
    print(f"  batch_idx unique values: {batch['batch_idx'].unique().tolist()}")
    print(f"  batch_idx min: {batch['batch_idx'].min().item()}")
    print(f"  batch_idx max: {batch['batch_idx'].max().item()}")
    print(f"  cls tensor shape: {batch['cls'].shape}")
    print(f"  bboxes tensor shape: {batch['bboxes'].shape}")
    
    # 检查是否有归一化的bbox
    if len(batch['bboxes']) > 0:
        print(f"\n  前5个bboxes:")
        for i in range(min(5, len(batch['bboxes']))):
            bbox = batch['bboxes'][i]
            batch_id = batch['batch_idx'][i].item()
            cls = batch['cls'][i].item()
            print(f"    [{i}] batch_idx={batch_id:.0f}, cls={cls:.0f}, bbox=[{bbox[0]:.3f}, {bbox[1]:.3f}, {bbox[2]:.3f}, {bbox[3]:.3f}]")
        
        # 统计每个batch有多少个目标
        print(f"\n  每个batch的目标数量:")
        for j in range(4):
            count = (batch['batch_idx'] == j).sum().item()
            print(f"    Batch {j}: {count} 个目标")
    else:
        print(f"  ⚠️  没有bboxes！")
    
    print("-"*80)

print("\n" + "="*80)
print("💡 关键检查：")
print("  1. batch_idx应该包含0,1,2,3 (batch_size=4)")
print("  2. bbox坐标应该在[0,1]范围（归一化）")
print("  3. 每个batch应该至少有一些目标")
print("="*80)


"""
检查dataloader输出的batch_idx是否正确
"""
from ultralytics import YOLO
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.utils import RANK
import torch

# 创建数据集和dataloader
model = YOLO('yolov8n.yaml')
model.model.yaml['nc'] = 8

from ultralytics.cfg import get_cfg
from ultralytics.utils import DEFAULT_CFG

args = get_cfg(DEFAULT_CFG)
args.data = '/root/autodl-tmp/ultralytics-main/datasets/safe.yaml'
args.batch = 4
args.imgsz = 640

# 构建数据集
dataset = build_yolo_dataset(args, 'datasets/train_json.txt', batch=args.batch, data=args, mode='train')

# 构建dataloader
dataloader = build_dataloader(dataset, batch=args.batch, workers=2, rank=RANK)

print("="*80)
print("🔍 检查batch_idx")
print("="*80)

# 获取第一个batch
for batch_idx, batch in enumerate(dataloader):
    if batch_idx >= 3:  # 只检查前3个batch
        break
    
    print(f"\n[Batch {batch_idx+1}]")
    print(f"  Image tensor shape: {batch['img'].shape}")
    print(f"  batch_idx tensor: {batch['batch_idx']}")
    print(f"  batch_idx unique values: {batch['batch_idx'].unique().tolist()}")
    print(f"  batch_idx min: {batch['batch_idx'].min().item()}")
    print(f"  batch_idx max: {batch['batch_idx'].max().item()}")
    print(f"  cls tensor shape: {batch['cls'].shape}")
    print(f"  bboxes tensor shape: {batch['bboxes'].shape}")
    
    # 检查是否有归一化的bbox
    if len(batch['bboxes']) > 0:
        print(f"\n  前5个bboxes:")
        for i in range(min(5, len(batch['bboxes']))):
            bbox = batch['bboxes'][i]
            batch_id = batch['batch_idx'][i].item()
            cls = batch['cls'][i].item()
            print(f"    [{i}] batch_idx={batch_id:.0f}, cls={cls:.0f}, bbox=[{bbox[0]:.3f}, {bbox[1]:.3f}, {bbox[2]:.3f}, {bbox[3]:.3f}]")
        
        # 统计每个batch有多少个目标
        print(f"\n  每个batch的目标数量:")
        for j in range(4):
            count = (batch['batch_idx'] == j).sum().item()
            print(f"    Batch {j}: {count} 个目标")
    else:
        print(f"  ⚠️  没有bboxes！")
    
    print("-"*80)

print("\n" + "="*80)
print("💡 关键检查：")
print("  1. batch_idx应该包含0,1,2,3 (batch_size=4)")
print("  2. bbox坐标应该在[0,1]范围（归一化）")
print("  3. 每个batch应该至少有一些目标")
print("="*80)

