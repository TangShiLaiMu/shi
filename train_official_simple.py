#!/usr/bin/env python3
"""
官方 YOLOv8 简化训练脚本（跳过 AMP 检查）
"""
import sys
import os

# 使用官方代码
official_path = '/root/autodl-tmp/ultralytics-main/ultralytics-official'
if official_path not in sys.path:
    sys.path.insert(0, official_path)

print("="*80)
print("🚀 官方 YOLOv8n 基线训练（简化版）")
print("="*80)

from ultralytics import YOLO
import torch

# 验证使用的是官方版本
import ultralytics
print(f"\n📦 Using: {ultralytics.__file__}")

# 检查数据集文件
data_yaml = '/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml'
print(f"📁 Data: {data_yaml}")

if not os.path.exists(data_yaml):
    print(f"❌ 数据集配置文件不存在: {data_yaml}")
    sys.exit(1)

# 创建模型
print("\n🔧 Loading model...")
model = YOLO('yolov8n.yaml')

print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"   Device: {next(model.parameters()).device}")

# 训练配置（禁用 AMP 避免检查卡住）
print("\n🏋️  Starting training...")
print("   - Epochs: 10")
print("   - Batch: 16")
print("   - AMP: False (避免检查卡住)")
print("   - Workers: 4 (降低资源占用)")
print("")

try:
    results = model.train(
        data=data_yaml,
        epochs=10,
        batch=16,
        imgsz=640,
        device=0,
        workers=4,  # 降低 workers 避免数据加载问题
        project='runs/detect',
        name='official_baseline',
        exist_ok=True,
        pretrained=False,
        
        # 关键：禁用 AMP
        amp=False,
        
        # 简化配置
        cache=False,
        plots=True,
        verbose=True,
        
        # 官方默认参数
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        box=7.5,
        cls=0.5,
        dfl=1.5,
    )
    
    print("\n" + "="*80)
    print("✅ 训练完成！")
    print("="*80)
    print(f"\n查看结果: runs/detect/official_baseline")
    
except Exception as e:
    print(f"\n❌ 训练失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)





