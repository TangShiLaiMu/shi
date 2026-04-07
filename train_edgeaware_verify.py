#!/usr/bin/env python3
"""
EdgeAware 验证训练脚本
- 验证修复后的参数是否生效
- 期望 Epoch 1: cls_loss < 10, Recall > 5%
"""

import sys
import os
from pathlib import Path

print("="*80)
print("🔍 EdgeAware 训练验证")
print("="*80)

# 1. 验证导入路径
import ultralytics
print(f"\n📦 Ultralytics 路径: {ultralytics.__file__}")

expected_path = "/root/autodl-tmp/ultralytics-main/ultralytics"
actual_path = str(Path(ultralytics.__file__).parent)

if actual_path != expected_path:
    print(f"⚠️  警告：路径不匹配！")
    print(f"   期望: {expected_path}")
    print(f"   实际: {actual_path}")
else:
    print("   ✅ 路径正确")

# 2. 验证 TaskAlignedAssigner 参数
print("\n🔧 验证 TaskAlignedAssigner 参数...")
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics import YOLO

model = YOLO('yolov8n-edgeaware.yaml')
model.model.to('cpu')

loss_fn = v8DetectionLoss(model.model)

print(f"   topk  = {loss_fn.assigner.topk}  (期望: 10)")
print(f"   alpha = {loss_fn.assigner.alpha} (期望: 0.5)")
print(f"   beta  = {loss_fn.assigner.beta}  (期望: 6.0)")

if loss_fn.assigner.topk != 10:
    print(f"\n❌ 错误：topk={loss_fn.assigner.topk}，应该是10！")
    print("   请运行: bash force_reinstall.sh")
    sys.exit(1)

if loss_fn.assigner.beta != 6.0:
    print(f"\n❌ 错误：beta={loss_fn.assigner.beta}，应该是6.0！")
    print("   请运行: bash force_reinstall.sh")
    sys.exit(1)

print("   ✅ 参数正确！")

# 3. 开始训练
print("\n" + "="*80)
print("🏋️  开始训练（验证模式）")
print("="*80)
print("   - 期望 Epoch 1 cls_loss < 10（不是4223）")
print("   - 期望 Epoch 1 Recall > 5%（不是1.5%）")
print("")

try:
    # 加载模型
    model = YOLO('yolov8n-edgeaware.yaml')
    
    # 训练配置
    results = model.train(
        data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
        epochs=10,
        batch=8,  # EdgeAware 需要较小的 batch
        imgsz=640,
        device=0,
        workers=8,
        project='runs/detect',
        name='edgeaware_verified',
        exist_ok=True,
        pretrained=False,
        
        # 标准超参数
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
    
except Exception as e:
    print(f"\n❌ 训练失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)




