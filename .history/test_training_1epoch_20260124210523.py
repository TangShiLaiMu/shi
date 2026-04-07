#!/usr/bin/env python3
"""
🔍 测试训练（只1个epoch）- 快速验证所有修复
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🔍 测试训练（1个epoch）- 验证所有修复")
print("="*80)
print()
print("🎯 关键检查点:")
print("  1. 数据是否从.ft文件加载？")
print("  2. Tanh约束是否生效？（预测范围 [-1, 1]）")
print("  3. 目标是否是真实轮廓？（目标范围 [-0.3, 0.3]）")
print("  4. ft_xy_loss 和 ft_coef_loss 是否正常？")
print()
print("="*80)
print()

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8n-Fourier-Separated.yaml')

# 只训练1个epoch，快速验证
results = model.train(
    data='datasets/safe.yaml',
    epochs=1,  # 只训练1个epoch
    batch=8,
    imgsz=640,
    device=0,
    name='test_1epoch',
    project='runs/detect',
    exist_ok=True,
    
    # 学习率
    lr0=0.01,
    lrf=0.01,
    
    # 完全禁用数据增强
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
    
    verbose=True,
    cache=False,
)

print()
print("="*80)
print("✅ 测试完成！")
print("="*80)
print()

print("🔍 检查日志，应该看到:")
print()
print("1️⃣  数据加载阶段:")
print("   ✅ '从.ft文件加载真实轮廓数据'")
print()
print("2️⃣  第一个batch:")
print("   ✅ '预测范围: [-0.999, 0.999]' ← Tanh生效！")
print("   ✅ '目标范围: [-0.256, 0.182]' ← 真实轮廓！")
print()
print("3️⃣  训练指标:")
print("   ft_xy_loss:    0.015-0.025 (正常)")
print("   ft_coef_loss:  0.0005-0.002 (正常)")
print()
print("如果以上都看到了 → 所有修复成功！可以开始完整训练！")
print("="*80)

