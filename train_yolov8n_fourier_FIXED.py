#!/usr/bin/env python3
"""
训练 YOLOv8n + Fourier (修复BBox缩放bug后)

关键修复：
  ❌ 删除了错误的BBox缩放逻辑
  ✅ 直接计算损失（anchor-free正确做法）
  ✅ use_gradient_stop=False (让FTInfer学习)
  
预期性能：0.75+ (超越YOLOv8n的0.719)
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🚀 训练 YOLOv8n + Fourier (修复BBox缩放bug)")
print("="*80)
print()
print("🔧 关键修复:")
print("  1. ❌ 删除BBox缩放逻辑（YOLOv5-FT的anchor-based遗留）")
print("  2. ✅ 直接计算损失（YOLOv8的anchor-free正确做法）")
print("  3. ✅ use_gradient_stop=False（让FTInfer真正学习）")
print()
print("📊 预期:")
print("  YOLOv8n标准:    0.719")
print("  修复后:        0.75+ (超越baseline)")
print()
print("="*80)
print()

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8n-Fourier-Pure.yaml')

# 训练参数
results = model.train(
    data='datasets/safe.yaml',
    epochs=80,
    batch=8,
    imgsz=640,
    device=0,
    name='yolov8n_fourier_FIXED',
    project='runs/detect',
    exist_ok=True,
    
    # 傅里叶参数
    ft_coef=4,
    n_loop=8,
    ft_xy_weight=0.1,
    ft_coef_weight=0.004,
    
    # 学习率
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    
    # 损失权重
    box=7.5,
    cls=0.5,
    dfl=1.5,
    
    # 数据增强
    mosaic=0.0,
    mixup=0.0,
    translate=0.0,
    scale=0.0,
    degrees=0.0,
    shear=0.0,
    flipud=0.0,
    fliplr=0.5,
    
    # 其他
    verbose=True,
    plots=True,
    seed=0,
)

print("\n" + "="*80)
print("✅ 训练完成！")
print("="*80)
print()

# 结果分析
mAP50 = results.results_dict.get('metrics/mAP50(B)', 0)
mAP50_95 = results.results_dict.get('metrics/mAP50-95(B)', 0)

print("📊 最终结果:")
print(f"  mAP50:     {mAP50:.4f}")
print(f"  mAP50-95:  {mAP50_95:.4f}")
print()

print("📊 性能对比:")
print(f"  YOLOv8n标准:                        0.719")
print(f"  YOLOv8n + FT (BBox缩放bug):          0.630 (-12%)")
print(f"  YOLOv8n + FT (修复后):               {mAP50:.4f}")
print()

if mAP50 > 0.719:
    improvement = (mAP50 - 0.719) / 0.719 * 100
    print(f"🎉🎉🎉 成功！超越YOLOv8n标准 {improvement:.1f}%")
    print()
    print("✅ 证明:")
    print("  1. 傅里叶功能在anchor-free架构上有效")
    print("  2. BBox缩放是错误的（YOLOv5遗留问题）")
    print("  3. 找到了正确的实现方法")
    print()
    print("🚀 下一步:")
    print("  1. 进一步优化损失权重")
    print("  2. 迁移到DualHead架构")
    print("  3. 目标：mAP50 > 0.80")
    
elif mAP50 > 0.650:
    improvement = (mAP50 - 0.630) / 0.630 * 100
    print(f"✅ 改善！比BBox缩放bug版本好 {improvement:.1f}%")
    print()
    print("分析:")
    print("  虽然未超越YOLOv8n标准，但有明显改善")
    print("  可能需要:")
    print("  1. 特征分离（创建独立分支）")
    print("  2. 调整损失权重")
    print("  3. 优化训练策略")
    
else:
    print("⚠️  性能未达预期")
    print()
    print("可能的问题:")
    print("  1. 梯度冲突仍然存在（特征共享导致）")
    print("  2. 傅里叶损失权重不合理")
    print("  3. 需要特征分离设计")
    print()
    print("建议:")
    print("  创建独立特征分支（yolov8n-Fourier-Separated.yaml）")

print("="*80)

