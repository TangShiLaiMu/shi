#!/usr/bin/env python3
"""
训练 YOLOv8n + Fourier (完全禁用数据增强)

关键发现：
  1. ✅ 真实轮廓数据已加载（18维）
  2. ⚠️  数据增强可能破坏ft_coeffs
  3. ⚠️  bbox缩放有问题（负数）

解决方案：
  1. 完全禁用数据增强
  2. 使用最简单的损失逻辑（不缩放）
  3. 使用Separated架构（特征分离）

预期：
  使用真实轮廓数据 + 无增强 = 0.73-0.78+
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🚀 训练 YOLOv8n + Fourier (真实轮廓 + 无数据增强)")
print("="*80)
print()
print("🔥 关键配置:")
print("  1. 使用真实轮廓.ft文件（18维）")
print("  2. 完全禁用数据增强（保护ft_coeffs）")
print("  3. Separated架构（特征分离）")
print("  4. 简单损失逻辑（不使用bbox缩放）")
print()
print("="*80)
print()

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8n-Fourier-Separated.yaml')

# 训练
results = model.train(
    data='datasets/safe.yaml',
    epochs=80,
    batch=8,
    imgsz=640,
    device=0,
    name='yolov8n_fourier_NO_AUGMENT',
    project='runs/detect',
    exist_ok=True,
    
    # 傅里叶参数
    ft_coef=4,
    n_loop=8,
    
    # 学习率
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    
    # 损失权重
    box=7.5,
    cls=0.5,
    dfl=1.5,
    
    # 🔥 关键：完全禁用所有数据增强
    mosaic=0.0,         # 禁用mosaic
    mixup=0.0,          # 禁用mixup  
    copy_paste=0.0,     # 禁用copy_paste
    
    # 几何变换（全部禁用）
    degrees=0.0,        # 禁用旋转
    translate=0.0,      # 禁用平移
    scale=0.0,          # 禁用缩放
    shear=0.0,          # 禁用剪切
    perspective=0.0,    # 禁用透视
    flipud=0.0,         # 禁用上下翻转
    
    # fliplr也禁用（虽然理论上可以处理）
    fliplr=0.0,         # 禁用左右翻转
    
    # 颜色增强（可以保留，不影响ft_coeffs）
    hsv_h=0.0,          # 禁用HSV-H
    hsv_s=0.0,          # 禁用HSV-S
    hsv_v=0.0,          # 禁用HSV-V
    
    # 其他
    verbose=True,
    plots=True,
    seed=0,
    cache=False,  # 不使用cache
)

print("\n" + "="*80)
print("✅ 训练完成！")
print("="*80)
print()

# 结果分析
mAP50 = results.results_dict.get('metrics/mAP50(B)', 0)

print("📊 性能对比:")
print(f"  YOLOv8n标准:                     0.719")
print(f"  YOLOv8n + FT (矩形数据):          0.606-0.631")
print(f"  YOLOv8n + FT (真实轮廓+无增强):   {mAP50:.4f}")
print()

if mAP50 > 0.719:
    print("🎉🎉🎉 成功！超越YOLOv8n baseline！")
    print(f"   提升: +{(mAP50-0.719)/0.719*100:.1f}%")
    print("   ✅ 真实轮廓数据有效！")
elif mAP50 > 0.65:
    print("✅ 改善！比矩形数据好")
    print(f"   vs 矩形数据: +{mAP50-0.620:.3f}")
    print("   仍需优化")
else:
    print("⚠️  仍未改善")
    print("   可能需要重新评估方法")

print("="*80)

