#!/usr/bin/env python3
"""
训练 YOLOv8n + Fourier (特征分离版) - Results29配置

实验证据：
  Pure架构（特征共享）:
    - results13 (低权重): 0.620 (-13.8%)
    - results15 (高权重): 0.606 (-15.7%)
    → 梯度冲突，无论权重大小都失败 ❌
  
  EdgeGuided（特征分离）:
    - 无FT: 0.513
    - 有FT: 0.612 (+19%)
    → 特征分离让傅里叶有效 ✅

Results29配置：
  - 傅里叶权重: ft_xy=25.0, ft_coef=1.0 (占比16.6%)
  - 训练轮数: 100 epochs
  - 数据增强: Mosaic=1.0, Mixup=0.0, Scale=0.5, Degrees=0.0
  - 目标: 复现results29基线性能
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🚀 训练 YOLOv8n + Fourier (特征分离版) - 最终方案")
print("="*80)
print()
print("📊 实验证据:")
print("  Pure (特征共享, 低权重): 0.620 (-14%)")
print("  Pure (特征共享, 高权重): 0.606 (-16%)")
print("  → 梯度冲突，失败 ❌")
print()
print("  EdgeGuided (特征分离): +19% ✅")
print()
print("💡 解决方案:")
print("  特征分离 = 轻量级1x1卷积（+2%开销）")
print("  Detect:  [15, 18, 21] (原始特征)")
print("  FTInfer: [22, 23, 24] (1x1变换特征)")
print()
print("📊 预期:")
print("  YOLOv8n baseline: 0.719")
print("  + 傅里叶(+19%):   0.75-0.80+")
print()
print("="*80)
print()

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8n-Fourier-Separated.yaml')

# 训练
results = model.train(
    data='datasets/safe.yaml',
    epochs=100,  # 🔧 results29配置：100 epochs
    batch=8,
    imgsz=640,
    device=0,
    name='yolov8n_fourier_SEPARATED_v2',
    project='runs/detect',
    exist_ok=True,
    
    # 傅里叶参数
    ft_coef=4,
    n_loop=8,
    
    # 标准参数
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    box=7.5,
    cls=0.5,
    dfl=1.5,
    
    # 🔧 results29数据增强配置
    mosaic=1.0,        # 启用Mosaic增强
    mixup=0.0,         # 禁用Mixup (results29配置)
    translate=0.1,     # 平移增强
    scale=0.5,         # 尺度变化 (results29配置：更大缩放)
    degrees=0.0,       # 禁用旋转 (results29配置：ft_coeffs旋转问题)
    shear=0.0,
    flipud=0.0,
    fliplr=0.5,
    
    # HSV颜色增强（不影响ft_coeffs）
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    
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

print("📊 性能对比:")
print(f"  YOLOv8n标准:                    0.719 (results11)")
print(f"  EdgeGuided (特征分离):          0.612 (results3, +19% vs 0.513)")
print(f"  YOLOv8n + FT (Pure, 特征共享):   0.606 (results15)")
print(f"  YOLOv8n + FT (Separated):       {mAP50:.4f} (results16)")
print()

baseline = 0.719
if mAP50 > baseline:
    improvement = (mAP50 - baseline) / baseline * 100
    print("="*80)
    print(f"🎉🎉🎉 巨大成功！超越YOLOv8n baseline")
    print("="*80)
    print(f"  绝对提升: +{mAP50 - baseline:.3f}")
    print(f"  相对提升: +{improvement:.1f}%")
    print()
    print("  ✅ 特征分离解决了梯度冲突！")
    print("  ✅ 傅里叶功能在标准架构上有效！")
    print("  ✅ 找到了正确的优化方向！")
    print()
    print("  🚀 下一步：迁移到DualHead架构，优化到0.85+")
    print("="*80)
elif mAP50 > 0.606:
    print("="*80)
    print(f"✅ 改善！比Pure架构好")
    print("="*80)
    print(f"  vs Pure (0.606): +{mAP50 - 0.606:.3f}")
    print(f"  vs YOLOv8n (0.719): {mAP50 - 0.719:.3f}")
    print()
    print("  特征分离有帮助，但仍需优化")
else:
    print("="*80)
    print("⚠️  仍未改善")
    print("="*80)
    print("  可能需要进一步调整权重或架构")

print()

