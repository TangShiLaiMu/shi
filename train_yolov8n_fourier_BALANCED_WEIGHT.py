#!/usr/bin/env python3
"""
训练 YOLOv8n + Fourier (平衡权重版本)

关键修复：
  - Fourier权重调整为25倍提升（不是100倍）
  - ft_xy_weight = 2.5
  - ft_coef_weight = 0.1
  - 目标：Fourier占比0.3-0.5%，训练稳定

实验证据：
  - 权重0.1/0.004 (results21): mAP50=0.588, Fourier占比0.01% ← 太低
  - 权重10/0.4 (results22):    mAP50=0.551-0.582, Fourier占比1.5% ← 太高，不稳定
  - 权重2.5/0.1 (本次):        目标mAP50=0.60-0.62+, Fourier占比0.3-0.5% ← 平衡
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🚀 训练 YOLOv8n + Fourier (平衡权重版本)")
print("="*80)
print()
print("🔥 优化后的权重配置（Filter.py源代码）:")
print("  ✅ ft_xy_weight = 2.5 (提升25倍，vs 原0.1)")
print("  ✅ ft_coef_weight = 0.1 (提升25倍，vs 原0.004)")
print()
print("🎯 设计理由:")
print("  - results21 (0.1/0.004): Fourier占0.01%，权重太低")
print("  - results22 (10/0.4):    Fourier占1.5%，权重太高，不稳定")
print("  - 本次 (2.5/0.1):        目标Fourier占0.3-0.5%，平衡！")
print()
print("预期效果:")
print("  ✅ 训练更稳定（波动<±2%）")
print("  ✅ mAP50 = 0.60-0.62+")
print("  ✅ Fourier损失有效学习")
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
    name='yolov8n_fourier_BALANCED_WEIGHT',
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
    
    # ❌ 完全禁用所有几何变换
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
    
    # ✅ 保留颜色增强
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    
    # 其他
    verbose=True,
    plots=True,
    seed=0,
    cache=False,
)

print("\n" + "="*80)
print("✅ 训练完成")
print("="*80)
print()

# 结果分析
mAP50 = results.results_dict.get('metrics/mAP50(B)', 0)

print("📊 三次实验对比:")
print(f"  results21 (权重0.1/0.004):     mAP50 = 0.588  (稳定，但权重太低)")
print(f"  results22 (权重10/0.4):        mAP50 = 0.551-0.582  (不稳定)")
print(f"  results23 (权重2.5/0.1):       mAP50 = {mAP50:.4f}  ⬅ 新结果")
print()

if mAP50 > 0.62:
    print("🎉🎉🎉 突破！")
    print(f"   vs results21: +{mAP50-0.588:.3f} (+{(mAP50-0.588)/0.588*100:.1f}%)")
    print("   ✅ 平衡权重有效！")
    print("   📌 下一步：启用数据增强，目标0.70+")
elif mAP50 > 0.588:
    print("✅ 改善！")
    print(f"   vs results21: +{mAP50-0.588:.3f}")
    print(f"   vs results22最高: {mAP50-0.582:.3f}")
    if abs(mAP50 - 0.60) < 0.02:
        print("   ✅ 达到目标范围（0.60-0.62），权重平衡合适！")
    else:
        print("   📌 可能需要微调权重")
else:
    print("⚠️  未改善")
    print("   可能需要重新评估方法")

print("="*80)





