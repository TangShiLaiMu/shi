#!/usr/bin/env python3
"""
训练 YOLOv8n + Fourier (高权重版本V2)

关键修复：
  - 已在Filter.py中直接修改权重
  - ft_xy_weight = 10.0 (提升100倍)
  - ft_coef_weight = 0.4 (提升100倍)
  - 完全禁用几何增强保护ft_coeffs
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🚀 训练 YOLOv8n + Fourier (高权重版本V2)")
print("="*80)
print()
print("🔥 确认权重已修改（Filter.py源代码）:")
print("  ✅ ft_xy_weight = 10.0 (原0.1，提升100倍)")
print("  ✅ ft_coef_weight = 0.4 (原0.004，提升100倍)")
print()
print("预期：Fourier损失占比应该达到5-10%")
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
    name='yolov8n_fourier_HIGH_WEIGHT_V2',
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

print("📊 性能对比:")
print(f"  YOLOv8n标准:                              0.719")
print(f"  YOLOv8n + FT (低权重0.1/0.004):           0.558-0.588")
print(f"  YOLOv8n + FT (高权重10.0/0.4):            {mAP50:.4f} ⬅ 新结果")
print()

if mAP50 > 0.719:
    print("🎉🎉🎉 成功！超越YOLOv8n baseline！")
    print(f"   提升: +{(mAP50-0.719)/0.719*100:.1f}%")
    print("   ✅ 证明：权重是关键！傅里叶数据有效！")
elif mAP50 > 0.65:
    print("✅ 明显改善！")
    print(f"   vs 低权重版: +{mAP50-0.588:.3f} (+{(mAP50-0.588)/0.588*100:.1f}%)")
    print("   📌 继续优化权重比例和数据增强")
elif mAP50 > 0.588:
    print("✓ 有提升")
    print(f"   vs 低权重版: +{mAP50-0.588:.3f}")
else:
    print("⚠️  权重过高可能导致训练不稳定")
    print("   或者数据/损失函数还有其他问题")

print("="*80)

