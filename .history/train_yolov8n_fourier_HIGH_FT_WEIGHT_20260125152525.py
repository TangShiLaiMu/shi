#!/usr/bin/env python3
"""
训练 YOLOv8n + Fourier (高傅里叶损失权重版)

核心修复：
  1. 傅里叶损失权重提升100倍！
     - ft_xy_weight: 0.1 → 10.0
     - ft_coef_weight: 0.004 → 0.4
  2. 完全禁用几何增强（保护ft_coeffs）
  3. 让Fourier损失在总损失中占据足够比重

目标：
  验证傅里叶损失权重是否是性能瓶颈
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🚀 训练 YOLOv8n + Fourier (高傅里叶损失权重版)")
print("="*80)
print()
print("🔥 关键配置:")
print("  1. ⚡ 傅里叶损失权重提升100倍！")
print("      - ft_xy_weight: 0.1 → 10.0")
print("      - ft_coef_weight: 0.004 → 0.4")
print("  2. 完全禁用几何增强（保护ft_coeffs）")
print("  3. 目标：让Fourier损失在总损失中占据至少5-10%")
print()
print("="*80)
print()

# 先修改Filter.py中的权重
import os
filter_path = '/root/autodl-tmp/ultralytics-main/ultralytics/nn/modules/network/Filter.py'
with open(filter_path, 'r', encoding='utf-8') as f:
    content = f.read()

# 替换权重
content = content.replace(
    'self.ft_xy_weight = 0.1',
    'self.ft_xy_weight = 10.0  # 提升100倍'
)
content = content.replace(
    'self.ft_coef_weight = 0.004',
    'self.ft_coef_weight = 0.4  # 提升100倍'
)

with open(filter_path, 'w', encoding='utf-8') as f:
    f.write(content)

print("✅ Filter.py权重已更新:")
print("   - ft_xy_weight = 10.0")
print("   - ft_coef_weight = 0.4")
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
    name='yolov8n_fourier_HIGH_FT_WEIGHT',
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
print("✅ YOLOv8n + Fourier (高傅里叶损失权重版) 训练完成")
print("="*80)
print()

# 结果分析
mAP50 = results.results_dict.get('metrics/mAP50(B)', 0)

print("📊 性能对比:")
print(f"  YOLOv8n标准:                              0.719")
print(f"  YOLOv8n + FT (矩形数据):                   0.606-0.631")
print(f"  YOLOv8n + FT (真实轮廓+低权重):            0.558-0.588")
print(f"  YOLOv8n + FT (真实轮廓+高权重100x):        {mAP50:.4f}")
print()

if mAP50 > 0.719:
    print("🎉🎉🎉 成功！超越YOLOv8n baseline！")
    print(f"   提升: +{(mAP50-0.719)/0.719*100:.1f}%")
    print("   ✅ 高权重有效！傅里叶数据确实有用！")
elif mAP50 > 0.65:
    print("✅ 有改善！")
    print(f"   vs 低权重版: +{mAP50-0.588:.3f}")
    print("   📌 继续调整权重比例")
elif mAP50 > 0.588:
    print("✓ 略有提升")
    print(f"   vs 低权重版: +{mAP50-0.588:.3f}")
else:
    print("⚠️  权重过高可能导致训练不稳定")
    print("   需要更精细的权重调整")

print("="*80)

