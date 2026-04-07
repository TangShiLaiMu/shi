#!/usr/bin/env python3
"""
训练 YOLOv8n + Fourier (更高权重)

问题诊断：
  results13: 傅里叶损失太小（只占0.05%），几乎没有影响
  
解决方案：
  大幅增加傅里叶损失权重（10倍）：
  - ft_xy_weight: 0.1 → 1.0
  - ft_coef_weight: 0.004 → 0.04
  
预期：
  傅里叶损失占比: 0.05% → 0.5-1.0%
  性能: 0.631 → 0.70-0.75+
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🚀 训练 YOLOv8n + Fourier (更高权重)")
print("="*80)
print()
print("🔍 问题分析:")
print("  results13: mAP50 = 0.631 (-12% vs YOLOv8n)")
print("  原因: 傅里叶损失太小（只占0.05%）")
print()
print("💡 解决方案:")
print("  大幅增加傅里叶损失权重（10倍）")
print("  - ft_xy_weight: 0.1 → 1.0")
print("  - ft_coef_weight: 0.004 → 0.04")
print()
print("📊 预期:")
print("  傅里叶占比: 0.05% → 0.5-1.0%")
print("  mAP50: 0.631 → 0.70-0.75+")
print()
print("="*80)
print()

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8n-Fourier-Pure.yaml')

# 训练
results = model.train(
    data='datasets/safe.yaml',
    epochs=80,
    batch=8,
    imgsz=640,
    device=0,
    name='yolov8n_fourier_HIGHER_WEIGHT',
    project='runs/detect',
    exist_ok=True,
    
    # 傅里叶参数（权重已在Filter.py中修改）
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
    mosaic=0.0,
    mixup=0.0,
    translate=0.0,
    scale=0.0,
    degrees=0.0,
    shear=0.0,
    flipud=0.0,
    fliplr=0.5,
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
print(f"  YOLOv8n标准:                0.719")
print(f"  YOLOv8n + FT (权重低, 0.1/0.004): 0.631 (results13)")
print(f"  YOLOv8n + FT (权重高, 1.0/0.04):  {mAP50:.4f} (results14)")
print()

if mAP50 > 0.719:
    print(f"🎉 成功！超越YOLOv8n baseline")
elif mAP50 > 0.631:
    print(f"✅ 改善！比低权重版本好")
    print(f"   → 可能需要进一步调整权重或特征分离")
else:
    print(f"⚠️  仍未改善")
    print(f"   → 建议创建特征分离版本")

print("="*80)

