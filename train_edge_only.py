#!/usr/bin/env python3
"""
训练纯边缘增强模型 (无傅里叶)

目的:
  1. 验证边缘增强本身的效果
  2. 排除傅里叶干扰
  3. 建立边缘增强的性能基准
  4. 对比标准YOLOv8n

配置:
  - OptimizedGSCNN_edge (边缘提取)
  - EdgeFusion (边缘融合)
  - 标准Detect头 (无傅里叶)
"""
import sys
import os

if os.path.exists('/root/autodl-tmp/ultralytics-main'):
    sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("Pure Edge Enhancement Training (No Fourier)")
print("="*80)
print()
print("Architecture:")
print("  - OptimizedGSCNN_edge (edge extraction)")
print("  - EdgeFusion (edge fusion)")
print("  - Standard Detect head")
print("  - NO Fourier head")
print()
print("Purpose:")
print("  - Verify edge enhancement alone")
print("  - Exclude Fourier interference")
print("  - Establish edge performance baseline")
print()
print("Expected:")
print("  - If edge works: mAP > YOLOv8n baseline")
print("  - Fast convergence: edge modules are OK")
print("  - Slow convergence: edge modules are complex")
print()
print("="*80)
print()

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8n-EdgeOnly.yaml')

# 训练
results = model.train(
    # 数据
    data='datasets/safe.yaml',
    epochs=80,
    batch=8,
    imgsz=640,
    device=0,
    
    # 输出
    name='edge_only',
    project='runs/detect',
    exist_ok=True,
    
    # 学习率
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    
    # 损失权重
    box=7.5,
    cls=0.5,
    dfl=1.5,
    
    # 数据增强 (标准配置)
    mosaic=1.0,
    mixup=0.0,
    translate=0.1,
    scale=0.5,
    degrees=0.0,
    shear=0.0,
    flipud=0.0,
    fliplr=0.5,
    
    # HSV增强
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    
    # 其他
    verbose=True,
    plots=True,
    seed=0,
    val=True,
)

print("\n" + "="*80)
print("Training Complete")
print("="*80)
print()

# 结果分析
try:
    mAP50_95 = results.results_dict.get('metrics/mAP50-95(B)', 0)
    mAP50 = results.results_dict.get('metrics/mAP50(B)', 0)
    recall = results.results_dict.get('metrics/recall(B)', 0)
    precision = results.results_dict.get('metrics/precision(B)', 0)
    
    print("Final Performance:")
    print(f"  mAP50-95: {mAP50_95:.4f}")
    print(f"  mAP50:    {mAP50:.4f}")
    print(f"  Recall:   {recall:.4f}")
    print(f"  Precision: {precision:.4f}")
    print()
    
    print("Comparison with Expected Baselines:")
    print(f"  YOLOv8n standard:      ~0.72 (expected)")
    print(f"  Edge Only:             {mAP50_95:.4f}")
    print()
    
    if mAP50_95 > 0.70:
        print("EXCELLENT! Edge enhancement works!")
        print("  - Edge modules are effective")
        print("  - Can be combined with Fourier safely")
    elif mAP50_95 > 0.60:
        print("GOOD! Edge has positive effect")
        print("  - Edge modules help")
        print("  - Consider combining with Fourier")
    elif mAP50_95 > 0.40:
        print("MODERATE: Edge works but not optimal")
        print("  - Edge modules may need tuning")
    else:
        print("WARNING: Edge convergence slow")
        print("  - Edge modules may be too complex")
        print("  - Consider simplification")
    
except Exception as e:
    print(f"Could not get final metrics: {e}")
    print("Check: runs/detect/edge_only/results.csv")

print()
print("="*80)
print("Results location: runs/detect/edge_only/")
print("="*80)
