#!/usr/bin/env python3
"""
训练 EdgeFourier Minimal

简化策略:
  - 保留 OptimizedGSCNN_edge (边缘提取)
  - 移除 EdgeFusion (边缘融合)
  - 保留特征分离

目标: 保留边缘能力，加速收敛
"""
import sys
import os

if os.path.exists('/root/autodl-tmp/ultralytics-main'):
    sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("EdgeFourier Minimal Training")
print("="*80)
print()
print("Configuration:")
print("  - Keep OptimizedGSCNN_edge (edge extraction)")
print("  - Remove EdgeFusion (edge fusion)")
print("  - Keep feature separation")
print()
print("Expected:")
print("  Moderate convergence speed")
print("  Epoch 30: mAP ~0.27")
print()
print("="*80)
print()

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8n-EdgeFourier-Minimal.yaml')

# 训练
results = model.train(
    data='datasets/safe.yaml',
    epochs=80,
    batch=8,
    imgsz=640,
    device=0,
    name='edge_fourier_minimal',
    project='runs/detect',
    exist_ok=True,
    
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    box=7.5,
    cls=0.5,
    dfl=1.5,
    
    mosaic=1.0,
    mixup=0.0,
    translate=0.1,
    scale=0.5,
    degrees=0.0,
    shear=0.0,
    flipud=0.0,
    fliplr=0.5,
    
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    
    verbose=True,
    plots=True,
    seed=0,
    val=True,
)

print("\n" + "="*80)
print("Training Complete")
print("="*80)
print()

try:
    mAP50_95 = results.results_dict.get('metrics/mAP50-95(B)', 0)
    
    print(f"Final mAP50-95: {mAP50_95:.4f}")
    print()
    print("Comparison:")
    print(f"  EdgeFourier Full:    0.161 (epoch 38)")
    print(f"  EdgeFourier Minimal: {mAP50_95:.4f}")
    print()
    
    if mAP50_95 > 0.25:
        print("Good! Better convergence than full version")
    else:
        print("Still slow, consider Lite version")
        
except Exception as e:
    print(f"Error: {e}")
    print("Check: runs/detect/edge_fourier_minimal/results.csv")

print()
print("="*80)
