#!/usr/bin/env python3
"""
训练 EdgeFourier Lite (简化版)

简化策略:
  - 移除 OptimizedGSCNN_edge (复杂边缘提取)
  - 移除 EdgeFusion (边缘融合)
  - 保留特征分离 (1x1卷积)
  - 回到标准YOLOv8n backbone

目标: 加快收敛，接近纯傅里叶速度
"""
import sys
import os

if os.path.exists('/root/autodl-tmp/ultralytics-main'):
    sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("EdgeFourier Lite Training (Simplified)")
print("="*80)
print()
print("Simplification:")
print("  - Remove OptimizedGSCNN_edge")
print("  - Remove EdgeFusion")
print("  - Keep feature separation (1x1 conv)")
print("  - Standard YOLOv8n backbone")
print()
print("Expected:")
print("  Faster convergence (close to pure Fourier)")
print("  Epoch 30: mAP ~0.30")
print()
print("="*80)
print()

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8n-EdgeFourier-Lite.yaml')

# 训练
results = model.train(
    # 数据
    data='datasets/safe.yaml',
    epochs=80,
    batch=8,
    imgsz=640,
    device=0,
    
    # 输出
    name='edge_fourier_lite',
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
    
    # 数据增强 (平衡策略)
    mosaic=1.0,
    mixup=0.0,
    translate=0.1,
    scale=0.5,
    degrees=0.0,  # 保护傅里叶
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
    
    print("Comparison:")
    print(f"  Results39 (pure Fourier, ft_num=6): 0.391")
    print(f"  EdgeFourier Lite (ft_num=4):        {mAP50_95:.4f}")
    print()
    
    if mAP50_95 > 0.30:
        print("SUCCESS! Fast convergence achieved!")
    elif mAP50_95 > 0.25:
        print("Good! Better than full edge version")
    else:
        print("Needs investigation")
        
except Exception as e:
    print(f"Could not get final metrics: {e}")
    print("Check: runs/detect/edge_fourier_lite/results.csv")

print()
print("="*80)
print("Results: runs/detect/edge_fourier_lite/")
print("="*80)
