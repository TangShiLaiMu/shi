#!/usr/bin/env python3
"""
清除缓存并训练EdgeAware-NoFT
"""
import sys
import os
import shutil
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

print("=" * 80)
print("🧹 清除缓存")
print("=" * 80)

# 清除labels缓存
cache_files = [
    '/root/autodl-tmp/calibration_dataset/train/labels.cache',
    '/root/autodl-tmp/calibration_dataset/valid/labels.cache',
]

for cache_file in cache_files:
    if os.path.exists(cache_file):
        os.remove(cache_file)
        print(f"✅ 已删除: {cache_file}")
    else:
        print(f"⏭️  不存在: {cache_file}")

# 清除runs目录（如果存在）
runs_dir = 'runs/detect/edgeaware_noFT'
if os.path.exists(runs_dir):
    shutil.rmtree(runs_dir)
    print(f"✅ 已删除: {runs_dir}")

print("\n" + "=" * 80)
print("🚀 开始训练 EdgeAware-NoFT")
print("=" * 80)
print()

from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml')

print("📊 模型配置:")
print(f"  保留: OptimizedGSCNN_edge (边缘提取, 输出128通道)")
print(f"  保留: EdgeFusion (边缘融合, edge_ch=128)")
print(f"  移除: FourierFittingLayer")
print(f"  移除: FTInfer头")
print()

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=20,
    batch=4,
    imgsz=640,
    device=0,
    project='runs/detect',
    name='edgeaware_noFT',
    exist_ok=True,
    
    # 标准训练参数
    lr0=0.01,
    lrf=0.01,
    warmup_epochs=3.0,
    momentum=0.937,
    weight_decay=0.0005,
    
    # 保守数据增强
    mosaic=0.0,
    mixup=0.0,
    fliplr=0.5,
    
    # 其他参数
    patience=50,
    save=True,
    plots=True,
    verbose=True,
)

print("\n" + "=" * 80)
print("✅ EdgeAware-NoFT 训练完成！")
print("=" * 80)

best_metrics = results.results_dict
print(f"\n📊 最终结果:")
print(f"  mAP50(B):    {best_metrics.get('metrics/mAP50(B)', 'N/A'):.4f}")
print(f"  mAP50-95(B): {best_metrics.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
print(f"  Precision:   {best_metrics.get('metrics/precision(B)', 'N/A'):.4f}")
print(f"  Recall:      {best_metrics.get('metrics/recall(B)', 'N/A'):.4f}")

print("\n" + "=" * 80)
print("🔍 对比分析:")
print("=" * 80)
print("YOLOv8n (epoch 5):         mAP50 = 0.358")
print("EdgeAware-Full (epoch 20): mAP50 = 0.478 (过拟合)")
print(f"EdgeAware-NoFT (epoch 20): mAP50 = {best_metrics.get('metrics/mAP50(B)', 'N/A'):.3f}")
print("=" * 80)

"""
清除缓存并训练EdgeAware-NoFT
"""
import sys
import os
import shutil
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

print("=" * 80)
print("🧹 清除缓存")
print("=" * 80)

# 清除labels缓存
cache_files = [
    '/root/autodl-tmp/calibration_dataset/train/labels.cache',
    '/root/autodl-tmp/calibration_dataset/valid/labels.cache',
]

for cache_file in cache_files:
    if os.path.exists(cache_file):
        os.remove(cache_file)
        print(f"✅ 已删除: {cache_file}")
    else:
        print(f"⏭️  不存在: {cache_file}")

# 清除runs目录（如果存在）
runs_dir = 'runs/detect/edgeaware_noFT'
if os.path.exists(runs_dir):
    shutil.rmtree(runs_dir)
    print(f"✅ 已删除: {runs_dir}")

print("\n" + "=" * 80)
print("🚀 开始训练 EdgeAware-NoFT")
print("=" * 80)
print()

from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml')

print("📊 模型配置:")
print(f"  保留: OptimizedGSCNN_edge (边缘提取, 输出128通道)")
print(f"  保留: EdgeFusion (边缘融合, edge_ch=128)")
print(f"  移除: FourierFittingLayer")
print(f"  移除: FTInfer头")
print()

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=20,
    batch=4,
    imgsz=640,
    device=0,
    project='runs/detect',
    name='edgeaware_noFT',
    exist_ok=True,
    
    # 标准训练参数
    lr0=0.01,
    lrf=0.01,
    warmup_epochs=3.0,
    momentum=0.937,
    weight_decay=0.0005,
    
    # 保守数据增强
    mosaic=0.0,
    mixup=0.0,
    fliplr=0.5,
    
    # 其他参数
    patience=50,
    save=True,
    plots=True,
    verbose=True,
)

print("\n" + "=" * 80)
print("✅ EdgeAware-NoFT 训练完成！")
print("=" * 80)

best_metrics = results.results_dict
print(f"\n📊 最终结果:")
print(f"  mAP50(B):    {best_metrics.get('metrics/mAP50(B)', 'N/A'):.4f}")
print(f"  mAP50-95(B): {best_metrics.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
print(f"  Precision:   {best_metrics.get('metrics/precision(B)', 'N/A'):.4f}")
print(f"  Recall:      {best_metrics.get('metrics/recall(B)', 'N/A'):.4f}")

print("\n" + "=" * 80)
print("🔍 对比分析:")
print("=" * 80)
print("YOLOv8n (epoch 5):         mAP50 = 0.358")
print("EdgeAware-Full (epoch 20): mAP50 = 0.478 (过拟合)")
print(f"EdgeAware-NoFT (epoch 20): mAP50 = {best_metrics.get('metrics/mAP50(B)', 'N/A'):.3f}")
print("=" * 80)

"""
清除缓存并训练EdgeAware-NoFT
"""
import sys
import os
import shutil
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

print("=" * 80)
print("🧹 清除缓存")
print("=" * 80)

# 清除labels缓存
cache_files = [
    '/root/autodl-tmp/calibration_dataset/train/labels.cache',
    '/root/autodl-tmp/calibration_dataset/valid/labels.cache',
]

for cache_file in cache_files:
    if os.path.exists(cache_file):
        os.remove(cache_file)
        print(f"✅ 已删除: {cache_file}")
    else:
        print(f"⏭️  不存在: {cache_file}")

# 清除runs目录（如果存在）
runs_dir = 'runs/detect/edgeaware_noFT'
if os.path.exists(runs_dir):
    shutil.rmtree(runs_dir)
    print(f"✅ 已删除: {runs_dir}")

print("\n" + "=" * 80)
print("🚀 开始训练 EdgeAware-NoFT")
print("=" * 80)
print()

from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml')

print("📊 模型配置:")
print(f"  保留: OptimizedGSCNN_edge (边缘提取, 输出128通道)")
print(f"  保留: EdgeFusion (边缘融合, edge_ch=128)")
print(f"  移除: FourierFittingLayer")
print(f"  移除: FTInfer头")
print()

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=20,
    batch=4,
    imgsz=640,
    device=0,
    project='runs/detect',
    name='edgeaware_noFT',
    exist_ok=True,
    
    # 标准训练参数
    lr0=0.01,
    lrf=0.01,
    warmup_epochs=3.0,
    momentum=0.937,
    weight_decay=0.0005,
    
    # 保守数据增强
    mosaic=0.0,
    mixup=0.0,
    fliplr=0.5,
    
    # 其他参数
    patience=50,
    save=True,
    plots=True,
    verbose=True,
)

print("\n" + "=" * 80)
print("✅ EdgeAware-NoFT 训练完成！")
print("=" * 80)

best_metrics = results.results_dict
print(f"\n📊 最终结果:")
print(f"  mAP50(B):    {best_metrics.get('metrics/mAP50(B)', 'N/A'):.4f}")
print(f"  mAP50-95(B): {best_metrics.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
print(f"  Precision:   {best_metrics.get('metrics/precision(B)', 'N/A'):.4f}")
print(f"  Recall:      {best_metrics.get('metrics/recall(B)', 'N/A'):.4f}")

print("\n" + "=" * 80)
print("🔍 对比分析:")
print("=" * 80)
print("YOLOv8n (epoch 5):         mAP50 = 0.358")
print("EdgeAware-Full (epoch 20): mAP50 = 0.478 (过拟合)")
print(f"EdgeAware-NoFT (epoch 20): mAP50 = {best_metrics.get('metrics/mAP50(B)', 'N/A'):.3f}")
print("=" * 80)

