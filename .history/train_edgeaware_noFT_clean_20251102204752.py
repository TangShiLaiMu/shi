#!/usr/bin/env python3
"""
训练 EdgeAware-NoFT 模型（清理缓存版本）
"""
import sys
import os
import shutil
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

print("=" * 80)
print("🧹 清理缓存...")
print("=" * 80)

# 删除可能的模型缓存
cache_dirs = [
    'runs/detect/edgeaware_noFT',
    '__pycache__',
]

for cache_dir in cache_dirs:
    if os.path.exists(cache_dir):
        try:
            shutil.rmtree(cache_dir)
            print(f"✅ 已删除: {cache_dir}")
        except Exception as e:
            print(f"⚠️  删除失败 {cache_dir}: {e}")

# 清理Python缓存
import ultralytics
if hasattr(ultralytics, '__pycache__'):
    try:
        shutil.rmtree(os.path.join(os.path.dirname(ultralytics.__file__), '__pycache__'))
        print("✅ 已清理ultralytics缓存")
    except:
        pass

print("\n" + "=" * 80)
print("🚀 开始训练 EdgeAware-NoFT")
print("=" * 80)
print()

from ultralytics import YOLO

# 强制重新加载模型（不使用缓存）
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml', task='detect')

print("\n📊 模型摘要:")
print(f"总参数: {sum(p.numel() for p in model.model.parameters()):,}")
print(f"可训练参数: {sum(p.numel() for p in model.model.parameters() if p.requires_grad):,}")

# 检查EdgeFusion的配置
for i, m in enumerate(model.model.model):
    if m.__class__.__name__ == 'EdgeFusion':
        print(f"\n✅ 找到EdgeFusion模块（层{i}）:")
        print(f"   c1 (输入通道): {m.c1}")
        print(f"   edge_ch (边缘通道): {m.edge_ch}")
        print(f"   is_last_fusion: {m.is_last_fusion}")

print("\n" + "=" * 80)
print("开始训练...")
print("=" * 80)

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

# 获取最佳结果
best_metrics = results.results_dict
print(f"\n📊 最终结果:")
print(f"  mAP50(B):    {best_metrics.get('metrics/mAP50(B)', 'N/A'):.4f}")
print(f"  mAP50-95(B): {best_metrics.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
print(f"  Precision:   {best_metrics.get('metrics/precision(B)', 'N/A'):.4f}")
print(f"  Recall:      {best_metrics.get('metrics/recall(B)', 'N/A'):.4f}")

print("\n" + "=" * 80)
print("🔍 对比分析:")
print("=" * 80)
print("YOLOv8n (epoch 5):               mAP50 = 0.358")
print("EdgeAware-Full (epoch 20):       mAP50 = 0.478 (过拟合)")
print(f"EdgeAware-NoFT (epoch 20):       mAP50 = {best_metrics.get('metrics/mAP50(B)', 'N/A'):.3f}")
print("=" * 80)

"""
训练 EdgeAware-NoFT 模型（清理缓存版本）
"""
import sys
import os
import shutil
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

print("=" * 80)
print("🧹 清理缓存...")
print("=" * 80)

# 删除可能的模型缓存
cache_dirs = [
    'runs/detect/edgeaware_noFT',
    '__pycache__',
]

for cache_dir in cache_dirs:
    if os.path.exists(cache_dir):
        try:
            shutil.rmtree(cache_dir)
            print(f"✅ 已删除: {cache_dir}")
        except Exception as e:
            print(f"⚠️  删除失败 {cache_dir}: {e}")

# 清理Python缓存
import ultralytics
if hasattr(ultralytics, '__pycache__'):
    try:
        shutil.rmtree(os.path.join(os.path.dirname(ultralytics.__file__), '__pycache__'))
        print("✅ 已清理ultralytics缓存")
    except:
        pass

print("\n" + "=" * 80)
print("🚀 开始训练 EdgeAware-NoFT")
print("=" * 80)
print()

from ultralytics import YOLO

# 强制重新加载模型（不使用缓存）
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml', task='detect')

print("\n📊 模型摘要:")
print(f"总参数: {sum(p.numel() for p in model.model.parameters()):,}")
print(f"可训练参数: {sum(p.numel() for p in model.model.parameters() if p.requires_grad):,}")

# 检查EdgeFusion的配置
for i, m in enumerate(model.model.model):
    if m.__class__.__name__ == 'EdgeFusion':
        print(f"\n✅ 找到EdgeFusion模块（层{i}）:")
        print(f"   c1 (输入通道): {m.c1}")
        print(f"   edge_ch (边缘通道): {m.edge_ch}")
        print(f"   is_last_fusion: {m.is_last_fusion}")

print("\n" + "=" * 80)
print("开始训练...")
print("=" * 80)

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

# 获取最佳结果
best_metrics = results.results_dict
print(f"\n📊 最终结果:")
print(f"  mAP50(B):    {best_metrics.get('metrics/mAP50(B)', 'N/A'):.4f}")
print(f"  mAP50-95(B): {best_metrics.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
print(f"  Precision:   {best_metrics.get('metrics/precision(B)', 'N/A'):.4f}")
print(f"  Recall:      {best_metrics.get('metrics/recall(B)', 'N/A'):.4f}")

print("\n" + "=" * 80)
print("🔍 对比分析:")
print("=" * 80)
print("YOLOv8n (epoch 5):               mAP50 = 0.358")
print("EdgeAware-Full (epoch 20):       mAP50 = 0.478 (过拟合)")
print(f"EdgeAware-NoFT (epoch 20):       mAP50 = {best_metrics.get('metrics/mAP50(B)', 'N/A'):.3f}")
print("=" * 80)

"""
训练 EdgeAware-NoFT 模型（清理缓存版本）
"""
import sys
import os
import shutil
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

print("=" * 80)
print("🧹 清理缓存...")
print("=" * 80)

# 删除可能的模型缓存
cache_dirs = [
    'runs/detect/edgeaware_noFT',
    '__pycache__',
]

for cache_dir in cache_dirs:
    if os.path.exists(cache_dir):
        try:
            shutil.rmtree(cache_dir)
            print(f"✅ 已删除: {cache_dir}")
        except Exception as e:
            print(f"⚠️  删除失败 {cache_dir}: {e}")

# 清理Python缓存
import ultralytics
if hasattr(ultralytics, '__pycache__'):
    try:
        shutil.rmtree(os.path.join(os.path.dirname(ultralytics.__file__), '__pycache__'))
        print("✅ 已清理ultralytics缓存")
    except:
        pass

print("\n" + "=" * 80)
print("🚀 开始训练 EdgeAware-NoFT")
print("=" * 80)
print()

from ultralytics import YOLO

# 强制重新加载模型（不使用缓存）
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml', task='detect')

print("\n📊 模型摘要:")
print(f"总参数: {sum(p.numel() for p in model.model.parameters()):,}")
print(f"可训练参数: {sum(p.numel() for p in model.model.parameters() if p.requires_grad):,}")

# 检查EdgeFusion的配置
for i, m in enumerate(model.model.model):
    if m.__class__.__name__ == 'EdgeFusion':
        print(f"\n✅ 找到EdgeFusion模块（层{i}）:")
        print(f"   c1 (输入通道): {m.c1}")
        print(f"   edge_ch (边缘通道): {m.edge_ch}")
        print(f"   is_last_fusion: {m.is_last_fusion}")

print("\n" + "=" * 80)
print("开始训练...")
print("=" * 80)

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

# 获取最佳结果
best_metrics = results.results_dict
print(f"\n📊 最终结果:")
print(f"  mAP50(B):    {best_metrics.get('metrics/mAP50(B)', 'N/A'):.4f}")
print(f"  mAP50-95(B): {best_metrics.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
print(f"  Precision:   {best_metrics.get('metrics/precision(B)', 'N/A'):.4f}")
print(f"  Recall:      {best_metrics.get('metrics/recall(B)', 'N/A'):.4f}")

print("\n" + "=" * 80)
print("🔍 对比分析:")
print("=" * 80)
print("YOLOv8n (epoch 5):               mAP50 = 0.358")
print("EdgeAware-Full (epoch 20):       mAP50 = 0.478 (过拟合)")
print(f"EdgeAware-NoFT (epoch 20):       mAP50 = {best_metrics.get('metrics/mAP50(B)', 'N/A'):.3f}")
print("=" * 80)

