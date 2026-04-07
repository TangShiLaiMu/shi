#!/usr/bin/env python3
"""
使用纯净YOLOv8-main代码测试数据集
完全没有任何修改
"""

from ultralytics import YOLO

print("=" * 80)
print("🧪 使用纯净YOLOv8-main代码测试")
print("=" * 80)
print("\n注意：这是完全未修改的YOLOv8代码！")
print("如果这个也训练不好，说明问题在数据集标签本身\n")

# 创建模型
model = YOLO('yolov8n.yaml')

# 训练
results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=10,
    batch=4,
    imgsz=640,
    workers=4,
    device=0,
    name='pure_yolov8_test',
    project='runs/detect',
    exist_ok=True,
    
    # 完全禁用数据增强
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
    
    # 使用预训练权重
    pretrained=True,
    
    # 确定性训练
    deterministic=True,
    seed=0,
)

print("\n" + "=" * 80)
print("📊 训练完成 - 检查结果")
print("=" * 80)
print("\n关键指标:")
print(f"  最终mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
print(f"  最终mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")

print("\n如果mAP50 < 0.01，说明数据集标签有严重问题！")
print("=" * 80)


"""
使用纯净YOLOv8-main代码测试数据集
完全没有任何修改
"""

from ultralytics import YOLO

print("=" * 80)
print("🧪 使用纯净YOLOv8-main代码测试")
print("=" * 80)
print("\n注意：这是完全未修改的YOLOv8代码！")
print("如果这个也训练不好，说明问题在数据集标签本身\n")

# 创建模型
model = YOLO('yolov8n.yaml')

# 训练
results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=10,
    batch=4,
    imgsz=640,
    workers=4,
    device=0,
    name='pure_yolov8_test',
    project='runs/detect',
    exist_ok=True,
    
    # 完全禁用数据增强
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
    
    # 使用预训练权重
    pretrained=True,
    
    # 确定性训练
    deterministic=True,
    seed=0,
)

print("\n" + "=" * 80)
print("📊 训练完成 - 检查结果")
print("=" * 80)
print("\n关键指标:")
print(f"  最终mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
print(f"  最终mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")

print("\n如果mAP50 < 0.01，说明数据集标签有严重问题！")
print("=" * 80)

