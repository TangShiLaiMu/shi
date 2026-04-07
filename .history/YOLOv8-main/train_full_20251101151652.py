#!/usr/bin/env python3
"""
使用纯净YOLOv8训练完整的模型（更多epoch）
"""

from ultralytics import YOLO

print("=" * 80)
print("🚀 纯净YOLOv8训练（完整版）")
print("=" * 80)

# 创建模型
model = YOLO('yolov8n.yaml')

# 完整训练
results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
    epochs=100,  # 完整训练
    batch=8,     # 增大batch
    imgsz=640,
    workers=4,
    device=0,
    name='yolov8n_full_training',
    project='runs/detect',
    exist_ok=True,
    patience=20,  # 早停
    
    # 启用数据增强
    mosaic=1.0,
    mixup=0.0,
    copy_paste=0.0,
    degrees=10.0,
    translate=0.1,
    scale=0.5,
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.5,
    
    # 使用预训练权重
    pretrained=True,
    
    # 优化器
    optimizer='AdamW',
    lr0=0.001,
    lrf=0.01,
    momentum=0.9,
    weight_decay=0.0005,
    
    # 学习率调度
    cos_lr=True,
    warmup_epochs=3,
    
    # 其他
    deterministic=True,
    seed=0,
    verbose=True,
)

print("\n" + "=" * 80)
print("📊 训练完成")
print("=" * 80)
print(f"\n最终结果:")
print(f"  mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
print(f"  mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")
print(f"\n模型保存在: runs/detect/yolov8n_full_training/weights/best.pt")
print("=" * 80)

