#!/usr/bin/env python3
"""
使用纯净参数训练YOLOv8n
不导入tal和loss模块（避免导入错误）
"""

from ultralytics import YOLO

print("=" * 80)
print("🧪 真正纯净的YOLOv8n测试")
print("   - 不加载FT标签")
print("   - 使用YOLOv8原版参数")
print("=" * 80)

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
    name='yolov8n_pure',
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
print("📊 训练完成")
print("=" * 80)
print("\n如果训练成功（mAP50 > 0.1），说明修复生效！")
print("=" * 80)

