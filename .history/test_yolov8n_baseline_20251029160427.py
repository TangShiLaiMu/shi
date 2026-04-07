#!/usr/bin/env python3
"""
对比测试：使用标准YOLOv8n训练同一数据集
如果YOLOv8n正常，说明是EdgeAware模型的问题
如果YOLOv8n也异常，说明是数据或环境问题
"""
from ultralytics import YOLO

print("="*80)
print("🧪 基准测试：标准YOLOv8n")
print("="*80)
print("目的：验证数据集在标准模型上是否正常")
print("预期：Instances应该在100-500范围")
print("="*80)

# 使用标准YOLOv8n配置
model = YOLO('yolov8n.yaml')

# 修改nc为8（匹配数据集）
model.model.yaml['nc'] = 8

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
    epochs=5,
    batch=4,
    imgsz=640,
    device=0,
    workers=4,
    name='yolov8n_baseline',
    
    # 禁用数据增强（与EdgeAware测试条件一致）
    mosaic=0.0,
    scale=0.0,
    translate=0.0,
    
    # 其他参数
    lr0=0.01,
    verbose=True,
)

print("\n" + "="*80)
print("📊 基准测试结果")
print("="*80)
print(f"结果目录: {results.save_dir}")
print("\n对比：")
print("  如果YOLOv8n的Instances>100：")
print("    → EdgeAware模型有问题（前向传播破坏特征）")
print("  如果YOLOv8n的Instances也<50：")
print("    → 数据集标签或环境配置有问题")
print("="*80)

