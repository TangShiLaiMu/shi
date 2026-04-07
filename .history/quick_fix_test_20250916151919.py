#!/usr/bin/env python3
"""快速修复验证"""

from ultralytics import YOLO

print("🔧 快速修复验证...")

try:
    # 加载模型
    model = YOLO("ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml")
    print("✅ 模型加载成功")
    
    # 尝试训练一个epoch
    print("🎯 开始训练验证...")
    results = model.train(
        data="datasets/safe.yaml",
        epochs=1,
        batch=2,
        imgsz=160,
        workers=0,
        device='cpu',
        save=False,
        verbose=False
    )
    print("🎉 训练验证成功！双检测头问题已修复")
    
except Exception as e:
    print(f"❌ 验证失败: {e}")
    print("需要进一步调试...")

print("✅ 验证完成")
