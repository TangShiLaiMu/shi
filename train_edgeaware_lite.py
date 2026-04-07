#!/usr/bin/env python3
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-Lite.yaml')

results = model.train(
    data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',  # 不需要ft_coef
    epochs=20,
    batch=4,
    imgsz=640,
    device=0,
    project='runs/detect',
    name='edgeaware_lite',
    exist_ok=True,
    
    # 标准参数
    lr0=0.01,
    lrf=0.01,
    warmup_epochs=3.0,
    
    # 保守增强
    mosaic=0.0,
    mixup=0.0,
    fliplr=0.5,
)

print(f"\n✅ EdgeAware-Lite 训练完成！")
print(f"最佳 mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
