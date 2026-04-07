#!/usr/bin/env python3
"""
EdgeAware模型训练 - stride修复后的版本
"""
from ultralytics import YOLO

print("="*80)
print("🚀 EdgeAware训练 - stride修复版")
print("="*80)

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')

try:
    results = model.train(
        data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
        epochs=10,
        batch=4,
        imgsz=640,
        device=0,
        workers=4,
        patience=20,
        verbose=True,
        plots=True,
        name='edgeaware_stride_fixed',
        project='runs/detect',
        exist_ok=True,
        
        # 数据增强
        mosaic=0.0,        # 禁用mosaic，避免bbox过小
        mixup=0.0,
        copy_paste=0.0,
        scale=0.1,         # 轻度缩放
        translate=0.05,    # 轻度平移
        degrees=0.0,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
    )
    
    print("\n" + "="*80)
    print("✅ 训练完成！")
    print("="*80)
    
except KeyboardInterrupt:
    print("\n⚠️  手动中断训练")
except Exception as e:
    print(f"\n❌ 训练错误: {e}")
    import traceback
    traceback.print_exc()

