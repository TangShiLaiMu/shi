#!/usr/bin/env python3
"""
修复后的训练脚本
- 已修复 np.concatenate 维度错误
- 已禁用调试输出，提升训练速度
"""

if __name__ == '__main__':
    print("="*80)
    print("🚀 开始训练 - YOLOv8-EdgeAware (修复版)")
    print("="*80)
    print("\n✅ 已完成的修复:")
    print("  1. dataset.py L202: np.concatenate维度错误")
    print("  2. loss.py: 禁用所有调试输出")
    print("\n📊 预期训练表现:")
    print("  Epoch 0-5:  cls_loss = 1000-50000 (正常，会快速下降)")
    print("  Epoch 5-20: cls_loss = 10-1000")
    print("  Epoch 20+:  cls_loss = 1-10 (正常范围)")
    print("\n" + "="*80)
    
    from ultralytics import YOLO
    
    # 加载模型
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
    
    # 开始训练
    results = model.train(
        data='datasets/safe.yaml',
        epochs=100,
        batch=4,
        imgsz=640,
        device=0,
        workers=0,  # Windows兼容
        patience=20,
        verbose=True,
        plots=True,
        # 训练参数（保持默认）
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        # 数据增强（保持默认）
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
    )
    
    print("\n" + "="*80)
    print("✅ 训练完成！")
    print("="*80)
    print(f"\n结果保存在: {results.save_dir}")


"""
修复后的训练脚本
- 已修复 np.concatenate 维度错误
- 已禁用调试输出，提升训练速度
"""

if __name__ == '__main__':
    print("="*80)
    print("🚀 开始训练 - YOLOv8-EdgeAware (修复版)")
    print("="*80)
    print("\n✅ 已完成的修复:")
    print("  1. dataset.py L202: np.concatenate维度错误")
    print("  2. loss.py: 禁用所有调试输出")
    print("\n📊 预期训练表现:")
    print("  Epoch 0-5:  cls_loss = 1000-50000 (正常，会快速下降)")
    print("  Epoch 5-20: cls_loss = 10-1000")
    print("  Epoch 20+:  cls_loss = 1-10 (正常范围)")
    print("\n" + "="*80)
    
    from ultralytics import YOLO
    
    # 加载模型
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
    
    # 开始训练
    results = model.train(
        data='datasets/safe.yaml',
        epochs=100,
        batch=4,
        imgsz=640,
        device=0,
        workers=0,  # Windows兼容
        patience=20,
        verbose=True,
        plots=True,
        # 训练参数（保持默认）
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        # 数据增强（保持默认）
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
    )
    
    print("\n" + "="*80)
    print("✅ 训练完成！")
    print("="*80)
    print(f"\n结果保存在: {results.save_dir}")

