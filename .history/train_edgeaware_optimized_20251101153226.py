#!/usr/bin/env python3
"""
优化后的训练脚本 - YOLOv8-EdgeAware
- 已修复 np.concatenate 维度错误
- 已应用 TaskAlignedAssigner 激进修复（tal.py L233）
- 已禁用调试输出，提升训练速度
- 优化了数据增强参数以适应小目标
"""

if __name__ == '__main__':
    print("="*80)
    print("🚀 开始训练 - YOLOv8-EdgeAware (完全修复版)")
    print("="*80)
    print("\n✅ 已完成的修复:")
    print("  1. dataset.py L202: np.concatenate维度错误")
    print("  2. loss.py: TaskAlignedAssigner参数优化（topk=20, alpha=0.3, beta=4.0）")
    print("  3. loss.py: 禁用所有调试输出")
    print("  4. tal.py L233: 扩大正样本候选区域（gt_(-8.0)）⚠️ 请确认已应用！")
    print("\n📊 预期训练表现（修复后）:")
    print("  Epoch 1:    box_loss=1-2, cls_loss=1000-5000, dfl_loss=1-2, Instances=100-500")
    print("  Epoch 5-20: box_loss=0.5-1, cls_loss=10-1000, dfl_loss=0.8-1.5")
    print("  Epoch 20+:  box_loss=0.3-0.7, cls_loss=1-10, dfl_loss=0.6-1.0")
    print("\n⚠️  如果仍然 box_loss=0, Instances=0，说明 tal.py 修复未应用！")
    print("="*80)
    
    from ultralytics import YOLO
    
    # 加载模型
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
    
    # 开始训练
    results = model.train(
        data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
        epochs=100,
        batch=4,
        imgsz=640,
        device=0,
        workers=4,  # 使用多进程加速数据加载（Linux）
        patience=20,
        verbose=True,
        plots=True,
        name='edgeaware_fixed',  # 训练名称
        project='runs/detect',   # 项目目录
        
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
        
        # 数据增强（优化小目标）
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.2,        # ✅ 减小缩放范围（原0.5），避免小目标过小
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
优化后的训练脚本 - YOLOv8-EdgeAware
- 已修复 np.concatenate 维度错误
- 已应用 TaskAlignedAssigner 激进修复（tal.py L233）
- 已禁用调试输出，提升训练速度
- 优化了数据增强参数以适应小目标
"""

if __name__ == '__main__':
    print("="*80)
    print("🚀 开始训练 - YOLOv8-EdgeAware (完全修复版)")
    print("="*80)
    print("\n✅ 已完成的修复:")
    print("  1. dataset.py L202: np.concatenate维度错误")
    print("  2. loss.py: TaskAlignedAssigner参数优化（topk=20, alpha=0.3, beta=4.0）")
    print("  3. loss.py: 禁用所有调试输出")
    print("  4. tal.py L233: 扩大正样本候选区域（gt_(-8.0)）⚠️ 请确认已应用！")
    print("\n📊 预期训练表现（修复后）:")
    print("  Epoch 1:    box_loss=1-2, cls_loss=1000-5000, dfl_loss=1-2, Instances=100-500")
    print("  Epoch 5-20: box_loss=0.5-1, cls_loss=10-1000, dfl_loss=0.8-1.5")
    print("  Epoch 20+:  box_loss=0.3-0.7, cls_loss=1-10, dfl_loss=0.6-1.0")
    print("\n⚠️  如果仍然 box_loss=0, Instances=0，说明 tal.py 修复未应用！")
    print("="*80)
    
    from ultralytics import YOLO
    
    # 加载模型
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
    
    # 开始训练
    results = model.train(
        data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
        epochs=100,
        batch=4,
        imgsz=640,
        device=0,
        workers=4,  # 使用多进程加速数据加载（Linux）
        patience=20,
        verbose=True,
        plots=True,
        name='edgeaware_fixed',  # 训练名称
        project='runs/detect',   # 项目目录
        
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
        
        # 数据增强（优化小目标）
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.2,        # ✅ 减小缩放范围（原0.5），避免小目标过小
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

