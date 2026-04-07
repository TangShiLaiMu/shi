#!/usr/bin/env python3
"""
训练修复后的完整EdgeAware模型
修复内容：
1. dataset.py L202: np.concatenate维度错误 ✅
2. fourier_fitting.py L152: 返回原始P5特征而非傅里叶系数 ✅
"""

if __name__ == '__main__':
    print("="*80)
    print("🚀 训练：YOLOv8-EdgeAware (修复版)")
    print("="*80)
    print("\n✅ 已完成的修复:")
    print("  1. dataset.py: np.concatenate维度错误（reshape为[n,1]）")
    print("  2. fourier_fitting.py: 返回x[-1]而非fourier_outputs[-1]")
    print("  3. loss.py: 禁用调试输出")
    print("\n📊 预期效果:")
    print("  - box_loss > 0（有回归损失）")
    print("  - dfl_loss > 0（有分布损失）")
    print("  - cls_loss逐渐下降")
    print("\n" + "="*80)
    
    from ultralytics import YOLO
    
    # 加载完整EdgeAware模型
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
    
    # 开始训练
    results = model.train(
        data='datasets/safe.yaml',
        epochs=30,
        batch=4,
        imgsz=640,
        device=0,
        workers=0,
        patience=20,
        verbose=True,
        plots=True,
        # 降低学习率以应对可能的初始化问题
        lr0=0.005,  # 降低初始学习率
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=5.0,  # 增加warmup轮数
        box=7.5,
        cls=0.5,
        dfl=1.5,
    )
    
    print("\n" + "="*80)
    print("✅ 训练完成！")
    print("="*80)
    print(f"\n结果保存在: {results.save_dir}")
    print("\n📊 如果仍有问题:")
    print("  1. 检查第1个epoch的loss值")
    print("  2. 如果box_loss=0, 说明还有其他问题")
    print("  3. 如果box_loss>0但很高，这是正常的训练初期现象")


"""
训练修复后的完整EdgeAware模型
修复内容：
1. dataset.py L202: np.concatenate维度错误 ✅
2. fourier_fitting.py L152: 返回原始P5特征而非傅里叶系数 ✅
"""

if __name__ == '__main__':
    print("="*80)
    print("🚀 训练：YOLOv8-EdgeAware (修复版)")
    print("="*80)
    print("\n✅ 已完成的修复:")
    print("  1. dataset.py: np.concatenate维度错误（reshape为[n,1]）")
    print("  2. fourier_fitting.py: 返回x[-1]而非fourier_outputs[-1]")
    print("  3. loss.py: 禁用调试输出")
    print("\n📊 预期效果:")
    print("  - box_loss > 0（有回归损失）")
    print("  - dfl_loss > 0（有分布损失）")
    print("  - cls_loss逐渐下降")
    print("\n" + "="*80)
    
    from ultralytics import YOLO
    
    # 加载完整EdgeAware模型
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
    
    # 开始训练
    results = model.train(
        data='datasets/safe.yaml',
        epochs=30,
        batch=4,
        imgsz=640,
        device=0,
        workers=0,
        patience=20,
        verbose=True,
        plots=True,
        # 降低学习率以应对可能的初始化问题
        lr0=0.005,  # 降低初始学习率
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=5.0,  # 增加warmup轮数
        box=7.5,
        cls=0.5,
        dfl=1.5,
    )
    
    print("\n" + "="*80)
    print("✅ 训练完成！")
    print("="*80)
    print(f"\n结果保存在: {results.save_dir}")
    print("\n📊 如果仍有问题:")
    print("  1. 检查第1个epoch的loss值")
    print("  2. 如果box_loss=0, 说明还有其他问题")
    print("  3. 如果box_loss>0但很高，这是正常的训练初期现象")

