#!/usr/bin/env python3
"""
使用简化版EdgeAware配置训练
目的：验证数据加载修复是否成功，排除复杂自定义层的干扰
"""

if __name__ == '__main__':
    print("="*80)
    print("🚀 训练：YOLOv8-EdgeAware-Simple (简化版)")
    print("="*80)
    print("\n配置说明:")
    print("  ✅ 使用修复后的数据加载（np.concatenate维度已修复）")
    print("  ✅ 移除了OptimizedGSCNN_edge（避免输出范围过小）")
    print("  ✅ 移除了FourierFittingLayer（简化架构）")
    print("  ✅ 移除了FT推理头（只保留标准Detect头）")
    print("  ✅ 禁用了调试输出")
    print("\n预期效果:")
    print("  如果训练正常（cls_loss逐渐下降），说明数据修复成功")
    print("  如果仍然有问题，说明还有其他bug")
    print("\n" + "="*80)
    
    from ultralytics import YOLO
    
    # 加载简化版模型
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-Simple.yaml', task='detect')
    
    # 开始训练
    results = model.train(
        data='datasets/safe.yaml',
        epochs=20,  # 先训练20个epoch观察
        batch=4,
        imgsz=640,
        device=0,
        workers=0,
        patience=20,
        verbose=True,
        plots=True,
        # 训练参数
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        box=7.5,
        cls=0.5,
        dfl=1.5,
    )
    
    print("\n" + "="*80)
    print("✅ 训练完成！")
    print("="*80)
    print(f"\n结果保存在: {results.save_dir}")
    print("\n📊 下一步：")
    print("  如果训练成功：")
    print("    1. 逐步添加EdgeFusion")
    print("    2. 添加FourierFittingLayer")
    print("    3. 添加FT推理头")
    print("  如果仍有问题：")
    print("    1. 检查标签文件是否全部正确")
    print("    2. 验证数据增强参数")


"""
使用简化版EdgeAware配置训练
目的：验证数据加载修复是否成功，排除复杂自定义层的干扰
"""

if __name__ == '__main__':
    print("="*80)
    print("🚀 训练：YOLOv8-EdgeAware-Simple (简化版)")
    print("="*80)
    print("\n配置说明:")
    print("  ✅ 使用修复后的数据加载（np.concatenate维度已修复）")
    print("  ✅ 移除了OptimizedGSCNN_edge（避免输出范围过小）")
    print("  ✅ 移除了FourierFittingLayer（简化架构）")
    print("  ✅ 移除了FT推理头（只保留标准Detect头）")
    print("  ✅ 禁用了调试输出")
    print("\n预期效果:")
    print("  如果训练正常（cls_loss逐渐下降），说明数据修复成功")
    print("  如果仍然有问题，说明还有其他bug")
    print("\n" + "="*80)
    
    from ultralytics import YOLO
    
    # 加载简化版模型
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-Simple.yaml', task='detect')
    
    # 开始训练
    results = model.train(
        data='datasets/safe.yaml',
        epochs=20,  # 先训练20个epoch观察
        batch=4,
        imgsz=640,
        device=0,
        workers=0,
        patience=20,
        verbose=True,
        plots=True,
        # 训练参数
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        box=7.5,
        cls=0.5,
        dfl=1.5,
    )
    
    print("\n" + "="*80)
    print("✅ 训练完成！")
    print("="*80)
    print(f"\n结果保存在: {results.save_dir}")
    print("\n📊 下一步：")
    print("  如果训练成功：")
    print("    1. 逐步添加EdgeFusion")
    print("    2. 添加FourierFittingLayer")
    print("    3. 添加FT推理头")
    print("  如果仍有问题：")
    print("    1. 检查标签文件是否全部正确")
    print("    2. 验证数据增强参数")

