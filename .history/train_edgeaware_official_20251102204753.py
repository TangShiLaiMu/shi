#!/usr/bin/env python3
"""
EdgeAware 模型训练脚本（使用官方loss+tal）
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

def main():
    print("=" * 80)
    print("🚀 EdgeAware 训练 (官方loss+tal，双检测头支持)")
    print("=" * 80)
    print()
    print("⚠️  重要提醒:")
    print("  1. 确保已运行 diagnose_and_fix_complete.py")
    print("  2. 确保纯 YOLOv8n 训练正常（Instances > 100）")
    print("  3. EdgeAware 会有双检测头（Detect + FTInfer）")
    print()
    print("=" * 80)
    print()
    
    # 初始化 EdgeAware 模型
    try:
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
        print("✅ EdgeAware 模型加载成功")
    except Exception as e:
        print(f"❌ EdgeAware 模型加载失败: {e}")
        print("\n可能原因:")
        print("  - 自定义模块缺失")
        print("  - 配置文件有误")
        return
    
    # 检查模型结构
    print("\n" + "=" * 80)
    print("📋 模型结构检查")
    print("=" * 80)
    
    detect_modules = [m for m in model.model.modules() 
                      if m.__class__.__name__ in ('Detect', 'FTInfer')]
    print(f"检测头数量: {len(detect_modules)}")
    for i, m in enumerate(detect_modules):
        print(f"  头 {i}: {m.__class__.__name__}")
    
    if len(detect_modules) != 2:
        print("\n⚠️  警告: 检测头数量不是2，双检测头架构可能配置不正确")
    
    print("\n" + "=" * 80)
    print("🏃 开始训练")
    print("=" * 80)
    print()
    
    # 训练参数
    results = model.train(
        # 数据集配置
        data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
        
        # 训练基础参数
        epochs=100,
        batch=4,
        imgsz=640,
        device=0,
        workers=4,
        
        # 输出配置
        project='runs/detect',
        name='edgeaware_official',
        exist_ok=True,
        
        # 性能配置
        cache=False,
        amp=True,
        
        # 学习率参数（使用保守值）
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        
        # 数据增强 - 保守参数（避免破坏bbox）
        mosaic=0.0,
        mixup=0.0,
        translate=0.0,
        scale=0.0,
        degrees=0.0,
        shear=0.0,
        flipud=0.0,
        fliplr=0.5,  # 只保留左右翻转
        
        # 损失权重
        box=7.5,
        cls=0.5,
        dfl=1.5,
        
        # 验证配置
        val=True,
        plots=True,
    )
    
    print("\n" + "=" * 80)
    print("✅ 训练完成！")
    print("=" * 80)
    print(f"\n结果保存在: runs/detect/edgeaware_official")
    print("\n关键指标:")
    print("  - 如果看到 '检测到双检测头模型' 提示 → ✅ 双检测头工作正常")
    print("  - Instances 应该在 100-300 → ✅ 正负样本分配正常")
    print("  - loss 正常下降 → ✅ 训练收敛")
    print()

if __name__ == "__main__":
    main()

"""
EdgeAware 模型训练脚本（使用官方loss+tal）
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

def main():
    print("=" * 80)
    print("🚀 EdgeAware 训练 (官方loss+tal，双检测头支持)")
    print("=" * 80)
    print()
    print("⚠️  重要提醒:")
    print("  1. 确保已运行 diagnose_and_fix_complete.py")
    print("  2. 确保纯 YOLOv8n 训练正常（Instances > 100）")
    print("  3. EdgeAware 会有双检测头（Detect + FTInfer）")
    print()
    print("=" * 80)
    print()
    
    # 初始化 EdgeAware 模型
    try:
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
        print("✅ EdgeAware 模型加载成功")
    except Exception as e:
        print(f"❌ EdgeAware 模型加载失败: {e}")
        print("\n可能原因:")
        print("  - 自定义模块缺失")
        print("  - 配置文件有误")
        return
    
    # 检查模型结构
    print("\n" + "=" * 80)
    print("📋 模型结构检查")
    print("=" * 80)
    
    detect_modules = [m for m in model.model.modules() 
                      if m.__class__.__name__ in ('Detect', 'FTInfer')]
    print(f"检测头数量: {len(detect_modules)}")
    for i, m in enumerate(detect_modules):
        print(f"  头 {i}: {m.__class__.__name__}")
    
    if len(detect_modules) != 2:
        print("\n⚠️  警告: 检测头数量不是2，双检测头架构可能配置不正确")
    
    print("\n" + "=" * 80)
    print("🏃 开始训练")
    print("=" * 80)
    print()
    
    # 训练参数
    results = model.train(
        # 数据集配置
        data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
        
        # 训练基础参数
        epochs=100,
        batch=4,
        imgsz=640,
        device=0,
        workers=4,
        
        # 输出配置
        project='runs/detect',
        name='edgeaware_official',
        exist_ok=True,
        
        # 性能配置
        cache=False,
        amp=True,
        
        # 学习率参数（使用保守值）
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        
        # 数据增强 - 保守参数（避免破坏bbox）
        mosaic=0.0,
        mixup=0.0,
        translate=0.0,
        scale=0.0,
        degrees=0.0,
        shear=0.0,
        flipud=0.0,
        fliplr=0.5,  # 只保留左右翻转
        
        # 损失权重
        box=7.5,
        cls=0.5,
        dfl=1.5,
        
        # 验证配置
        val=True,
        plots=True,
    )
    
    print("\n" + "=" * 80)
    print("✅ 训练完成！")
    print("=" * 80)
    print(f"\n结果保存在: runs/detect/edgeaware_official")
    print("\n关键指标:")
    print("  - 如果看到 '检测到双检测头模型' 提示 → ✅ 双检测头工作正常")
    print("  - Instances 应该在 100-300 → ✅ 正负样本分配正常")
    print("  - loss 正常下降 → ✅ 训练收敛")
    print()

if __name__ == "__main__":
    main()

"""
EdgeAware 模型训练脚本（使用官方loss+tal）
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

def main():
    print("=" * 80)
    print("🚀 EdgeAware 训练 (官方loss+tal，双检测头支持)")
    print("=" * 80)
    print()
    print("⚠️  重要提醒:")
    print("  1. 确保已运行 diagnose_and_fix_complete.py")
    print("  2. 确保纯 YOLOv8n 训练正常（Instances > 100）")
    print("  3. EdgeAware 会有双检测头（Detect + FTInfer）")
    print()
    print("=" * 80)
    print()
    
    # 初始化 EdgeAware 模型
    try:
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
        print("✅ EdgeAware 模型加载成功")
    except Exception as e:
        print(f"❌ EdgeAware 模型加载失败: {e}")
        print("\n可能原因:")
        print("  - 自定义模块缺失")
        print("  - 配置文件有误")
        return
    
    # 检查模型结构
    print("\n" + "=" * 80)
    print("📋 模型结构检查")
    print("=" * 80)
    
    detect_modules = [m for m in model.model.modules() 
                      if m.__class__.__name__ in ('Detect', 'FTInfer')]
    print(f"检测头数量: {len(detect_modules)}")
    for i, m in enumerate(detect_modules):
        print(f"  头 {i}: {m.__class__.__name__}")
    
    if len(detect_modules) != 2:
        print("\n⚠️  警告: 检测头数量不是2，双检测头架构可能配置不正确")
    
    print("\n" + "=" * 80)
    print("🏃 开始训练")
    print("=" * 80)
    print()
    
    # 训练参数
    results = model.train(
        # 数据集配置
        data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
        
        # 训练基础参数
        epochs=100,
        batch=4,
        imgsz=640,
        device=0,
        workers=4,
        
        # 输出配置
        project='runs/detect',
        name='edgeaware_official',
        exist_ok=True,
        
        # 性能配置
        cache=False,
        amp=True,
        
        # 学习率参数（使用保守值）
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        
        # 数据增强 - 保守参数（避免破坏bbox）
        mosaic=0.0,
        mixup=0.0,
        translate=0.0,
        scale=0.0,
        degrees=0.0,
        shear=0.0,
        flipud=0.0,
        fliplr=0.5,  # 只保留左右翻转
        
        # 损失权重
        box=7.5,
        cls=0.5,
        dfl=1.5,
        
        # 验证配置
        val=True,
        plots=True,
    )
    
    print("\n" + "=" * 80)
    print("✅ 训练完成！")
    print("=" * 80)
    print(f"\n结果保存在: runs/detect/edgeaware_official")
    print("\n关键指标:")
    print("  - 如果看到 '检测到双检测头模型' 提示 → ✅ 双检测头工作正常")
    print("  - Instances 应该在 100-300 → ✅ 正负样本分配正常")
    print("  - loss 正常下降 → ✅ 训练收敛")
    print()

if __name__ == "__main__":
    main()

