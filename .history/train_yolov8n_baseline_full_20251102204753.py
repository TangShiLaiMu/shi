#!/usr/bin/env python3
"""
纯YOLOv8n完整训练（100 epochs）
用于对比EdgeAware的性能基线
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

def main():
    print("=" * 80)
    print("🚀 YOLOv8n 完整训练 (100 epochs)")
    print("=" * 80)
    print("目的：建立性能基线，对比EdgeAware效果")
    print("=" * 80)
    print()
    
    # 初始化模型
    model = YOLO('ultralytics/cfg/models/v8/yolov8n.yaml')
    
    # 训练参数（与EdgeAware完全相同）
    results = model.train(
        data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
        epochs=100,  # 100 epochs 对比
        batch=4,
        imgsz=640,
        device=0,
        workers=4,
        project='runs/detect',
        name='yolov8n_baseline_100ep',
        exist_ok=True,
        cache=False,
        
        # 学习率参数
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        
        # 数据增强 - 与EdgeAware相同
        mosaic=0.0,
        mixup=0.0,
        translate=0.0,
        scale=0.0,
        degrees=0.0,
        shear=0.0,
        flipud=0.0,
        fliplr=0.5,
        
        # 损失权重
        box=7.5,
        cls=0.5,
        dfl=1.5,
        
        # 验证
        val=True,
        plots=True,
    )
    
    print("\n" + "=" * 80)
    print("✅ YOLOv8n 训练完成！")
    print("=" * 80)
    print("\n📊 关键指标对比:")
    print(f"  最佳 mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
    print(f"  最佳 mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")
    print("\n请与EdgeAware的0.478 (mAP50)对比")
    print("=" * 80)

if __name__ == "__main__":
    main()

"""
纯YOLOv8n完整训练（100 epochs）
用于对比EdgeAware的性能基线
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

def main():
    print("=" * 80)
    print("🚀 YOLOv8n 完整训练 (100 epochs)")
    print("=" * 80)
    print("目的：建立性能基线，对比EdgeAware效果")
    print("=" * 80)
    print()
    
    # 初始化模型
    model = YOLO('ultralytics/cfg/models/v8/yolov8n.yaml')
    
    # 训练参数（与EdgeAware完全相同）
    results = model.train(
        data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
        epochs=100,  # 100 epochs 对比
        batch=4,
        imgsz=640,
        device=0,
        workers=4,
        project='runs/detect',
        name='yolov8n_baseline_100ep',
        exist_ok=True,
        cache=False,
        
        # 学习率参数
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        
        # 数据增强 - 与EdgeAware相同
        mosaic=0.0,
        mixup=0.0,
        translate=0.0,
        scale=0.0,
        degrees=0.0,
        shear=0.0,
        flipud=0.0,
        fliplr=0.5,
        
        # 损失权重
        box=7.5,
        cls=0.5,
        dfl=1.5,
        
        # 验证
        val=True,
        plots=True,
    )
    
    print("\n" + "=" * 80)
    print("✅ YOLOv8n 训练完成！")
    print("=" * 80)
    print("\n📊 关键指标对比:")
    print(f"  最佳 mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
    print(f"  最佳 mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")
    print("\n请与EdgeAware的0.478 (mAP50)对比")
    print("=" * 80)

if __name__ == "__main__":
    main()

"""
纯YOLOv8n完整训练（100 epochs）
用于对比EdgeAware的性能基线
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

def main():
    print("=" * 80)
    print("🚀 YOLOv8n 完整训练 (100 epochs)")
    print("=" * 80)
    print("目的：建立性能基线，对比EdgeAware效果")
    print("=" * 80)
    print()
    
    # 初始化模型
    model = YOLO('ultralytics/cfg/models/v8/yolov8n.yaml')
    
    # 训练参数（与EdgeAware完全相同）
    results = model.train(
        data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
        epochs=100,  # 100 epochs 对比
        batch=4,
        imgsz=640,
        device=0,
        workers=4,
        project='runs/detect',
        name='yolov8n_baseline_100ep',
        exist_ok=True,
        cache=False,
        
        # 学习率参数
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        
        # 数据增强 - 与EdgeAware相同
        mosaic=0.0,
        mixup=0.0,
        translate=0.0,
        scale=0.0,
        degrees=0.0,
        shear=0.0,
        flipud=0.0,
        fliplr=0.5,
        
        # 损失权重
        box=7.5,
        cls=0.5,
        dfl=1.5,
        
        # 验证
        val=True,
        plots=True,
    )
    
    print("\n" + "=" * 80)
    print("✅ YOLOv8n 训练完成！")
    print("=" * 80)
    print("\n📊 关键指标对比:")
    print(f"  最佳 mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
    print(f"  最佳 mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")
    print("\n请与EdgeAware的0.478 (mAP50)对比")
    print("=" * 80)

if __name__ == "__main__":
    main()

