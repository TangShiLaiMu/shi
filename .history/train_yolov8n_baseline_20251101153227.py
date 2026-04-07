#!/usr/bin/env python3
"""
YOLOv8n基线测试 - 验证数据集是否正常
如果YOLOv8n能正常训练（Instances>20），说明EdgeAware自定义模块有问题
如果YOLOv8n也Instances很少，说明数据集有问题
"""
from ultralytics import YOLO

print("="*80)
print("🧪 YOLOv8n基线测试")
print("   目的：验证数据集是否正常")
print("="*80)

# 使用标准YOLOv8n
model = YOLO('yolov8n.yaml')

# 修改nc为8（匹配数据集）
model.model.yaml['nc'] = 8

try:
    results = model.train(
        data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
        epochs=10,
        batch=4,
        imgsz=640,
        device=0,
        workers=4,
        patience=50,
        verbose=True,
        plots=True,
        name='yolov8n_baseline',
        project='runs/detect',
        exist_ok=True,
        
        # 相同的数据增强设置
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        scale=0.05,
        translate=0.02,
        degrees=0.0,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
    )
    
    print("\n" + "="*80)
    print("✅ YOLOv8n基线测试完成！")
    print("="*80)
    print("\n💡 对比分析:")
    print("  如果YOLOv8n的Instances>20:")
    print("    → EdgeAware自定义模块有问题")
    print("    → 需要简化或移除部分自定义模块")
    print("\n  如果YOLOv8n的Instances也<10:")
    print("    → 数据集本身有问题")
    print("    → 需要检查bbox大小、标注质量")
    print("="*80)
    
except KeyboardInterrupt:
    print("\n⚠️  手动中断训练")
except Exception as e:
    print(f"\n❌ 训练错误: {e}")
    import traceback
    traceback.print_exc()


"""
YOLOv8n基线测试 - 验证数据集是否正常
如果YOLOv8n能正常训练（Instances>20），说明EdgeAware自定义模块有问题
如果YOLOv8n也Instances很少，说明数据集有问题
"""
from ultralytics import YOLO

print("="*80)
print("🧪 YOLOv8n基线测试")
print("   目的：验证数据集是否正常")
print("="*80)

# 使用标准YOLOv8n
model = YOLO('yolov8n.yaml')

# 修改nc为8（匹配数据集）
model.model.yaml['nc'] = 8

try:
    results = model.train(
        data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
        epochs=10,
        batch=4,
        imgsz=640,
        device=0,
        workers=4,
        patience=50,
        verbose=True,
        plots=True,
        name='yolov8n_baseline',
        project='runs/detect',
        exist_ok=True,
        
        # 相同的数据增强设置
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        scale=0.05,
        translate=0.02,
        degrees=0.0,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
    )
    
    print("\n" + "="*80)
    print("✅ YOLOv8n基线测试完成！")
    print("="*80)
    print("\n💡 对比分析:")
    print("  如果YOLOv8n的Instances>20:")
    print("    → EdgeAware自定义模块有问题")
    print("    → 需要简化或移除部分自定义模块")
    print("\n  如果YOLOv8n的Instances也<10:")
    print("    → 数据集本身有问题")
    print("    → 需要检查bbox大小、标注质量")
    print("="*80)
    
except KeyboardInterrupt:
    print("\n⚠️  手动中断训练")
except Exception as e:
    print(f"\n❌ 训练错误: {e}")
    import traceback
    traceback.print_exc()

