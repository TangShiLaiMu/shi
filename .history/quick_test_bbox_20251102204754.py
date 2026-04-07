#!/usr/bin/env python3
"""
快速测试：直接用标准YOLOv8n验证bbox标签是否正常
"""

if __name__ == '__main__':
    print("="*80)
    print("快速测试：验证bbox标签")
    print("="*80)

    from ultralytics import YOLO

    print("\n测试1: 使用标准YOLOv8n模型训练1个epoch")
    print("-"*80)

    try:
        # 使用标准YOLOv8n（不含FT，不含EdgeAware）
        model = YOLO('yolov8n.yaml')
        
        # 训练1个epoch，batch=4，workers=0避免Windows multiprocessing问题
        results = model.train(
            data='datasets/safe.yaml',
            epochs=1,
            batch=4,
            imgsz=640,
            device=0,
            workers=0,  # 避免Windows multiprocessing错误
            patience=50,
            verbose=True,
            plots=False,
            val=False  # 先不验证，只看训练损失
        )
    
    print("\n" + "="*80)
    print("✅ 测试完成！")
    print("="*80)
    print("\n如果cls_loss正常（<10），说明bbox标签没问题，问题出在EdgeAware模型")
    print("如果cls_loss仍然很高（>1000），说明bbox标签本身有问题")
    
except Exception as e:
    print(f"\n❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()


快速测试：直接用标准YOLOv8n验证bbox标签是否正常
"""

if __name__ == '__main__':
    print("="*80)
    print("快速测试：验证bbox标签")
    print("="*80)

    from ultralytics import YOLO

    print("\n测试1: 使用标准YOLOv8n模型训练1个epoch")
    print("-"*80)

    try:
        # 使用标准YOLOv8n（不含FT，不含EdgeAware）
        model = YOLO('yolov8n.yaml')
        
        # 训练1个epoch，batch=4，workers=0避免Windows multiprocessing问题
        results = model.train(
            data='datasets/safe.yaml',
            epochs=1,
            batch=4,
            imgsz=640,
            device=0,
            workers=0,  # 避免Windows multiprocessing错误
            patience=50,
            verbose=True,
            plots=False,
            val=False  # 先不验证，只看训练损失
        )
    
    print("\n" + "="*80)
    print("✅ 测试完成！")
    print("="*80)
    print("\n如果cls_loss正常（<10），说明bbox标签没问题，问题出在EdgeAware模型")
    print("如果cls_loss仍然很高（>1000），说明bbox标签本身有问题")
    
except Exception as e:
    print(f"\n❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()




快速测试：直接用标准YOLOv8n验证bbox标签是否正常
"""

if __name__ == '__main__':
    print("="*80)
    print("快速测试：验证bbox标签")
    print("="*80)

    from ultralytics import YOLO

    print("\n测试1: 使用标准YOLOv8n模型训练1个epoch")
    print("-"*80)

    try:
        # 使用标准YOLOv8n（不含FT，不含EdgeAware）
        model = YOLO('yolov8n.yaml')
        
        # 训练1个epoch，batch=4，workers=0避免Windows multiprocessing问题
        results = model.train(
            data='datasets/safe.yaml',
            epochs=1,
            batch=4,
            imgsz=640,
            device=0,
            workers=0,  # 避免Windows multiprocessing错误
            patience=50,
            verbose=True,
            plots=False,
            val=False  # 先不验证，只看训练损失
        )
    
    print("\n" + "="*80)
    print("✅ 测试完成！")
    print("="*80)
    print("\n如果cls_loss正常（<10），说明bbox标签没问题，问题出在EdgeAware模型")
    print("如果cls_loss仍然很高（>1000），说明bbox标签本身有问题")
    
except Exception as e:
    print(f"\n❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()


快速测试：直接用标准YOLOv8n验证bbox标签是否正常
"""

if __name__ == '__main__':
    print("="*80)
    print("快速测试：验证bbox标签")
    print("="*80)

    from ultralytics import YOLO

    print("\n测试1: 使用标准YOLOv8n模型训练1个epoch")
    print("-"*80)

    try:
        # 使用标准YOLOv8n（不含FT，不含EdgeAware）
        model = YOLO('yolov8n.yaml')
        
        # 训练1个epoch，batch=4，workers=0避免Windows multiprocessing问题
        results = model.train(
            data='datasets/safe.yaml',
            epochs=1,
            batch=4,
            imgsz=640,
            device=0,
            workers=0,  # 避免Windows multiprocessing错误
            patience=50,
            verbose=True,
            plots=False,
            val=False  # 先不验证，只看训练损失
        )
    
    print("\n" + "="*80)
    print("✅ 测试完成！")
    print("="*80)
    print("\n如果cls_loss正常（<10），说明bbox标签没问题，问题出在EdgeAware模型")
    print("如果cls_loss仍然很高（>1000），说明bbox标签本身有问题")
    
except Exception as e:
    print(f"\n❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()




快速测试：直接用标准YOLOv8n验证bbox标签是否正常
"""

if __name__ == '__main__':
    print("="*80)
    print("快速测试：验证bbox标签")
    print("="*80)

    from ultralytics import YOLO

    print("\n测试1: 使用标准YOLOv8n模型训练1个epoch")
    print("-"*80)

    try:
        # 使用标准YOLOv8n（不含FT，不含EdgeAware）
        model = YOLO('yolov8n.yaml')
        
        # 训练1个epoch，batch=4，workers=0避免Windows multiprocessing问题
        results = model.train(
            data='datasets/safe.yaml',
            epochs=1,
            batch=4,
            imgsz=640,
            device=0,
            workers=0,  # 避免Windows multiprocessing错误
            patience=50,
            verbose=True,
            plots=False,
            val=False  # 先不验证，只看训练损失
        )
    
    print("\n" + "="*80)
    print("✅ 测试完成！")
    print("="*80)
    print("\n如果cls_loss正常（<10），说明bbox标签没问题，问题出在EdgeAware模型")
    print("如果cls_loss仍然很高（>1000），说明bbox标签本身有问题")
    
except Exception as e:
    print(f"\n❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()


快速测试：直接用标准YOLOv8n验证bbox标签是否正常
"""

if __name__ == '__main__':
    print("="*80)
    print("快速测试：验证bbox标签")
    print("="*80)

    from ultralytics import YOLO

    print("\n测试1: 使用标准YOLOv8n模型训练1个epoch")
    print("-"*80)

    try:
        # 使用标准YOLOv8n（不含FT，不含EdgeAware）
        model = YOLO('yolov8n.yaml')
        
        # 训练1个epoch，batch=4，workers=0避免Windows multiprocessing问题
        results = model.train(
            data='datasets/safe.yaml',
            epochs=1,
            batch=4,
            imgsz=640,
            device=0,
            workers=0,  # 避免Windows multiprocessing错误
            patience=50,
            verbose=True,
            plots=False,
            val=False  # 先不验证，只看训练损失
        )
    
    print("\n" + "="*80)
    print("✅ 测试完成！")
    print("="*80)
    print("\n如果cls_loss正常（<10），说明bbox标签没问题，问题出在EdgeAware模型")
    print("如果cls_loss仍然很高（>1000），说明bbox标签本身有问题")
    
except Exception as e:
    print(f"\n❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()



