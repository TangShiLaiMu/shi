#!/usr/bin/env python3
"""
测试EdgeAware模型的前向传播
"""
import torch
from ultralytics import YOLO

print("="*80)
print("测试EdgeAware模型前向传播")
print("="*80)

# 加载模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')

# 设置为训练模式
model.model.train()
print(f"\n模型训练模式: {model.model.training}")

# 创建假输入
x = torch.randn(2, 3, 640, 640)

print(f"\n输入形状: {x.shape}")

# 前向传播
try:
    print("\n执行前向传播...")
    with torch.no_grad():
        output = model.model._predict_once(x)
    
    print(f"\n✅ 输出类型: {type(output)}")
    if isinstance(output, list):
        print(f"  列表长度: {len(output)}")
        for i, o in enumerate(output):
            print(f"  output[{i}]: {o.shape if isinstance(o, torch.Tensor) else type(o)}")
    elif isinstance(output, torch.Tensor):
        print(f"  张量形状: {output.shape}")
    else:
        print(f"  其他类型: {type(output)}")
        
    # 检查是否有两个检测头
    print("\n检查模型结构（检测头）:")
    detect_heads = []
    for i, m in enumerate(model.model.model):
        if hasattr(m, '__class__'):
            class_name = m.__class__.__name__
            if 'Detect' in class_name or 'FT' in class_name:
                print(f"  Layer {i}: {class_name}")
                detect_heads.append((i, class_name))
    
    print(f"\n找到 {len(detect_heads)} 个检测头")
    
except Exception as e:
    print(f"\n❌ 错误: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*80)


"""
测试EdgeAware模型的前向传播
"""
import torch
from ultralytics import YOLO

print("="*80)
print("测试EdgeAware模型前向传播")
print("="*80)

# 加载模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')

# 设置为训练模式
model.model.train()
print(f"\n模型训练模式: {model.model.training}")

# 创建假输入
x = torch.randn(2, 3, 640, 640)

print(f"\n输入形状: {x.shape}")

# 前向传播
try:
    print("\n执行前向传播...")
    with torch.no_grad():
        output = model.model._predict_once(x)
    
    print(f"\n✅ 输出类型: {type(output)}")
    if isinstance(output, list):
        print(f"  列表长度: {len(output)}")
        for i, o in enumerate(output):
            print(f"  output[{i}]: {o.shape if isinstance(o, torch.Tensor) else type(o)}")
    elif isinstance(output, torch.Tensor):
        print(f"  张量形状: {output.shape}")
    else:
        print(f"  其他类型: {type(output)}")
        
    # 检查是否有两个检测头
    print("\n检查模型结构（检测头）:")
    detect_heads = []
    for i, m in enumerate(model.model.model):
        if hasattr(m, '__class__'):
            class_name = m.__class__.__name__
            if 'Detect' in class_name or 'FT' in class_name:
                print(f"  Layer {i}: {class_name}")
                detect_heads.append((i, class_name))
    
    print(f"\n找到 {len(detect_heads)} 个检测头")
    
except Exception as e:
    print(f"\n❌ 错误: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*80)

