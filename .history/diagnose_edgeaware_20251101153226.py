#!/usr/bin/env python3
"""
诊断EdgeAware模型的前向传播问题
"""
import torch
from ultralytics import YOLO

print("="*80)
print("🔍 EdgeAware模型诊断")
print("="*80)

# 测试1: 标准YOLOv8n
print("\n[测试1] 标准YOLOv8n模型前向传播")
print("-"*80)
try:
    model_std = YOLO('yolov8n.yaml', task='detect')
    model_std.model.eval()
    
    # 创建假输入
    x = torch.randn(1, 3, 640, 640)
    
    with torch.no_grad():
        output_std = model_std.model(x)
    
    print(f"✅ 标准模型输出:")
    if isinstance(output_std, (list, tuple)):
        print(f"  类型: {type(output_std)}, 长度: {len(output_std)}")
        for i, out in enumerate(output_std):
            if isinstance(out, torch.Tensor):
                print(f"  output[{i}]: shape={out.shape}")
            elif isinstance(out, (list, tuple)):
                print(f"  output[{i}]: list长度={len(out)}")
                for j, o in enumerate(out):
                    if isinstance(o, torch.Tensor):
                        print(f"    [{j}]: shape={o.shape}")
    else:
        print(f"  shape: {output_std.shape}")
        
except Exception as e:
    print(f"❌ 标准模型错误: {e}")
    import traceback
    traceback.print_exc()

# 测试2: EdgeAware模型
print("\n[测试2] EdgeAware模型前向传播")
print("-"*80)
try:
    model_edge = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
    model_edge.model.eval()
    
    # 创建假输入
    x = torch.randn(1, 3, 640, 640)
    
    with torch.no_grad():
        output_edge = model_edge.model(x)
    
    print(f"✅ EdgeAware模型输出:")
    if isinstance(output_edge, (list, tuple)):
        print(f"  类型: {type(output_edge)}, 长度: {len(output_edge)}")
        for i, out in enumerate(output_edge):
            if isinstance(out, torch.Tensor):
                print(f"  output[{i}]: shape={out.shape}")
            elif isinstance(out, (list, tuple)):
                print(f"  output[{i}]: list长度={len(out)}")
                for j, o in enumerate(out):
                    if isinstance(o, torch.Tensor):
                        print(f"    [{j}]: shape={o.shape}")
    else:
        print(f"  shape: {output_edge.shape}")
        
except Exception as e:
    print(f"❌ EdgeAware模型错误: {e}")
    import traceback
    traceback.print_exc()

# 测试3: 检查模型的检测头
print("\n[测试3] 检查模型检测头配置")
print("-"*80)
try:
    model_edge = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
    
    print("EdgeAware模型结构（最后10层）:")
    for i, (name, module) in enumerate(list(model_edge.model.named_modules())[-10:]):
        print(f"  {name}: {module.__class__.__name__}")
        
except Exception as e:
    print(f"❌ 错误: {e}")

print("\n" + "="*80)
print("📋 诊断建议:")
print("="*80)
print("""
如果EdgeAware输出与标准模型不同：
  
  原因1: _predict_once返回格式错误
  解决: 检查 ultralytics/nn/tasks.py 的 _predict_once 方法
  
  原因2: 双检测头输出处理错误
  解决: 检查 DetectionModel.forward 和 loss 方法
  
  原因3: OptimizedGSCNN_edge输出维度错误
  解决: 检查 OptimizedGSCNN_edge.forward 返回值
  
快速解决方案:
  暂时使用简化的EdgeAware配置（禁用FT分支）
""")


"""
诊断EdgeAware模型的前向传播问题
"""
import torch
from ultralytics import YOLO

print("="*80)
print("🔍 EdgeAware模型诊断")
print("="*80)

# 测试1: 标准YOLOv8n
print("\n[测试1] 标准YOLOv8n模型前向传播")
print("-"*80)
try:
    model_std = YOLO('yolov8n.yaml', task='detect')
    model_std.model.eval()
    
    # 创建假输入
    x = torch.randn(1, 3, 640, 640)
    
    with torch.no_grad():
        output_std = model_std.model(x)
    
    print(f"✅ 标准模型输出:")
    if isinstance(output_std, (list, tuple)):
        print(f"  类型: {type(output_std)}, 长度: {len(output_std)}")
        for i, out in enumerate(output_std):
            if isinstance(out, torch.Tensor):
                print(f"  output[{i}]: shape={out.shape}")
            elif isinstance(out, (list, tuple)):
                print(f"  output[{i}]: list长度={len(out)}")
                for j, o in enumerate(out):
                    if isinstance(o, torch.Tensor):
                        print(f"    [{j}]: shape={o.shape}")
    else:
        print(f"  shape: {output_std.shape}")
        
except Exception as e:
    print(f"❌ 标准模型错误: {e}")
    import traceback
    traceback.print_exc()

# 测试2: EdgeAware模型
print("\n[测试2] EdgeAware模型前向传播")
print("-"*80)
try:
    model_edge = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
    model_edge.model.eval()
    
    # 创建假输入
    x = torch.randn(1, 3, 640, 640)
    
    with torch.no_grad():
        output_edge = model_edge.model(x)
    
    print(f"✅ EdgeAware模型输出:")
    if isinstance(output_edge, (list, tuple)):
        print(f"  类型: {type(output_edge)}, 长度: {len(output_edge)}")
        for i, out in enumerate(output_edge):
            if isinstance(out, torch.Tensor):
                print(f"  output[{i}]: shape={out.shape}")
            elif isinstance(out, (list, tuple)):
                print(f"  output[{i}]: list长度={len(out)}")
                for j, o in enumerate(out):
                    if isinstance(o, torch.Tensor):
                        print(f"    [{j}]: shape={o.shape}")
    else:
        print(f"  shape: {output_edge.shape}")
        
except Exception as e:
    print(f"❌ EdgeAware模型错误: {e}")
    import traceback
    traceback.print_exc()

# 测试3: 检查模型的检测头
print("\n[测试3] 检查模型检测头配置")
print("-"*80)
try:
    model_edge = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
    
    print("EdgeAware模型结构（最后10层）:")
    for i, (name, module) in enumerate(list(model_edge.model.named_modules())[-10:]):
        print(f"  {name}: {module.__class__.__name__}")
        
except Exception as e:
    print(f"❌ 错误: {e}")

print("\n" + "="*80)
print("📋 诊断建议:")
print("="*80)
print("""
如果EdgeAware输出与标准模型不同：
  
  原因1: _predict_once返回格式错误
  解决: 检查 ultralytics/nn/tasks.py 的 _predict_once 方法
  
  原因2: 双检测头输出处理错误
  解决: 检查 DetectionModel.forward 和 loss 方法
  
  原因3: OptimizedGSCNN_edge输出维度错误
  解决: 检查 OptimizedGSCNN_edge.forward 返回值
  
快速解决方案:
  暂时使用简化的EdgeAware配置（禁用FT分支）
""")

