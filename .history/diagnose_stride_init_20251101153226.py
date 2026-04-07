#!/usr/bin/env python3
"""
诊断：stride初始化为什么失败
"""
import torch
from ultralytics.nn import tasks as tasks_module

# Monkey patch DetectionModel.__init__ 来捕获stride初始化过程
original_init = tasks_module.DetectionModel.__init__

def debug_init(self, cfg="yolov8n.yaml", ch=3, nc=None, verbose=True):
    """调试版__init__"""
    print(f"\n{'='*80}")
    print(f"🔍 DetectionModel.__init__ 开始")
    print(f"{'='*80}")
    print(f"  cfg: {cfg}")
    print(f"  ch: {ch}")
    print(f"  nc: {nc}")
    
    # 调用原始__init__
    try:
        original_init(self, cfg, ch, nc, verbose)
    except Exception as e:
        print(f"\n❌ __init__ 失败: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    print(f"\n{'='*80}")
    print(f"🔍 DetectionModel.__init__ 完成后检查")
    print(f"{'='*80}")
    
    # 检查所有检测头的stride
    for i, module in enumerate(self.model):
        if hasattr(module, 'stride'):
            print(f"  model[{i}] ({module.__class__.__name__}):")
            print(f"    stride: {module.stride}")
            if module.stride is not None and hasattr(module.stride, 'shape'):
                print(f"    stride shape: {module.stride.shape}")
                print(f"    stride sum: {module.stride.sum().item()}")
                if module.stride.sum() == 0:
                    print(f"    ⚠️  stride是全0！")
    
    print(f"{'='*80}\n")

tasks_module.DetectionModel.__init__ = debug_init

if __name__ == '__main__':
    from ultralytics import YOLO
    
    print("="*80)
    print("🔍 诊断stride初始化")
    print("="*80)
    
    try:
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
        print("\n✅ 模型创建成功")
    except Exception as e:
        print(f"\n❌ 模型创建失败: {e}")
        import traceback
        traceback.print_exc()


"""
诊断：stride初始化为什么失败
"""
import torch
from ultralytics.nn import tasks as tasks_module

# Monkey patch DetectionModel.__init__ 来捕获stride初始化过程
original_init = tasks_module.DetectionModel.__init__

def debug_init(self, cfg="yolov8n.yaml", ch=3, nc=None, verbose=True):
    """调试版__init__"""
    print(f"\n{'='*80}")
    print(f"🔍 DetectionModel.__init__ 开始")
    print(f"{'='*80}")
    print(f"  cfg: {cfg}")
    print(f"  ch: {ch}")
    print(f"  nc: {nc}")
    
    # 调用原始__init__
    try:
        original_init(self, cfg, ch, nc, verbose)
    except Exception as e:
        print(f"\n❌ __init__ 失败: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    print(f"\n{'='*80}")
    print(f"🔍 DetectionModel.__init__ 完成后检查")
    print(f"{'='*80}")
    
    # 检查所有检测头的stride
    for i, module in enumerate(self.model):
        if hasattr(module, 'stride'):
            print(f"  model[{i}] ({module.__class__.__name__}):")
            print(f"    stride: {module.stride}")
            if module.stride is not None and hasattr(module.stride, 'shape'):
                print(f"    stride shape: {module.stride.shape}")
                print(f"    stride sum: {module.stride.sum().item()}")
                if module.stride.sum() == 0:
                    print(f"    ⚠️  stride是全0！")
    
    print(f"{'='*80}\n")

tasks_module.DetectionModel.__init__ = debug_init

if __name__ == '__main__':
    from ultralytics import YOLO
    
    print("="*80)
    print("🔍 诊断stride初始化")
    print("="*80)
    
    try:
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
        print("\n✅ 模型创建成功")
    except Exception as e:
        print(f"\n❌ 模型创建失败: {e}")
        import traceback
        traceback.print_exc()

