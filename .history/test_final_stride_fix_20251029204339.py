#!/usr/bin/env python3
"""
最终测试：验证stride修复
"""
from ultralytics import YOLO
import torch

print("="*80)
print("🧪 测试stride初始化修复")
print("="*80)

# 1. 创建模型并检查stride
print("\n📊 步骤1：创建模型")
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')

print("\n📊 步骤2：检查所有检测头的stride")
for i, module in enumerate(model.model.model):
    if hasattr(module, 'stride'):
        print(f"  model[{i}] ({module.__class__.__name__}):")
        print(f"    stride: {module.stride}")
        if module.stride is not None:
            stride_sum = module.stride.sum().item()
            print(f"    stride sum: {stride_sum}")
            if stride_sum == 0:
                print(f"    ❌ stride是全0！")
            else:
                print(f"    ✅ stride正常")
        else:
            print(f"    ❌ stride是None！")

print("\n📊 步骤3：检查损失函数的stride")
# 触发一次训练来创建损失函数
from ultralytics.utils import loss as loss_module

# Monkey patch来检查stride
original_init = loss_module.v8DetectionLoss.__init__

def check_stride_init(self, model, tal_topk=20, detect_only=False):
    original_init(self, model, tal_topk, detect_only)
    print(f"\n📊 v8DetectionLoss初始化后:")
    print(f"  self.stride: {self.stride}")
    if self.stride is not None:
        stride_sum = self.stride.sum().item()
        print(f"  stride sum: {stride_sum}")
        if stride_sum == 0:
            print(f"  ❌ 损失函数的stride是全0！")
        else:
            print(f"  ✅ 损失函数的stride正常")
    else:
        print(f"  ❌ 损失函数的stride是None！")

loss_module.v8DetectionLoss.__init__ = check_stride_init

print("\n📊 步骤4：运行一个epoch测试")
try:
    results = model.train(
        data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
        epochs=1,
        batch=4,
        imgsz=640,
        device=0,
        workers=2,
        name='test_final_stride_fix',
        verbose=True,
        exist_ok=True,
        
        mosaic=0.0,
        scale=0.0,
    )
    print("\n✅ 训练成功完成！")
except KeyboardInterrupt:
    print("\n⚠️  手动中断")
except Exception as e:
    print(f"\n❌ 训练错误: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*80)
print("💡 诊断总结:")
print("  - 如果所有stride都正常（非0），说明修复成功")
print("  - 如果训练时出现box_loss>0，说明问题完全解决")
print("="*80)

