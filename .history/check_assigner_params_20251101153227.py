#!/usr/bin/env python3
"""
快速检查当前AssignerV3参数是否已应用
"""
from ultralytics import YOLO
from ultralytics.utils import loss as loss_module

print("="*80)
print("🔍 检查TaskAlignedAssigner参数")
print("="*80)

# 创建模型（会触发损失函数初始化）
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')

# Monkey patch来捕获assigner参数
original_init = loss_module.v8DetectionLoss.__init__

def check_init(self, model_param, tal_topk=20, detect_only=False):
    original_init(self, model_param, tal_topk, detect_only)
    
    print(f"\n📊 当前TaskAlignedAssigner参数:")
    print(f"  topk: {self.assigner.topk}")
    print(f"  alpha: {self.assigner.alpha}")
    print(f"  beta: {self.assigner.beta}")
    print(f"  num_classes: {self.assigner.num_classes}")
    
    if self.assigner.topk >= 50:
        print(f"  ✅ 参数已更新为V3版本!")
    elif self.assigner.topk >= 30:
        print(f"  ⚠️  参数是V2版本，需要更新到V3")
    else:
        print(f"  ❌ 参数是默认版本，需要更新")
    
    print(f"\n💡 推荐参数（根据Instances情况选择）:")
    print(f"  V3（中等）: topk=50, alpha=0.2, beta=2.5")
    print(f"  V4（激进）: topk=100, alpha=0.1, beta=2.0")
    print(f"="*80)

loss_module.v8DetectionLoss.__init__ = check_init

# 触发一次前向传播来初始化损失函数
import torch
with torch.no_grad():
    dummy_input = torch.randn(1, 3, 640, 640)
    _ = model.model(dummy_input)

print("\n✅ 检查完成")


"""
快速检查当前AssignerV3参数是否已应用
"""
from ultralytics import YOLO
from ultralytics.utils import loss as loss_module

print("="*80)
print("🔍 检查TaskAlignedAssigner参数")
print("="*80)

# 创建模型（会触发损失函数初始化）
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')

# Monkey patch来捕获assigner参数
original_init = loss_module.v8DetectionLoss.__init__

def check_init(self, model_param, tal_topk=20, detect_only=False):
    original_init(self, model_param, tal_topk, detect_only)
    
    print(f"\n📊 当前TaskAlignedAssigner参数:")
    print(f"  topk: {self.assigner.topk}")
    print(f"  alpha: {self.assigner.alpha}")
    print(f"  beta: {self.assigner.beta}")
    print(f"  num_classes: {self.assigner.num_classes}")
    
    if self.assigner.topk >= 50:
        print(f"  ✅ 参数已更新为V3版本!")
    elif self.assigner.topk >= 30:
        print(f"  ⚠️  参数是V2版本，需要更新到V3")
    else:
        print(f"  ❌ 参数是默认版本，需要更新")
    
    print(f"\n💡 推荐参数（根据Instances情况选择）:")
    print(f"  V3（中等）: topk=50, alpha=0.2, beta=2.5")
    print(f"  V4（激进）: topk=100, alpha=0.1, beta=2.0")
    print(f"="*80)

loss_module.v8DetectionLoss.__init__ = check_init

# 触发一次前向传播来初始化损失函数
import torch
with torch.no_grad():
    dummy_input = torch.randn(1, 3, 640, 640)
    _ = model.model(dummy_input)

print("\n✅ 检查完成")

