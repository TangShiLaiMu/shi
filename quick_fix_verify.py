#!/usr/bin/env python3
"""
快速验证修复
"""

import torch
from ultralytics import YOLO

print("=" * 80)
print("🔍 验证双头输出修复")
print("=" * 80)

# 加载模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')

# 训练模式测试
model.model.train()
x = torch.randn(2, 3, 640, 640)

print(f"\n模型训练状态: {model.model.training}")

with torch.no_grad():
    output = model.model._predict_once(x)

print(f"\n训练模式输出:")
print(f"  类型: {type(output)}")

if isinstance(output, list):
    print(f"  ✅ list, 长度={len(output)}")
    
    if len(output) == 6:
        print(f"  ✅ 双头输出正确!")
        
        # 检查每个输出的形状
        for i, o in enumerate(output):
            if isinstance(o, torch.Tensor):
                print(f"     [{i}]: shape={o.shape}")
        
        print("\n" + "=" * 80)
        print("🎉 修复成功！傅里叶损失应该不再为0！")
        print("=" * 80)
        print("\n现在可以训练了：python3 train_edgeaware_dual_fixed.py")
    else:
        print(f"  ❌ 长度错误: {len(output)} (预期6)")
else:
    print(f"  ❌ 类型错误: {type(output)}")

print("=" * 80)



