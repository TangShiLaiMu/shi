#!/usr/bin/env python3
"""
深度分析stride计算只有1个值的根本原因
"""

import torch
from ultralytics import YOLO

print("=" * 80)
print("🔍 深度分析stride计算bug")
print("=" * 80)

# 加载模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-Fourier-SharedNeck.yaml')
model = model.model

print("\n1. 模型结构分析")
print("-" * 80)

# 查找所有检测模块
detect_modules = []
for i, m in enumerate(model.model):
    if m.__class__.__name__ in ('Detect', 'Segment', 'Pose', 'OBB', 'FTInfer'):
        detect_modules.append((i, m))
        print(f"   层{i}: {m.__class__.__name__}, stride={m.stride}")

print(f"\n   总共{len(detect_modules)}个检测模块")
print(f"   最后一个: 层{detect_modules[-1][0]}, {detect_modules[-1][1].__class__.__name__}")

# 分析forward函数
print("\n2. Forward函数分析")
print("-" * 80)

last_idx, last_m = detect_modules[-1]
print(f"   last_m类型: {last_m.__class__.__name__}")
print(f"   是否为Segment/Pose/OBB: {isinstance(last_m, (torch.nn.Module.__class__,))}")

# 创建forward lambda
from ultralytics.nn.modules.head import Segment, Pose
try:
    from ultralytics.nn.modules.head import OBB
except:
    OBB = type(None)  # 如果不存在

is_special = isinstance(last_m, (Segment, Pose, OBB))
print(f"   isinstance(last_m, (Segment, Pose, OBB)): {is_special}")

if is_special:
    forward = lambda x: model.forward(x)[0]
    print("   forward定义: lambda x: model.forward(x)[0]  # 只取第一个输出")
else:
    forward = lambda x: model.forward(x)
    print("   forward定义: lambda x: model.forward(x)  # 返回所有输出")

# 测试forward输出
print("\n3. 测试forward输出")
print("-" * 80)

dummy_input = torch.zeros(1, 3, 256, 256)
model.eval()

outputs = forward(dummy_input)
print(f"   forward输出类型: {type(outputs)}")

if isinstance(outputs, (list, tuple)):
    print(f"   输出数量: {len(outputs)}")
    for i, out in enumerate(outputs):
        print(f"   Output {i}: {out.shape}")
else:
    print(f"   输出shape: {outputs.shape}")

# 分析stride计算
print("\n4. 分析stride计算逻辑")
print("-" * 80)

s = 256
print(f"   输入尺寸: {s}x{s}")

if isinstance(outputs, (list, tuple)):
    stride_values = []
    for i, x in enumerate(outputs):
        if len(x.shape) >= 2:
            h = x.shape[-2]
            stride_val = s / h
            stride_values.append(stride_val)
            print(f"   Output {i}: shape={x.shape}, h={h}, stride={stride_val}")
    
    print(f"\n   所有stride值: {stride_values}")
    print(f"   预期stride: [8.0, 16.0, 32.0]")
    
    # 检查问题
    if len(stride_values) == 1:
        print(f"\n   ❌ 问题：只计算了1个stride值！")
        print(f"      原因：forward可能返回了错误的输出")
    elif len(stride_values) == 6:
        print(f"\n   ⚠️  问题：计算了6个stride值（包括FTInfer）")
        print(f"      应该只计算Detect的前3个")
    elif len(stride_values) == 3:
        print(f"\n   ✅ 正确：计算了3个stride值")
else:
    print(f"   ❌ 问题：forward返回的不是列表！")

# 检查self.forward的实现
print("\n5. 检查self.forward实现")
print("-" * 80)

print("   查看model.forward的代码...")
import inspect
forward_code = inspect.getsource(model.forward)
print(f"   forward方法定义：")
for line in forward_code.split('\n')[:20]:
    print(f"      {line}")

# 尝试直接调用predict
print("\n6. 测试_predict_once")
print("-" * 80)

try:
    pred_outputs = model._predict_once(dummy_input)
    print(f"   _predict_once输出类型: {type(pred_outputs)}")
    if isinstance(pred_outputs, (list, tuple)):
        print(f"   输出数量: {len(pred_outputs)}")
        for i, out in enumerate(pred_outputs):
            print(f"   Output {i}: {out.shape}")
except Exception as e:
    print(f"   ❌ 错误: {e}")

print("\n" + "=" * 80)
print("📝 诊断总结")
print("=" * 80)

print("""
可能的原因：
1. model.forward()返回的格式不是列表
2. forward lambda定义有问题
3. 在eval模式下，forward返回值格式不同
4. FTInfer作为last_m导致了特殊处理

建议的修复：
1. 明确指定只使用Detect头的输出计算stride
2. 使用detect_modules[0]（Detect头）而不是detect_modules[-1]（FTInfer）
3. 或者在stride计算中只取前3个输出
""")

