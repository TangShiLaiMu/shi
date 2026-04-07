#!/usr/bin/env python3
"""
深度分析stride计算过程
"""

import torch
from ultralytics import YOLO

print("=" * 80)
print("深度分析Stride计算Bug")
print("=" * 80)

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-Fourier-SharedNeck.yaml')
model_obj = model.model

print("\n1. 模型结构分析")
print("-" * 80)

# 查找检测模块
detect_modules = []
for i, m in enumerate(model_obj.model):
    if m.__class__.__name__ in ['Detect', 'FTInfer', 'Segment', 'Pose', 'OBB']:
        detect_modules.append((i, m))
        print(f"  层{i}: {m.__class__.__name__}")
        print(f"    当前stride: {m.stride}")
        if hasattr(m, 'cv2'):
            print(f"    cv2 (bbox head) 层数: {len(m.cv2)}")
        if hasattr(m, 'cv3'):
            print(f"    cv3 (cls head) 层数: {len(m.cv3)}")

print("\n2. 模拟stride计算过程")
print("-" * 80)

# 模拟tasks.py中的计算
s = 256  # 2x min stride
ch = 3   # RGB channels

print(f"\n  输入参数:")
print(f"    s (img_size): {s}")
print(f"    ch (channels): {ch}")

# 获取最后一个检测模块
if detect_modules:
    last_idx, last_m = detect_modules[-1]
    print(f"\n  最后一个检测模块:")
    print(f"    层{last_idx}: {last_m.__class__.__name__}")
    print(f"    类型: {type(last_m)}")
    print(f"    是否是Segment/Pose/OBB: {isinstance(last_m, (torch.nn.Module,))}")  # 占位符

# 定义forward函数（模仿tasks.py:452）
print(f"\n3. Forward函数定义")
print("-" * 80)

from ultralytics.nn.modules.head import Segment, Pose
try:
    from ultralytics.nn.modules.head import OBB
except:
    class OBB:
        pass

is_special = isinstance(last_m, (Segment, Pose, OBB))
print(f"  last_m是否是特殊类型 (Segment/Pose/OBB): {is_special}")

if is_special:
    forward = lambda x: model_obj.forward(x)[0]
    print(f"  forward定义: lambda x: model.forward(x)[0]")
else:
    forward = lambda x: model_obj.forward(x)
    print(f"  forward定义: lambda x: model.forward(x)")

# 执行forward
print(f"\n4. 执行Forward")
print("-" * 80)

model_obj.eval()
dummy_input = torch.zeros(1, ch, s, s)
print(f"  输入shape: {dummy_input.shape}")

outputs = forward(dummy_input)
print(f"\n  输出类型: {type(outputs)}")

if isinstance(outputs, (list, tuple)):
    print(f"  输出数量: {len(outputs)}")
    for i, out in enumerate(outputs):
        print(f"    Output {i}: {out.shape}")
        print(f"      shape[-2] (H): {out.shape[-2]}")
        print(f"      stride计算: {s} / {out.shape[-2]} = {s / out.shape[-2]:.4f}")
else:
    print(f"  输出shape: {outputs.shape}")
    print(f"    shape[-2] (H): {outputs.shape[-2]}")
    print(f"    stride计算: {s} / {outputs.shape[-2]} = {s / outputs.shape[-2]:.4f}")

# 计算stride_tensor（模仿tasks.py:457）
print(f"\n5. 计算stride_tensor")
print("-" * 80)

try:
    if isinstance(outputs, (list, tuple)):
        stride_list = [s / x.shape[-2] for x in outputs]
        print(f"  stride列表: {stride_list}")
        stride_tensor = torch.tensor(stride_list)
        print(f"  stride_tensor: {stride_tensor}")
        print(f"  stride_tensor.shape: {stride_tensor.shape}")
    else:
        stride_val = s / outputs.shape[-2]
        print(f"  stride值: {stride_val}")
        stride_tensor = torch.tensor([stride_val])
        print(f"  stride_tensor: {stride_tensor}")
except Exception as e:
    print(f"  ❌ 计算失败: {e}")
    import traceback
    traceback.print_exc()

# 分析问题
print(f"\n6. 问题分析")
print("=" * 80)

if stride_tensor.numel() == 1:
    print(f"\n  ❌ stride只有1个值: {stride_tensor}")
    print(f"\n  可能的原因：")
    
    if not isinstance(outputs, (list, tuple)):
        print(f"  1. ✅ forward返回的不是list/tuple，而是单个tensor")
        print(f"     - 这是因为last_m不是Segment/Pose/OBB")
        print(f"     - forward = lambda x: model.forward(x)")
        print(f"     - 但model.forward(x)返回的可能被包装过")
    else:
        print(f"  1. ❌ forward返回了list/tuple，但只有1个元素")
        print(f"     - outputs长度: {len(outputs)}")
        
    print(f"\n  2. 检查model.forward的实际返回值:")
    
elif stride_tensor.numel() == 6:
    print(f"\n  ⚠️ stride有6个值: {stride_tensor}")
    print(f"  这包含了Detect的3个 + FTInfer的3个")
    print(f"  需要只取前3个（Detect的）")
    
elif stride_tensor.numel() == 3:
    print(f"\n  ✅ stride正确，有3个值: {stride_tensor}")

# 直接调用model.forward测试
print(f"\n7. 直接测试model.forward")
print("-" * 80)

raw_outputs = model_obj.forward(dummy_input)
print(f"  raw_outputs类型: {type(raw_outputs)}")

if isinstance(raw_outputs, (list, tuple)):
    print(f"  raw_outputs数量: {len(raw_outputs)}")
    for i, out in enumerate(raw_outputs):
        if isinstance(out, torch.Tensor):
            print(f"    Output {i}: {out.shape}")
        else:
            print(f"    Output {i}: {type(out)}")
else:
    print(f"  raw_outputs shape: {raw_outputs.shape if isinstance(raw_outputs, torch.Tensor) else 'N/A'}")

# 检查模型的__call__和forward的区别
print(f"\n8. 检查__call__ vs forward")
print("-" * 80)

call_outputs = model_obj(dummy_input)
print(f"  __call__输出类型: {type(call_outputs)}")
if isinstance(call_outputs, (list, tuple)):
    print(f"  __call__输出数量: {len(call_outputs)}")
    for i, out in enumerate(call_outputs):
        if isinstance(out, torch.Tensor):
            print(f"    Output {i}: {out.shape}")

# 总结
print(f"\n" + "=" * 80)
print(f"诊断总结")
print("=" * 80)

print(f"""
关键发现：
1. forward函数定义: {'取[0]' if is_special else '完整输出'}
2. 输出数量: {len(outputs) if isinstance(outputs, (list, tuple)) else 1}
3. stride_tensor值: {stride_tensor.tolist() if stride_tensor.numel() <= 10 else f'{stride_tensor.numel()}个值'}

问题根源：
""")

if stride_tensor.numel() == 1:
    print(f"stride只有1个值可能是因为：")
    print(f"- forward返回的是单个tensor而不是list")
    print(f"- 或者forward返回的list被某种方式处理了")
    print(f"- 需要检查BaseModel._predict_once中的forward调用")
elif stride_tensor.numel() == 6:
    print(f"stride有6个值（包含FTInfer），应该只取前3个")

print("\n" + "=" * 80)
