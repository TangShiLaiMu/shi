#!/usr/bin/env python3
"""
调试傅里叶预测为空的问题
"""

import torch
from ultralytics import YOLO

print("=" * 80)
print("🔍 调试傅里叶预测")
print("=" * 80)

# 加载模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')

# 检查模型结构
print("\n[模型结构]")
print("-" * 80)

detect_modules = []
ftinfer_modules = []

for i, m in enumerate(model.model.model):
    name = m.__class__.__name__
    if name == 'Detect':
        detect_modules.append((i, m))
        print(f"  索引 {i}: {name}")
    elif name == 'FTInfer':
        ftinfer_modules.append((i, m))
        print(f"  索引 {i}: {name}")

print(f"\nDetect模块数量: {len(detect_modules)}")
print(f"FTInfer模块数量: {len(ftinfer_modules)}")

if len(detect_modules) == 0 or len(ftinfer_modules) == 0:
    print("\n❌ 错误：模型没有双检测头！")
    exit(1)

# 测试前向传播
print("\n[前向传播测试]")
print("-" * 80)

x = torch.randn(2, 3, 640, 640)  # batch=2

# 训练模式
model.model.train()
print(f"模型状态: training={model.model.training}")

with torch.no_grad():
    # 直接调用模型
    output_full = model.model(x)
    print(f"\nmodel(x) 输出:")
    print(f"  类型: {type(output_full)}")
    if isinstance(output_full, list):
        print(f"  长度: {len(output_full)}")
        for i, o in enumerate(output_full[:6]):
            if isinstance(o, torch.Tensor):
                print(f"  [{i}]: shape={o.shape}")
    
    # 调用 _predict_once
    output_once = model.model._predict_once(x)
    print(f"\n_predict_once(x) 输出:")
    print(f"  类型: {type(output_once)}")
    if isinstance(output_once, list):
        print(f"  长度: {len(output_once)}")
        for i, o in enumerate(output_once[:6]):
            if isinstance(o, torch.Tensor):
                print(f"  [{i}]: shape={o.shape}")
    
    # 检查是否相同
    if isinstance(output_full, list) and isinstance(output_once, list):
        if len(output_full) == len(output_once):
            print(f"\n✅ 两种调用返回的长度相同: {len(output_full)}")
        else:
            print(f"\n❌ 长度不同: model(x)={len(output_full)}, _predict_once(x)={len(output_once)}")

# 手动调用每个检测头
print("\n[手动调用检测头]")
print("-" * 80)

# 构造假的特征图输入（模拟主干网络输出）
# 假设输入经过主干后是3个尺度：80x80, 40x40, 20x20
fake_feats = [
    torch.randn(2, 256, 80, 80),  # P3
    torch.randn(2, 512, 40, 40),  # P4
    torch.randn(2, 512, 20, 20),  # P5
]

# 调用Detect头
detect_module = detect_modules[0][1]
print(f"\n调用 Detect 头...")
detect_output = detect_module(fake_feats)
print(f"  输出类型: {type(detect_output)}")
if isinstance(detect_output, (list, tuple)):
    print(f"  长度: {len(detect_output)}")
    for i, o in enumerate(detect_output):
        if isinstance(o, torch.Tensor):
            print(f"  [{i}]: shape={o.shape}")
        elif isinstance(o, list):
            print(f"  [{i}]: list, len={len(o)}")

# 调用FTInfer头
ftinfer_module = ftinfer_modules[0][1]
print(f"\n调用 FTInfer 头...")
ftinfer_output = ftinfer_module(fake_feats)
print(f"  输出类型: {type(ftinfer_output)}")
if isinstance(ftinfer_output, (list, tuple)):
    print(f"  长度: {len(ftinfer_output)}")
    for i, o in enumerate(ftinfer_output):
        if isinstance(o, torch.Tensor):
            print(f"  [{i}]: shape={o.shape}")
        elif isinstance(o, list):
            print(f"  [{i}]: list, len={len(o)}")

# 总结
print("\n" + "=" * 80)
print("诊断结果")
print("=" * 80)

if isinstance(output_once, list) and len(output_once) == 6:
    print("✅ _predict_once 返回6个输出")
    print("✅ 双头模型工作正常！")
    print("\n可以开始训练了！")
elif isinstance(output_once, list) and len(output_once) == 3:
    print("❌ _predict_once 只返回3个输出")
    print("   原因：可能只返回了 Detect 头的输出")
    print("   解决：检查 BaseModel._predict_once 的逻辑")
else:
    print(f"❌ _predict_once 返回异常: {type(output_once)}")
    print("   需要检查代码")

print("=" * 80)



