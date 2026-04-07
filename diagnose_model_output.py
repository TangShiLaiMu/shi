#!/usr/bin/env python3
"""
诊断模型输出：检查是否是双头模型，_predict_once返回了什么
"""

import torch
import sys

print("=" * 80)
print("🔍 YOLOv8-EdgeAware 模型输出诊断")
print("=" * 80)

# 1. 检查模型配置
print("\n1️⃣ 检查模型配置...")
print("-" * 80)

try:
    from ultralytics import YOLO
    
    # 加载模型（不训练，只检查架构）
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
    
    print(f"✅ 模型加载成功")
    print(f"   模型类型: {model.model.__class__.__name__}")
    
    # 2. 检查检测头
    print("\n2️⃣ 检查检测头...")
    print("-" * 80)
    
    detect_modules = []
    for i, m in enumerate(model.model.model):
        if m.__class__.__name__ in ('Detect', 'FTInfer'):
            detect_modules.append((i, m.__class__.__name__))
            print(f"   Layer {i}: {m.__class__.__name__}")
    
    print(f"\n   检测头总数: {len(detect_modules)}")
    
    if len(detect_modules) == 0:
        print("   ❌ 未找到检测头！")
        sys.exit(1)
    elif len(detect_modules) == 1:
        print(f"   ⚠️  单头模型：只有 {detect_modules[0][1]}")
    else:
        print(f"   ✅ 双头模型：{detect_modules}")
    
    # 3. 测试前向传播（训练模式）
    print("\n3️⃣ 测试前向传播（训练模式）...")
    print("-" * 80)
    
    model.model.train()  # 训练模式
    x = torch.randn(1, 3, 640, 640)
    
    with torch.no_grad():
        output = model.model._predict_once(x)
    
    if isinstance(output, list):
        print(f"   输出类型: list")
        print(f"   输出数量: {len(output)}")
        for i, o in enumerate(output[:6]):  # 只显示前6个
            if isinstance(o, torch.Tensor):
                print(f"   Output[{i}]: Tensor, shape={o.shape}")
            else:
                print(f"   Output[{i}]: {type(o)}")
    elif isinstance(output, tuple):
        print(f"   输出类型: tuple")
        print(f"   输出数量: {len(output)}")
        for i, o in enumerate(output):
            if isinstance(o, list):
                print(f"   Output[{i}]: list, len={len(o)}")
                for j, oo in enumerate(o[:3]):  # 只显示前3个
                    if isinstance(oo, torch.Tensor):
                        print(f"     [{j}]: Tensor, shape={oo.shape}")
            elif isinstance(o, torch.Tensor):
                print(f"   Output[{i}]: Tensor, shape={o.shape}")
            else:
                print(f"   Output[{i}]: {type(o)}")
    elif isinstance(output, torch.Tensor):
        print(f"   输出类型: Tensor")
        print(f"   输出形状: {output.shape}")
    else:
        print(f"   输出类型: {type(output)}")
    
    # 4. 判断结果
    print("\n4️⃣ 诊断结果...")
    print("-" * 80)
    
    if len(detect_modules) >= 2:
        if isinstance(output, list) and len(output) == 6:
            print("   ✅ 双头模型 + 正确返回6个输出")
            print("   ✅ _predict_once 修复成功！")
        elif isinstance(output, list) and len(output) == 3:
            print("   ❌ 双头模型但只返回3个输出")
            print("   ❌ _predict_once 修复未生效！")
            print("\n   可能原因：")
            print("   1. tasks.py 修改未保存")
            print("   2. Python使用了旧的缓存")
            print("   3. 需要重新安装：pip install -e .")
        elif isinstance(output, tuple):
            print("   ⚠️  _predict_once 返回 tuple（推理模式）")
            print("   ⚠️  训练时应该返回 list")
            print("\n   说明：")
            print("   - 推理模式(eval): Detect.forward 返回 (y, x) tuple")
            print("   - 训练模式(train): Detect.forward 返回 x list")
            print("   - 需要在训练模式下测试")
        else:
            print(f"   ⚠️  双头模型但输出异常：{type(output)}, len={len(output) if isinstance(output, (list, tuple)) else 'N/A'}")
    else:
        print(f"   ⚠️  这是单头模型，不应该有傅里叶损失")
        print(f"   请使用 yolov8-EdgeAware.yaml（双头）而不是 yolov8-EdgeAware-FIXED.yaml（单头）")
    
    # 5. 检查损失函数
    print("\n5️⃣ 检查损失函数...")
    print("-" * 80)
    
    criterion = model.model.init_criterion()
    print(f"   损失函数类型: {criterion.__class__.__name__}")
    
    if 'Fourier' in criterion.__class__.__name__:
        print("   ✅ 使用傅里叶损失函数")
    else:
        print("   ⚠️  使用标准损失函数（不计算傅里叶损失）")
    
    print("\n" + "=" * 80)
    print("诊断完成！")
    print("=" * 80)
    
except Exception as e:
    print(f"\n❌ 诊断失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

