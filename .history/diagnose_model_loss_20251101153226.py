#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
诊断YOLOv8-EdgeAware模型的损失计算问题
"""

import torch
from ultralytics import YOLO
from pathlib import Path

print("="*80)
print("🔍 诊断模型和损失函数")
print("="*80)

# 1. 加载模型
print("\n1. 加载模型")
try:
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
    print(f"   ✅ 模型加载成功")
    print(f"   模型类型: {type(model.model)}")
except Exception as e:
    print(f"   ❌ 模型加载失败: {e}")
    exit(1)

# 2. 检查模型结构
print("\n2. 检查模型结构")
print(f"   总层数: {len(model.model.model)}")

# 找出所有检测头
detect_heads = []
for i, m in enumerate(model.model.model):
    module_name = m.__class__.__name__
    if 'Detect' in module_name or 'FTInfer' in module_name:
        detect_heads.append((i, module_name, m))
        print(f"   层{i}: {module_name}")
        if hasattr(m, 'nc'):
            print(f"      nc (类别数): {m.nc}")
        if hasattr(m, 'stride'):
            print(f"      stride: {m.stride}")
        if hasattr(m, 'nl'):
            print(f"      nl (检测层数): {m.nl}")
        if hasattr(m, 'reg_max'):
            print(f"      reg_max: {m.reg_max}")

print(f"\n   检测头总数: {len(detect_heads)}")

# 3. 检查模型的task和head属性
print("\n3. 检查模型属性")
if hasattr(model.model, 'task'):
    print(f"   task: {model.model.task}")
if hasattr(model.model, 'names'):
    print(f"   names: {model.model.names}")
if hasattr(model.model, 'nc'):
    print(f"   nc: {model.model.nc}")

# 4. 测试前向传播
print("\n4. 测试前向传播（训练模式）")
model.model.train()
x = torch.randn(2, 3, 640, 640)  # batch=2

try:
    with torch.no_grad():
        output = model.model(x)
    
    print(f"   输出类型: {type(output)}")
    
    if isinstance(output, (list, tuple)):
        print(f"   输出数量: {len(output)}")
        for i, out in enumerate(output):
            if isinstance(out, torch.Tensor):
                print(f"   输出{i}: shape={out.shape}, dtype={out.dtype}")
            elif isinstance(out, (list, tuple)):
                print(f"   输出{i}: 列表长度={len(out)}")
                for j, sub_out in enumerate(out):
                    if isinstance(sub_out, torch.Tensor):
                        print(f"      子输出{j}: shape={sub_out.shape}")
    elif isinstance(output, torch.Tensor):
        print(f"   输出: shape={output.shape}, dtype={output.dtype}")
    
except Exception as e:
    print(f"   ❌ 前向传播失败: {e}")
    import traceback
    traceback.print_exc()

# 5. 检查损失函数
print("\n5. 检查损失函数")
if hasattr(model.model, 'loss'):
    print(f"   损失函数: {type(model.model.loss)}")
    print(f"   损失函数类: {model.model.loss.__class__.__name__}")
    
    # 检查损失函数的nc
    if hasattr(model.model.loss, 'nc'):
        print(f"   loss.nc: {model.model.loss.nc}")
else:
    print(f"   ⚠️  模型没有loss属性")

# 6. 检查配置文件
print("\n6. 检查配置文件")
config_file = Path('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
if config_file.exists():
    import yaml
    with open(config_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    print(f"   nc: {config.get('nc', 'N/A')}")
    print(f"   ft_coef: {config.get('ft_coef', 'N/A')}")
    
    # 检查head配置
    if 'head' in config:
        print(f"\n   Head配置（最后5层）:")
        for i, layer in enumerate(config['head'][-5:], len(config['head'])-5):
            print(f"      层{i}: {layer}")

# 7. 模拟一个batch的损失计算
print("\n7. 模拟损失计算")
try:
    # 创建假的batch数据
    batch = {
        'img': torch.randn(2, 3, 640, 640),
        'cls': torch.tensor([[0], [1]]),  # 2个样本，每个1个目标
        'bboxes': torch.tensor([
            [[0.5, 0.5, 0.2, 0.2]],  # 样本0的bbox
            [[0.3, 0.3, 0.1, 0.1]]   # 样本1的bbox
        ]),
        'batch_idx': torch.tensor([0, 1]),
    }
    
    print(f"   batch['img']: {batch['img'].shape}")
    print(f"   batch['cls']: {batch['cls'].shape}")
    print(f"   batch['bboxes']: {batch['bboxes'].shape}")
    
    model.model.train()
    
    # 前向传播
    preds = model.model(batch['img'])
    print(f"   预测输出: {type(preds)}")
    
    if isinstance(preds, (list, tuple)):
        print(f"   预测数量: {len(preds)}")
        for i, pred in enumerate(preds):
            if isinstance(pred, torch.Tensor):
                print(f"      pred{i}: {pred.shape}")
            elif isinstance(pred, (list, tuple)):
                print(f"      pred{i}: 列表长度={len(pred)}")
    
    # 尝试计算损失
    if hasattr(model.model, 'loss'):
        try:
            loss, loss_items = model.model.loss(preds, batch)
            print(f"\n   ✅ 损失计算成功")
            print(f"   总损失: {loss.item():.4f}")
            if loss_items is not None:
                print(f"   损失明细: {loss_items}")
        except Exception as e:
            print(f"   ❌ 损失计算失败: {e}")
            import traceback
            traceback.print_exc()
    
except Exception as e:
    print(f"   ❌ 模拟失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*80)
print("诊断完成")
print("="*80)


# -*- coding: utf-8 -*-
"""
诊断YOLOv8-EdgeAware模型的损失计算问题
"""

import torch
from ultralytics import YOLO
from pathlib import Path

print("="*80)
print("🔍 诊断模型和损失函数")
print("="*80)

# 1. 加载模型
print("\n1. 加载模型")
try:
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
    print(f"   ✅ 模型加载成功")
    print(f"   模型类型: {type(model.model)}")
except Exception as e:
    print(f"   ❌ 模型加载失败: {e}")
    exit(1)

# 2. 检查模型结构
print("\n2. 检查模型结构")
print(f"   总层数: {len(model.model.model)}")

# 找出所有检测头
detect_heads = []
for i, m in enumerate(model.model.model):
    module_name = m.__class__.__name__
    if 'Detect' in module_name or 'FTInfer' in module_name:
        detect_heads.append((i, module_name, m))
        print(f"   层{i}: {module_name}")
        if hasattr(m, 'nc'):
            print(f"      nc (类别数): {m.nc}")
        if hasattr(m, 'stride'):
            print(f"      stride: {m.stride}")
        if hasattr(m, 'nl'):
            print(f"      nl (检测层数): {m.nl}")
        if hasattr(m, 'reg_max'):
            print(f"      reg_max: {m.reg_max}")

print(f"\n   检测头总数: {len(detect_heads)}")

# 3. 检查模型的task和head属性
print("\n3. 检查模型属性")
if hasattr(model.model, 'task'):
    print(f"   task: {model.model.task}")
if hasattr(model.model, 'names'):
    print(f"   names: {model.model.names}")
if hasattr(model.model, 'nc'):
    print(f"   nc: {model.model.nc}")

# 4. 测试前向传播
print("\n4. 测试前向传播（训练模式）")
model.model.train()
x = torch.randn(2, 3, 640, 640)  # batch=2

try:
    with torch.no_grad():
        output = model.model(x)
    
    print(f"   输出类型: {type(output)}")
    
    if isinstance(output, (list, tuple)):
        print(f"   输出数量: {len(output)}")
        for i, out in enumerate(output):
            if isinstance(out, torch.Tensor):
                print(f"   输出{i}: shape={out.shape}, dtype={out.dtype}")
            elif isinstance(out, (list, tuple)):
                print(f"   输出{i}: 列表长度={len(out)}")
                for j, sub_out in enumerate(out):
                    if isinstance(sub_out, torch.Tensor):
                        print(f"      子输出{j}: shape={sub_out.shape}")
    elif isinstance(output, torch.Tensor):
        print(f"   输出: shape={output.shape}, dtype={output.dtype}")
    
except Exception as e:
    print(f"   ❌ 前向传播失败: {e}")
    import traceback
    traceback.print_exc()

# 5. 检查损失函数
print("\n5. 检查损失函数")
if hasattr(model.model, 'loss'):
    print(f"   损失函数: {type(model.model.loss)}")
    print(f"   损失函数类: {model.model.loss.__class__.__name__}")
    
    # 检查损失函数的nc
    if hasattr(model.model.loss, 'nc'):
        print(f"   loss.nc: {model.model.loss.nc}")
else:
    print(f"   ⚠️  模型没有loss属性")

# 6. 检查配置文件
print("\n6. 检查配置文件")
config_file = Path('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
if config_file.exists():
    import yaml
    with open(config_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    print(f"   nc: {config.get('nc', 'N/A')}")
    print(f"   ft_coef: {config.get('ft_coef', 'N/A')}")
    
    # 检查head配置
    if 'head' in config:
        print(f"\n   Head配置（最后5层）:")
        for i, layer in enumerate(config['head'][-5:], len(config['head'])-5):
            print(f"      层{i}: {layer}")

# 7. 模拟一个batch的损失计算
print("\n7. 模拟损失计算")
try:
    # 创建假的batch数据
    batch = {
        'img': torch.randn(2, 3, 640, 640),
        'cls': torch.tensor([[0], [1]]),  # 2个样本，每个1个目标
        'bboxes': torch.tensor([
            [[0.5, 0.5, 0.2, 0.2]],  # 样本0的bbox
            [[0.3, 0.3, 0.1, 0.1]]   # 样本1的bbox
        ]),
        'batch_idx': torch.tensor([0, 1]),
    }
    
    print(f"   batch['img']: {batch['img'].shape}")
    print(f"   batch['cls']: {batch['cls'].shape}")
    print(f"   batch['bboxes']: {batch['bboxes'].shape}")
    
    model.model.train()
    
    # 前向传播
    preds = model.model(batch['img'])
    print(f"   预测输出: {type(preds)}")
    
    if isinstance(preds, (list, tuple)):
        print(f"   预测数量: {len(preds)}")
        for i, pred in enumerate(preds):
            if isinstance(pred, torch.Tensor):
                print(f"      pred{i}: {pred.shape}")
            elif isinstance(pred, (list, tuple)):
                print(f"      pred{i}: 列表长度={len(pred)}")
    
    # 尝试计算损失
    if hasattr(model.model, 'loss'):
        try:
            loss, loss_items = model.model.loss(preds, batch)
            print(f"\n   ✅ 损失计算成功")
            print(f"   总损失: {loss.item():.4f}")
            if loss_items is not None:
                print(f"   损失明细: {loss_items}")
        except Exception as e:
            print(f"   ❌ 损失计算失败: {e}")
            import traceback
            traceback.print_exc()
    
except Exception as e:
    print(f"   ❌ 模拟失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*80)
print("诊断完成")
print("="*80)

