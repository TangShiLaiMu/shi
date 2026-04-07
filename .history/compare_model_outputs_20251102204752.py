#!/usr/bin/env python3
"""
对比完整EdgeAware和简化版EdgeAware的每一层输出
找出哪一层导致了输出范围异常
"""
import torch
from ultralytics import YOLO

print("="*80)
print("逐层对比EdgeAware模型")
print("="*80)

# 加载两个模型
print("\n加载模型...")
model_full = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
model_simple = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-Simple.yaml', task='detect')

model_full.model.train()
model_simple.model.train()

# 创建相同的输入
torch.manual_seed(42)
x = torch.randn(2, 3, 640, 640)

print(f"\n输入: {x.shape}, mean={x.mean():.4f}, std={x.std():.4f}")

# 逐层执行完整EdgeAware
print("\n" + "="*80)
print("完整EdgeAware - 逐层输出统计")
print("="*80)

x_full = x.clone()
y_full = []
problem_layer = None

for i, m in enumerate(model_full.model.model):
    # 获取输入
    if m.f != -1:
        if isinstance(m.f, int):
            x_full = y_full[m.f]
        else:
            x_full = [x_full if j == -1 else y_full[j] for j in m.f]
    
    # 前向传播
    try:
        x_full = m(x_full)
    except Exception as e:
        print(f"\n❌ Layer {i} ({m.__class__.__name__}) 执行失败: {e}")
        break
    
    # 统计
    if isinstance(x_full, torch.Tensor):
        print(f"Layer {i:2d} ({m.__class__.__name__:30s}): "
              f"shape={str(x_full.shape):25s} "
              f"min={x_full.min().item():7.3f} "
              f"max={x_full.max().item():7.3f} "
              f"mean={x_full.mean().item():7.3f} "
              f"std={x_full.std().item():6.3f}")
        
        # 检查异常
        if abs(x_full.mean()) < 0.01 and x_full.std() < 0.5:
            if problem_layer is None:
                problem_layer = i
                print(f"  ⚠️  可疑！输出范围过小，可能影响后续层")
    elif isinstance(x_full, (list, tuple)):
        print(f"Layer {i:2d} ({m.__class__.__name__:30s}): list/tuple, len={len(x_full)}")
        if len(x_full) > 0 and isinstance(x_full[0], torch.Tensor):
            for j, t in enumerate(x_full):
                print(f"  [{j}]: shape={str(t.shape):25s} "
                      f"min={t.min().item():7.3f} "
                      f"max={t.max().item():7.3f} "
                      f"mean={t.mean().item():7.3f}")
    
    y_full.append(x_full if m.i in model_full.model.save else None)
    
    # 只输出前15层（到检测头之前）
    if i >= 15:
        break

# 逐层执行简化版EdgeAware
print("\n" + "="*80)
print("简化版EdgeAware - 逐层输出统计（前10层）")
print("="*80)

x_simple = x.clone()
y_simple = []

for i, m in enumerate(model_simple.model.model):
    if i >= 10:
        break
    
    # 获取输入
    if m.f != -1:
        if isinstance(m.f, int):
            x_simple = y_simple[m.f]
        else:
            x_simple = [x_simple if j == -1 else y_simple[j] for j in m.f]
    
    # 前向传播
    try:
        x_simple = m(x_simple)
    except Exception as e:
        print(f"\n❌ Layer {i} 执行失败: {e}")
        break
    
    # 统计
    if isinstance(x_simple, torch.Tensor):
        print(f"Layer {i:2d} ({m.__class__.__name__:30s}): "
              f"shape={str(x_simple.shape):25s} "
              f"min={x_simple.min().item():7.3f} "
              f"max={x_simple.max().item():7.3f} "
              f"mean={x_simple.mean().item():7.3f} "
              f"std={x_simple.std().item():6.3f}")
    
    y_simple.append(x_simple if m.i in model_simple.model.save else None)

# 总结
print("\n" + "="*80)
print("诊断总结")
print("="*80)
if problem_layer is not None:
    print(f"\n⚠️  发现问题层: Layer {problem_layer} ({model_full.model.model[problem_layer].__class__.__name__})")
    print(f"   该层之后的输出范围明显变小")
    print(f"\n建议:")
    print(f"  1. 检查该层的初始化")
    print(f"  2. 检查该层是否使用了过度的归一化")
    print(f"  3. 考虑在该层后添加scale恢复机制")
else:
    print("\n✓ 前15层输出范围正常")
    print("  问题可能在于:")
    print("  1. FourierFittingLayer或EdgeFusion的累积效应")
    print("  2. 检测头的初始化")


对比完整EdgeAware和简化版EdgeAware的每一层输出
找出哪一层导致了输出范围异常
"""
import torch
from ultralytics import YOLO

print("="*80)
print("逐层对比EdgeAware模型")
print("="*80)

# 加载两个模型
print("\n加载模型...")
model_full = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
model_simple = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-Simple.yaml', task='detect')

model_full.model.train()
model_simple.model.train()

# 创建相同的输入
torch.manual_seed(42)
x = torch.randn(2, 3, 640, 640)

print(f"\n输入: {x.shape}, mean={x.mean():.4f}, std={x.std():.4f}")

# 逐层执行完整EdgeAware
print("\n" + "="*80)
print("完整EdgeAware - 逐层输出统计")
print("="*80)

x_full = x.clone()
y_full = []
problem_layer = None

for i, m in enumerate(model_full.model.model):
    # 获取输入
    if m.f != -1:
        if isinstance(m.f, int):
            x_full = y_full[m.f]
        else:
            x_full = [x_full if j == -1 else y_full[j] for j in m.f]
    
    # 前向传播
    try:
        x_full = m(x_full)
    except Exception as e:
        print(f"\n❌ Layer {i} ({m.__class__.__name__}) 执行失败: {e}")
        break
    
    # 统计
    if isinstance(x_full, torch.Tensor):
        print(f"Layer {i:2d} ({m.__class__.__name__:30s}): "
              f"shape={str(x_full.shape):25s} "
              f"min={x_full.min().item():7.3f} "
              f"max={x_full.max().item():7.3f} "
              f"mean={x_full.mean().item():7.3f} "
              f"std={x_full.std().item():6.3f}")
        
        # 检查异常
        if abs(x_full.mean()) < 0.01 and x_full.std() < 0.5:
            if problem_layer is None:
                problem_layer = i
                print(f"  ⚠️  可疑！输出范围过小，可能影响后续层")
    elif isinstance(x_full, (list, tuple)):
        print(f"Layer {i:2d} ({m.__class__.__name__:30s}): list/tuple, len={len(x_full)}")
        if len(x_full) > 0 and isinstance(x_full[0], torch.Tensor):
            for j, t in enumerate(x_full):
                print(f"  [{j}]: shape={str(t.shape):25s} "
                      f"min={t.min().item():7.3f} "
                      f"max={t.max().item():7.3f} "
                      f"mean={t.mean().item():7.3f}")
    
    y_full.append(x_full if m.i in model_full.model.save else None)
    
    # 只输出前15层（到检测头之前）
    if i >= 15:
        break

# 逐层执行简化版EdgeAware
print("\n" + "="*80)
print("简化版EdgeAware - 逐层输出统计（前10层）")
print("="*80)

x_simple = x.clone()
y_simple = []

for i, m in enumerate(model_simple.model.model):
    if i >= 10:
        break
    
    # 获取输入
    if m.f != -1:
        if isinstance(m.f, int):
            x_simple = y_simple[m.f]
        else:
            x_simple = [x_simple if j == -1 else y_simple[j] for j in m.f]
    
    # 前向传播
    try:
        x_simple = m(x_simple)
    except Exception as e:
        print(f"\n❌ Layer {i} 执行失败: {e}")
        break
    
    # 统计
    if isinstance(x_simple, torch.Tensor):
        print(f"Layer {i:2d} ({m.__class__.__name__:30s}): "
              f"shape={str(x_simple.shape):25s} "
              f"min={x_simple.min().item():7.3f} "
              f"max={x_simple.max().item():7.3f} "
              f"mean={x_simple.mean().item():7.3f} "
              f"std={x_simple.std().item():6.3f}")
    
    y_simple.append(x_simple if m.i in model_simple.model.save else None)

# 总结
print("\n" + "="*80)
print("诊断总结")
print("="*80)
if problem_layer is not None:
    print(f"\n⚠️  发现问题层: Layer {problem_layer} ({model_full.model.model[problem_layer].__class__.__name__})")
    print(f"   该层之后的输出范围明显变小")
    print(f"\n建议:")
    print(f"  1. 检查该层的初始化")
    print(f"  2. 检查该层是否使用了过度的归一化")
    print(f"  3. 考虑在该层后添加scale恢复机制")
else:
    print("\n✓ 前15层输出范围正常")
    print("  问题可能在于:")
    print("  1. FourierFittingLayer或EdgeFusion的累积效应")
    print("  2. 检测头的初始化")




对比完整EdgeAware和简化版EdgeAware的每一层输出
找出哪一层导致了输出范围异常
"""
import torch
from ultralytics import YOLO

print("="*80)
print("逐层对比EdgeAware模型")
print("="*80)

# 加载两个模型
print("\n加载模型...")
model_full = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
model_simple = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-Simple.yaml', task='detect')

model_full.model.train()
model_simple.model.train()

# 创建相同的输入
torch.manual_seed(42)
x = torch.randn(2, 3, 640, 640)

print(f"\n输入: {x.shape}, mean={x.mean():.4f}, std={x.std():.4f}")

# 逐层执行完整EdgeAware
print("\n" + "="*80)
print("完整EdgeAware - 逐层输出统计")
print("="*80)

x_full = x.clone()
y_full = []
problem_layer = None

for i, m in enumerate(model_full.model.model):
    # 获取输入
    if m.f != -1:
        if isinstance(m.f, int):
            x_full = y_full[m.f]
        else:
            x_full = [x_full if j == -1 else y_full[j] for j in m.f]
    
    # 前向传播
    try:
        x_full = m(x_full)
    except Exception as e:
        print(f"\n❌ Layer {i} ({m.__class__.__name__}) 执行失败: {e}")
        break
    
    # 统计
    if isinstance(x_full, torch.Tensor):
        print(f"Layer {i:2d} ({m.__class__.__name__:30s}): "
              f"shape={str(x_full.shape):25s} "
              f"min={x_full.min().item():7.3f} "
              f"max={x_full.max().item():7.3f} "
              f"mean={x_full.mean().item():7.3f} "
              f"std={x_full.std().item():6.3f}")
        
        # 检查异常
        if abs(x_full.mean()) < 0.01 and x_full.std() < 0.5:
            if problem_layer is None:
                problem_layer = i
                print(f"  ⚠️  可疑！输出范围过小，可能影响后续层")
    elif isinstance(x_full, (list, tuple)):
        print(f"Layer {i:2d} ({m.__class__.__name__:30s}): list/tuple, len={len(x_full)}")
        if len(x_full) > 0 and isinstance(x_full[0], torch.Tensor):
            for j, t in enumerate(x_full):
                print(f"  [{j}]: shape={str(t.shape):25s} "
                      f"min={t.min().item():7.3f} "
                      f"max={t.max().item():7.3f} "
                      f"mean={t.mean().item():7.3f}")
    
    y_full.append(x_full if m.i in model_full.model.save else None)
    
    # 只输出前15层（到检测头之前）
    if i >= 15:
        break

# 逐层执行简化版EdgeAware
print("\n" + "="*80)
print("简化版EdgeAware - 逐层输出统计（前10层）")
print("="*80)

x_simple = x.clone()
y_simple = []

for i, m in enumerate(model_simple.model.model):
    if i >= 10:
        break
    
    # 获取输入
    if m.f != -1:
        if isinstance(m.f, int):
            x_simple = y_simple[m.f]
        else:
            x_simple = [x_simple if j == -1 else y_simple[j] for j in m.f]
    
    # 前向传播
    try:
        x_simple = m(x_simple)
    except Exception as e:
        print(f"\n❌ Layer {i} 执行失败: {e}")
        break
    
    # 统计
    if isinstance(x_simple, torch.Tensor):
        print(f"Layer {i:2d} ({m.__class__.__name__:30s}): "
              f"shape={str(x_simple.shape):25s} "
              f"min={x_simple.min().item():7.3f} "
              f"max={x_simple.max().item():7.3f} "
              f"mean={x_simple.mean().item():7.3f} "
              f"std={x_simple.std().item():6.3f}")
    
    y_simple.append(x_simple if m.i in model_simple.model.save else None)

# 总结
print("\n" + "="*80)
print("诊断总结")
print("="*80)
if problem_layer is not None:
    print(f"\n⚠️  发现问题层: Layer {problem_layer} ({model_full.model.model[problem_layer].__class__.__name__})")
    print(f"   该层之后的输出范围明显变小")
    print(f"\n建议:")
    print(f"  1. 检查该层的初始化")
    print(f"  2. 检查该层是否使用了过度的归一化")
    print(f"  3. 考虑在该层后添加scale恢复机制")
else:
    print("\n✓ 前15层输出范围正常")
    print("  问题可能在于:")
    print("  1. FourierFittingLayer或EdgeFusion的累积效应")
    print("  2. 检测头的初始化")


对比完整EdgeAware和简化版EdgeAware的每一层输出
找出哪一层导致了输出范围异常
"""
import torch
from ultralytics import YOLO

print("="*80)
print("逐层对比EdgeAware模型")
print("="*80)

# 加载两个模型
print("\n加载模型...")
model_full = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
model_simple = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-Simple.yaml', task='detect')

model_full.model.train()
model_simple.model.train()

# 创建相同的输入
torch.manual_seed(42)
x = torch.randn(2, 3, 640, 640)

print(f"\n输入: {x.shape}, mean={x.mean():.4f}, std={x.std():.4f}")

# 逐层执行完整EdgeAware
print("\n" + "="*80)
print("完整EdgeAware - 逐层输出统计")
print("="*80)

x_full = x.clone()
y_full = []
problem_layer = None

for i, m in enumerate(model_full.model.model):
    # 获取输入
    if m.f != -1:
        if isinstance(m.f, int):
            x_full = y_full[m.f]
        else:
            x_full = [x_full if j == -1 else y_full[j] for j in m.f]
    
    # 前向传播
    try:
        x_full = m(x_full)
    except Exception as e:
        print(f"\n❌ Layer {i} ({m.__class__.__name__}) 执行失败: {e}")
        break
    
    # 统计
    if isinstance(x_full, torch.Tensor):
        print(f"Layer {i:2d} ({m.__class__.__name__:30s}): "
              f"shape={str(x_full.shape):25s} "
              f"min={x_full.min().item():7.3f} "
              f"max={x_full.max().item():7.3f} "
              f"mean={x_full.mean().item():7.3f} "
              f"std={x_full.std().item():6.3f}")
        
        # 检查异常
        if abs(x_full.mean()) < 0.01 and x_full.std() < 0.5:
            if problem_layer is None:
                problem_layer = i
                print(f"  ⚠️  可疑！输出范围过小，可能影响后续层")
    elif isinstance(x_full, (list, tuple)):
        print(f"Layer {i:2d} ({m.__class__.__name__:30s}): list/tuple, len={len(x_full)}")
        if len(x_full) > 0 and isinstance(x_full[0], torch.Tensor):
            for j, t in enumerate(x_full):
                print(f"  [{j}]: shape={str(t.shape):25s} "
                      f"min={t.min().item():7.3f} "
                      f"max={t.max().item():7.3f} "
                      f"mean={t.mean().item():7.3f}")
    
    y_full.append(x_full if m.i in model_full.model.save else None)
    
    # 只输出前15层（到检测头之前）
    if i >= 15:
        break

# 逐层执行简化版EdgeAware
print("\n" + "="*80)
print("简化版EdgeAware - 逐层输出统计（前10层）")
print("="*80)

x_simple = x.clone()
y_simple = []

for i, m in enumerate(model_simple.model.model):
    if i >= 10:
        break
    
    # 获取输入
    if m.f != -1:
        if isinstance(m.f, int):
            x_simple = y_simple[m.f]
        else:
            x_simple = [x_simple if j == -1 else y_simple[j] for j in m.f]
    
    # 前向传播
    try:
        x_simple = m(x_simple)
    except Exception as e:
        print(f"\n❌ Layer {i} 执行失败: {e}")
        break
    
    # 统计
    if isinstance(x_simple, torch.Tensor):
        print(f"Layer {i:2d} ({m.__class__.__name__:30s}): "
              f"shape={str(x_simple.shape):25s} "
              f"min={x_simple.min().item():7.3f} "
              f"max={x_simple.max().item():7.3f} "
              f"mean={x_simple.mean().item():7.3f} "
              f"std={x_simple.std().item():6.3f}")
    
    y_simple.append(x_simple if m.i in model_simple.model.save else None)

# 总结
print("\n" + "="*80)
print("诊断总结")
print("="*80)
if problem_layer is not None:
    print(f"\n⚠️  发现问题层: Layer {problem_layer} ({model_full.model.model[problem_layer].__class__.__name__})")
    print(f"   该层之后的输出范围明显变小")
    print(f"\n建议:")
    print(f"  1. 检查该层的初始化")
    print(f"  2. 检查该层是否使用了过度的归一化")
    print(f"  3. 考虑在该层后添加scale恢复机制")
else:
    print("\n✓ 前15层输出范围正常")
    print("  问题可能在于:")
    print("  1. FourierFittingLayer或EdgeFusion的累积效应")
    print("  2. 检测头的初始化")




对比完整EdgeAware和简化版EdgeAware的每一层输出
找出哪一层导致了输出范围异常
"""
import torch
from ultralytics import YOLO

print("="*80)
print("逐层对比EdgeAware模型")
print("="*80)

# 加载两个模型
print("\n加载模型...")
model_full = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
model_simple = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-Simple.yaml', task='detect')

model_full.model.train()
model_simple.model.train()

# 创建相同的输入
torch.manual_seed(42)
x = torch.randn(2, 3, 640, 640)

print(f"\n输入: {x.shape}, mean={x.mean():.4f}, std={x.std():.4f}")

# 逐层执行完整EdgeAware
print("\n" + "="*80)
print("完整EdgeAware - 逐层输出统计")
print("="*80)

x_full = x.clone()
y_full = []
problem_layer = None

for i, m in enumerate(model_full.model.model):
    # 获取输入
    if m.f != -1:
        if isinstance(m.f, int):
            x_full = y_full[m.f]
        else:
            x_full = [x_full if j == -1 else y_full[j] for j in m.f]
    
    # 前向传播
    try:
        x_full = m(x_full)
    except Exception as e:
        print(f"\n❌ Layer {i} ({m.__class__.__name__}) 执行失败: {e}")
        break
    
    # 统计
    if isinstance(x_full, torch.Tensor):
        print(f"Layer {i:2d} ({m.__class__.__name__:30s}): "
              f"shape={str(x_full.shape):25s} "
              f"min={x_full.min().item():7.3f} "
              f"max={x_full.max().item():7.3f} "
              f"mean={x_full.mean().item():7.3f} "
              f"std={x_full.std().item():6.3f}")
        
        # 检查异常
        if abs(x_full.mean()) < 0.01 and x_full.std() < 0.5:
            if problem_layer is None:
                problem_layer = i
                print(f"  ⚠️  可疑！输出范围过小，可能影响后续层")
    elif isinstance(x_full, (list, tuple)):
        print(f"Layer {i:2d} ({m.__class__.__name__:30s}): list/tuple, len={len(x_full)}")
        if len(x_full) > 0 and isinstance(x_full[0], torch.Tensor):
            for j, t in enumerate(x_full):
                print(f"  [{j}]: shape={str(t.shape):25s} "
                      f"min={t.min().item():7.3f} "
                      f"max={t.max().item():7.3f} "
                      f"mean={t.mean().item():7.3f}")
    
    y_full.append(x_full if m.i in model_full.model.save else None)
    
    # 只输出前15层（到检测头之前）
    if i >= 15:
        break

# 逐层执行简化版EdgeAware
print("\n" + "="*80)
print("简化版EdgeAware - 逐层输出统计（前10层）")
print("="*80)

x_simple = x.clone()
y_simple = []

for i, m in enumerate(model_simple.model.model):
    if i >= 10:
        break
    
    # 获取输入
    if m.f != -1:
        if isinstance(m.f, int):
            x_simple = y_simple[m.f]
        else:
            x_simple = [x_simple if j == -1 else y_simple[j] for j in m.f]
    
    # 前向传播
    try:
        x_simple = m(x_simple)
    except Exception as e:
        print(f"\n❌ Layer {i} 执行失败: {e}")
        break
    
    # 统计
    if isinstance(x_simple, torch.Tensor):
        print(f"Layer {i:2d} ({m.__class__.__name__:30s}): "
              f"shape={str(x_simple.shape):25s} "
              f"min={x_simple.min().item():7.3f} "
              f"max={x_simple.max().item():7.3f} "
              f"mean={x_simple.mean().item():7.3f} "
              f"std={x_simple.std().item():6.3f}")
    
    y_simple.append(x_simple if m.i in model_simple.model.save else None)

# 总结
print("\n" + "="*80)
print("诊断总结")
print("="*80)
if problem_layer is not None:
    print(f"\n⚠️  发现问题层: Layer {problem_layer} ({model_full.model.model[problem_layer].__class__.__name__})")
    print(f"   该层之后的输出范围明显变小")
    print(f"\n建议:")
    print(f"  1. 检查该层的初始化")
    print(f"  2. 检查该层是否使用了过度的归一化")
    print(f"  3. 考虑在该层后添加scale恢复机制")
else:
    print("\n✓ 前15层输出范围正常")
    print("  问题可能在于:")
    print("  1. FourierFittingLayer或EdgeFusion的累积效应")
    print("  2. 检测头的初始化")


对比完整EdgeAware和简化版EdgeAware的每一层输出
找出哪一层导致了输出范围异常
"""
import torch
from ultralytics import YOLO

print("="*80)
print("逐层对比EdgeAware模型")
print("="*80)

# 加载两个模型
print("\n加载模型...")
model_full = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
model_simple = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-Simple.yaml', task='detect')

model_full.model.train()
model_simple.model.train()

# 创建相同的输入
torch.manual_seed(42)
x = torch.randn(2, 3, 640, 640)

print(f"\n输入: {x.shape}, mean={x.mean():.4f}, std={x.std():.4f}")

# 逐层执行完整EdgeAware
print("\n" + "="*80)
print("完整EdgeAware - 逐层输出统计")
print("="*80)

x_full = x.clone()
y_full = []
problem_layer = None

for i, m in enumerate(model_full.model.model):
    # 获取输入
    if m.f != -1:
        if isinstance(m.f, int):
            x_full = y_full[m.f]
        else:
            x_full = [x_full if j == -1 else y_full[j] for j in m.f]
    
    # 前向传播
    try:
        x_full = m(x_full)
    except Exception as e:
        print(f"\n❌ Layer {i} ({m.__class__.__name__}) 执行失败: {e}")
        break
    
    # 统计
    if isinstance(x_full, torch.Tensor):
        print(f"Layer {i:2d} ({m.__class__.__name__:30s}): "
              f"shape={str(x_full.shape):25s} "
              f"min={x_full.min().item():7.3f} "
              f"max={x_full.max().item():7.3f} "
              f"mean={x_full.mean().item():7.3f} "
              f"std={x_full.std().item():6.3f}")
        
        # 检查异常
        if abs(x_full.mean()) < 0.01 and x_full.std() < 0.5:
            if problem_layer is None:
                problem_layer = i
                print(f"  ⚠️  可疑！输出范围过小，可能影响后续层")
    elif isinstance(x_full, (list, tuple)):
        print(f"Layer {i:2d} ({m.__class__.__name__:30s}): list/tuple, len={len(x_full)}")
        if len(x_full) > 0 and isinstance(x_full[0], torch.Tensor):
            for j, t in enumerate(x_full):
                print(f"  [{j}]: shape={str(t.shape):25s} "
                      f"min={t.min().item():7.3f} "
                      f"max={t.max().item():7.3f} "
                      f"mean={t.mean().item():7.3f}")
    
    y_full.append(x_full if m.i in model_full.model.save else None)
    
    # 只输出前15层（到检测头之前）
    if i >= 15:
        break

# 逐层执行简化版EdgeAware
print("\n" + "="*80)
print("简化版EdgeAware - 逐层输出统计（前10层）")
print("="*80)

x_simple = x.clone()
y_simple = []

for i, m in enumerate(model_simple.model.model):
    if i >= 10:
        break
    
    # 获取输入
    if m.f != -1:
        if isinstance(m.f, int):
            x_simple = y_simple[m.f]
        else:
            x_simple = [x_simple if j == -1 else y_simple[j] for j in m.f]
    
    # 前向传播
    try:
        x_simple = m(x_simple)
    except Exception as e:
        print(f"\n❌ Layer {i} 执行失败: {e}")
        break
    
    # 统计
    if isinstance(x_simple, torch.Tensor):
        print(f"Layer {i:2d} ({m.__class__.__name__:30s}): "
              f"shape={str(x_simple.shape):25s} "
              f"min={x_simple.min().item():7.3f} "
              f"max={x_simple.max().item():7.3f} "
              f"mean={x_simple.mean().item():7.3f} "
              f"std={x_simple.std().item():6.3f}")
    
    y_simple.append(x_simple if m.i in model_simple.model.save else None)

# 总结
print("\n" + "="*80)
print("诊断总结")
print("="*80)
if problem_layer is not None:
    print(f"\n⚠️  发现问题层: Layer {problem_layer} ({model_full.model.model[problem_layer].__class__.__name__})")
    print(f"   该层之后的输出范围明显变小")
    print(f"\n建议:")
    print(f"  1. 检查该层的初始化")
    print(f"  2. 检查该层是否使用了过度的归一化")
    print(f"  3. 考虑在该层后添加scale恢复机制")
else:
    print("\n✓ 前15层输出范围正常")
    print("  问题可能在于:")
    print("  1. FourierFittingLayer或EdgeFusion的累积效应")
    print("  2. 检测头的初始化")



