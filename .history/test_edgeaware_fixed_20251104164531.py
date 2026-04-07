#!/usr/bin/env python3
"""
测试EdgeAware-FIXED模型配置
验证修复后的模型是否可以正常工作
"""
import sys
import torch
from pathlib import Path

# 添加项目路径
script_dir = Path(__file__).parent.absolute()
sys.path.insert(0, str(script_dir))

from ultralytics import YOLO

print("=" * 80)
print("🔍 测试 EdgeAware-FIXED 模型配置")
print("=" * 80)
print()

# 配置文件路径（支持多种可能的位置）
possible_configs = [
    script_dir / 'ultralytics' / 'cfg' / 'models' / 'v8' / 'yolov8-EdgeAware-FIXED.yaml',
    Path('ultralytics/cfg/models/v8/yolov8-EdgeAware-FIXED.yaml'),
    Path('/root/autodl-tmp/ultralytics-main/ultralytics/cfg/models/v8/yolov8-EdgeAware-FIXED.yaml'),
]

config_path = None
for path in possible_configs:
    if path.exists():
        config_path = path
        break

if config_path is None:
    print(f"❌ 配置文件不存在，尝试的路径：")
    for p in possible_configs:
        print(f"   {p}")
    sys.exit(1)

print(f"✅ 配置文件: {config_path}")
print()

try:
    # 1. 加载模型
    print("📦 步骤1: 加载模型...")
    model = YOLO(str(config_path), task='detect')
    print("✅ 模型加载成功")
    print()
    
    # 2. 模型摘要
    print("📊 步骤2: 模型摘要")
    total_params = sum(p.numel() for p in model.model.parameters())
    trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
    print(f"  总参数: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")
    print()
    
    # 3. 检查模块
    print("🔍 步骤3: 检查关键模块")
    
    found_modules = {
        'OptimizedGSCNN_edge': False,
        'EdgeFusion': False,
        'FourierFittingLayer': False,
        'Detect': False,
        'FTInfer': False,
    }
    
    for i, module in enumerate(model.model.model):
        module_name = module.__class__.__name__
        if module_name in found_modules:
            found_modules[module_name] = True
            print(f"  [{i:2d}] {module_name}")
    
    print()
    print("  模块检查结果:")
    if found_modules['OptimizedGSCNN_edge']:
        print("    ✅ OptimizedGSCNN_edge: 找到（边缘特征提取）")
    else:
        print("    ⚠️  OptimizedGSCNN_edge: 未找到")
    
    if found_modules['EdgeFusion']:
        print("    ✅ EdgeFusion: 找到（边缘特征融合）")
    else:
        print("    ⚠️  EdgeFusion: 未找到")
    
    if found_modules['FourierFittingLayer']:
        print("    ❌ FourierFittingLayer: 找到（应该已移除）")
    else:
        print("    ✅ FourierFittingLayer: 未找到（已正确移除）")
    
    if found_modules['Detect']:
        print("    ✅ Detect头: 找到（标准检测头）")
    else:
        print("    ❌ Detect头: 未找到（错误！）")
    
    if found_modules['FTInfer']:
        print("    ❌ FTInfer头: 找到（应该已移除）")
    else:
        print("    ✅ FTInfer头: 未找到（已正确移除）")
    
    print()
    
    # 4. 测试前向传播
    print("🚀 步骤4: 测试前向传播")
    
    # 训练模式
    model.model.train()
    dummy_input = torch.randn(2, 3, 640, 640)
    
    print("  训练模式:")
    try:
        with torch.no_grad():
            train_output = model.model(dummy_input)
        
        if isinstance(train_output, list):
            print(f"    ✅ 输出类型: list")
            print(f"    ✅ 输出数量: {len(train_output)}个张量")
            
            if len(train_output) == 3:
                print("    ✅ 正确: 3个输出（P3, P4, P5）- 单检测头")
            elif len(train_output) == 6:
                print("    ❌ 错误: 6个输出（双检测头）- FTInfer头未移除")
            else:
                print(f"    ⚠️  异常: {len(train_output)}个输出")
            
            for i, out in enumerate(train_output):
                print(f"       [{i}] shape={tuple(out.shape)}")
        else:
            print(f"    ⚠️  输出类型: {type(train_output)}")
    except Exception as e:
        print(f"    ❌ 前向传播失败: {e}")
        import traceback
        traceback.print_exc()
    
    print()
    
    # 推理模式
    model.model.eval()
    print("  推理模式:")
    try:
        with torch.no_grad():
            eval_output = model.model(dummy_input)
        
        if isinstance(eval_output, tuple):
            print(f"    ✅ 输出类型: tuple")
            print(f"    ✅ 输出元素数: {len(eval_output)}")
        elif isinstance(eval_output, torch.Tensor):
            print(f"    ✅ 输出类型: Tensor")
            print(f"    ✅ 输出shape: {tuple(eval_output.shape)}")
        else:
            print(f"    ⚠️  输出类型: {type(eval_output)}")
    except Exception as e:
        print(f"    ❌ 推理失败: {e}")
        import traceback
        traceback.print_exc()
    
    print()
    
    # 5. 总结
    print("=" * 80)
    print("📊 测试总结")
    print("=" * 80)
    
    all_checks = [
        ("模型加载", True),
        ("OptimizedGSCNN_edge存在", found_modules['OptimizedGSCNN_edge']),
        ("EdgeFusion存在", found_modules['EdgeFusion']),
        ("FourierFittingLayer不存在", not found_modules['FourierFittingLayer']),
        ("Detect头存在", found_modules['Detect']),
        ("FTInfer头不存在", not found_modules['FTInfer']),
        ("训练输出=3个张量", isinstance(train_output, list) and len(train_output) == 3),
    ]
    
    passed = sum(1 for _, check in all_checks if check)
    total = len(all_checks)
    
    print()
    for name, check in all_checks:
        status = "✅" if check else "❌"
        print(f"  {status} {name}")
    
    print()
    print(f"通过检查: {passed}/{total}")
    
    if passed == total:
        print()
        print("🎉 所有检查通过！模型配置正确")
        print()
        print("下一步：开始训练")
        print("-" * 80)
        print("yolo train \\")
        print(f"  model={config_path} \\")
        print("  data=你的数据集.yaml \\")
        print("  epochs=100 \\")
        print("  batch=16 \\")
        print("  imgsz=640")
        print("-" * 80)
    else:
        print()
        print("⚠️  部分检查未通过，请检查配置")
    
    print("=" * 80)
    
except Exception as e:
    print(f"\n❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

