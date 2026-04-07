#!/usr/bin/env python3
"""
EdgeAware 模型快速测试
验证模型能否正常加载和前向传播
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

import torch
from ultralytics import YOLO
from pathlib import Path

def test_model_loading():
    """测试1: 模型加载"""
    print("=" * 80)
    print("🔍 测试1: EdgeAware 模型加载")
    print("=" * 80)
    
    try:
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
        print("✅ EdgeAware 模型加载成功")
        return model
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_model_structure(model):
    """测试2: 模型结构"""
    print("\n" + "=" * 80)
    print("🔍 测试2: 模型结构检查")
    print("=" * 80)
    
    # 检查检测头
    detect_modules = [m for m in model.model.modules() 
                      if m.__class__.__name__ in ('Detect', 'FTInfer')]
    
    print(f"检测头数量: {len(detect_modules)}")
    for i, m in enumerate(detect_modules):
        print(f"  头 {i}: {m.__class__.__name__}")
        print(f"       nc (类别数): {getattr(m, 'nc', 'N/A')}")
        print(f"       nl (层数): {getattr(m, 'nl', 'N/A')}")
    
    # 检查自定义模块
    custom_modules = []
    for name, m in model.model.named_modules():
        if any(x in m.__class__.__name__ for x in ['EdgeAware', 'Fourier', 'GSCNN', 'Edge']):
            custom_modules.append((name, m.__class__.__name__))
    
    if custom_modules:
        print(f"\n自定义模块数量: {len(custom_modules)}")
        for name, cls_name in custom_modules[:5]:  # 只显示前5个
            print(f"  - {cls_name}")
    
    return len(detect_modules) == 2

def test_forward_pass(model):
    """测试3: 前向传播"""
    print("\n" + "=" * 80)
    print("🔍 测试3: 前向传播")
    print("=" * 80)
    
    dummy_input = torch.randn(1, 3, 640, 640)
    
    # 测试训练模式
    model.model.train()
    try:
        outputs = model.model(dummy_input)
        print(f"✅ 训练模式前向传播成功")
        print(f"   输出类型: {type(outputs)}")
        if isinstance(outputs, list):
            print(f"   输出数量: {len(outputs)}")
            print(f"   预期: 6 (Detect: 3 + FTInfer: 3)")
            
            if len(outputs) == 6:
                print("   ✅ 双检测头输出正确")
                for i, out in enumerate(outputs):
                    if isinstance(out, torch.Tensor):
                        print(f"   输出 {i}: {out.shape}")
            elif len(outputs) == 3:
                print("   ⚠️  只有3个输出（可能只有单检测头）")
            else:
                print(f"   ⚠️  输出数量异常: {len(outputs)}")
    except Exception as e:
        print(f"❌ 训练模式前向传播失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 测试推理模式
    model.model.eval()
    try:
        with torch.no_grad():
            outputs = model.model(dummy_input)
        print(f"✅ 推理模式前向传播成功")
        print(f"   输出类型: {type(outputs)}")
    except Exception as e:
        print(f"❌ 推理模式前向传播失败: {e}")
        return False
    
    return True

def test_loss_compatibility(model):
    """测试4: Loss兼容性"""
    print("\n" + "=" * 80)
    print("🔍 测试4: Loss 兼容性")
    print("=" * 80)
    
    # 检查 tasks.py 的双检测头支持
    tasks_file = Path('/root/autodl-tmp/ultralytics-main/ultralytics/nn/tasks.py')
    
    with open(tasks_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    has_dual_head_fix = "🔧 双检测头修复" in content
    has_detect_only = "detect_only=True" in content
    
    print(f"双检测头修复存在: {has_dual_head_fix}")
    print(f"detect_only参数存在: {has_detect_only} (应该为 False)")
    
    if has_dual_head_fix and not has_detect_only:
        print("✅ tasks.py 配置正确")
        return True
    else:
        if not has_dual_head_fix:
            print("❌ 缺少双检测头过滤逻辑")
        if has_detect_only:
            print("❌ 仍有 detect_only=True 参数")
        return False

def test_dataset_config():
    """测试5: 数据集配置"""
    print("\n" + "=" * 80)
    print("🔍 测试5: 数据集配置")
    print("=" * 80)
    
    data_yaml = Path('/root/autodl-tmp/ultralytics-main/datasets/safe.yaml')
    
    if not data_yaml.exists():
        print(f"❌ 数据集配置文件不存在: {data_yaml}")
        return False
    
    import yaml
    with open(data_yaml, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    
    print(f"✅ 数据集配置文件存在")
    print(f"   nc (类别数): {data.get('nc', 'N/A')}")
    print(f"   names: {data.get('names', 'N/A')}")
    print(f"   ft_coef: {data.get('ft_coef', 'N/A')} (EdgeAware需要)")
    
    if 'ft_coef' not in data:
        print("⚠️  警告: safe.yaml 中没有 ft_coef 配置")
        print("   EdgeAware 模型需要 ft_coef 来加载傅里叶系数")
    
    return True

def main():
    print("=" * 80)
    print("🧪 EdgeAware 模型快速测试")
    print("=" * 80)
    print()
    
    results = {}
    
    # 测试1: 加载
    model = test_model_loading()
    results['loading'] = model is not None
    
    if model is None:
        print("\n❌ 模型加载失败，无法继续测试")
        return
    
    # 测试2: 结构
    results['structure'] = test_model_structure(model)
    
    # 测试3: 前向传播
    results['forward'] = test_forward_pass(model)
    
    # 测试4: Loss兼容性
    results['loss_compat'] = test_loss_compatibility(model)
    
    # 测试5: 数据集配置
    results['dataset'] = test_dataset_config()
    
    # 总结
    print("\n" + "=" * 80)
    print("📊 测试结果总结")
    print("=" * 80)
    
    all_passed = all(results.values())
    
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} - {test_name}")
    
    print("\n" + "=" * 80)
    if all_passed:
        print("🎉 所有测试通过！EdgeAware 模型可以开始训练")
        print("\n下一步:")
        print("  1. 先确保纯 YOLOv8n 训练正常（Instances > 100）")
        print("  2. 然后运行: python train_edgeaware_official.py")
    else:
        print("⚠️  部分测试失败，请先修复问题")
        print("\n修复建议:")
        if not results.get('loss_compat'):
            print("  - 运行: python restore_official_utils_complete.py")
        if not results.get('structure'):
            print("  - 检查 yolov8-EdgeAware.yaml 配置")
        if not results.get('forward'):
            print("  - 检查自定义模块的实现")
    print("=" * 80)

if __name__ == "__main__":
    main()

"""
EdgeAware 模型快速测试
验证模型能否正常加载和前向传播
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

import torch
from ultralytics import YOLO
from pathlib import Path

def test_model_loading():
    """测试1: 模型加载"""
    print("=" * 80)
    print("🔍 测试1: EdgeAware 模型加载")
    print("=" * 80)
    
    try:
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
        print("✅ EdgeAware 模型加载成功")
        return model
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_model_structure(model):
    """测试2: 模型结构"""
    print("\n" + "=" * 80)
    print("🔍 测试2: 模型结构检查")
    print("=" * 80)
    
    # 检查检测头
    detect_modules = [m for m in model.model.modules() 
                      if m.__class__.__name__ in ('Detect', 'FTInfer')]
    
    print(f"检测头数量: {len(detect_modules)}")
    for i, m in enumerate(detect_modules):
        print(f"  头 {i}: {m.__class__.__name__}")
        print(f"       nc (类别数): {getattr(m, 'nc', 'N/A')}")
        print(f"       nl (层数): {getattr(m, 'nl', 'N/A')}")
    
    # 检查自定义模块
    custom_modules = []
    for name, m in model.model.named_modules():
        if any(x in m.__class__.__name__ for x in ['EdgeAware', 'Fourier', 'GSCNN', 'Edge']):
            custom_modules.append((name, m.__class__.__name__))
    
    if custom_modules:
        print(f"\n自定义模块数量: {len(custom_modules)}")
        for name, cls_name in custom_modules[:5]:  # 只显示前5个
            print(f"  - {cls_name}")
    
    return len(detect_modules) == 2

def test_forward_pass(model):
    """测试3: 前向传播"""
    print("\n" + "=" * 80)
    print("🔍 测试3: 前向传播")
    print("=" * 80)
    
    dummy_input = torch.randn(1, 3, 640, 640)
    
    # 测试训练模式
    model.model.train()
    try:
        outputs = model.model(dummy_input)
        print(f"✅ 训练模式前向传播成功")
        print(f"   输出类型: {type(outputs)}")
        if isinstance(outputs, list):
            print(f"   输出数量: {len(outputs)}")
            print(f"   预期: 6 (Detect: 3 + FTInfer: 3)")
            
            if len(outputs) == 6:
                print("   ✅ 双检测头输出正确")
                for i, out in enumerate(outputs):
                    if isinstance(out, torch.Tensor):
                        print(f"   输出 {i}: {out.shape}")
            elif len(outputs) == 3:
                print("   ⚠️  只有3个输出（可能只有单检测头）")
            else:
                print(f"   ⚠️  输出数量异常: {len(outputs)}")
    except Exception as e:
        print(f"❌ 训练模式前向传播失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 测试推理模式
    model.model.eval()
    try:
        with torch.no_grad():
            outputs = model.model(dummy_input)
        print(f"✅ 推理模式前向传播成功")
        print(f"   输出类型: {type(outputs)}")
    except Exception as e:
        print(f"❌ 推理模式前向传播失败: {e}")
        return False
    
    return True

def test_loss_compatibility(model):
    """测试4: Loss兼容性"""
    print("\n" + "=" * 80)
    print("🔍 测试4: Loss 兼容性")
    print("=" * 80)
    
    # 检查 tasks.py 的双检测头支持
    tasks_file = Path('/root/autodl-tmp/ultralytics-main/ultralytics/nn/tasks.py')
    
    with open(tasks_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    has_dual_head_fix = "🔧 双检测头修复" in content
    has_detect_only = "detect_only=True" in content
    
    print(f"双检测头修复存在: {has_dual_head_fix}")
    print(f"detect_only参数存在: {has_detect_only} (应该为 False)")
    
    if has_dual_head_fix and not has_detect_only:
        print("✅ tasks.py 配置正确")
        return True
    else:
        if not has_dual_head_fix:
            print("❌ 缺少双检测头过滤逻辑")
        if has_detect_only:
            print("❌ 仍有 detect_only=True 参数")
        return False

def test_dataset_config():
    """测试5: 数据集配置"""
    print("\n" + "=" * 80)
    print("🔍 测试5: 数据集配置")
    print("=" * 80)
    
    data_yaml = Path('/root/autodl-tmp/ultralytics-main/datasets/safe.yaml')
    
    if not data_yaml.exists():
        print(f"❌ 数据集配置文件不存在: {data_yaml}")
        return False
    
    import yaml
    with open(data_yaml, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    
    print(f"✅ 数据集配置文件存在")
    print(f"   nc (类别数): {data.get('nc', 'N/A')}")
    print(f"   names: {data.get('names', 'N/A')}")
    print(f"   ft_coef: {data.get('ft_coef', 'N/A')} (EdgeAware需要)")
    
    if 'ft_coef' not in data:
        print("⚠️  警告: safe.yaml 中没有 ft_coef 配置")
        print("   EdgeAware 模型需要 ft_coef 来加载傅里叶系数")
    
    return True

def main():
    print("=" * 80)
    print("🧪 EdgeAware 模型快速测试")
    print("=" * 80)
    print()
    
    results = {}
    
    # 测试1: 加载
    model = test_model_loading()
    results['loading'] = model is not None
    
    if model is None:
        print("\n❌ 模型加载失败，无法继续测试")
        return
    
    # 测试2: 结构
    results['structure'] = test_model_structure(model)
    
    # 测试3: 前向传播
    results['forward'] = test_forward_pass(model)
    
    # 测试4: Loss兼容性
    results['loss_compat'] = test_loss_compatibility(model)
    
    # 测试5: 数据集配置
    results['dataset'] = test_dataset_config()
    
    # 总结
    print("\n" + "=" * 80)
    print("📊 测试结果总结")
    print("=" * 80)
    
    all_passed = all(results.values())
    
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} - {test_name}")
    
    print("\n" + "=" * 80)
    if all_passed:
        print("🎉 所有测试通过！EdgeAware 模型可以开始训练")
        print("\n下一步:")
        print("  1. 先确保纯 YOLOv8n 训练正常（Instances > 100）")
        print("  2. 然后运行: python train_edgeaware_official.py")
    else:
        print("⚠️  部分测试失败，请先修复问题")
        print("\n修复建议:")
        if not results.get('loss_compat'):
            print("  - 运行: python restore_official_utils_complete.py")
        if not results.get('structure'):
            print("  - 检查 yolov8-EdgeAware.yaml 配置")
        if not results.get('forward'):
            print("  - 检查自定义模块的实现")
    print("=" * 80)

if __name__ == "__main__":
    main()

"""
EdgeAware 模型快速测试
验证模型能否正常加载和前向传播
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

import torch
from ultralytics import YOLO
from pathlib import Path

def test_model_loading():
    """测试1: 模型加载"""
    print("=" * 80)
    print("🔍 测试1: EdgeAware 模型加载")
    print("=" * 80)
    
    try:
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
        print("✅ EdgeAware 模型加载成功")
        return model
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_model_structure(model):
    """测试2: 模型结构"""
    print("\n" + "=" * 80)
    print("🔍 测试2: 模型结构检查")
    print("=" * 80)
    
    # 检查检测头
    detect_modules = [m for m in model.model.modules() 
                      if m.__class__.__name__ in ('Detect', 'FTInfer')]
    
    print(f"检测头数量: {len(detect_modules)}")
    for i, m in enumerate(detect_modules):
        print(f"  头 {i}: {m.__class__.__name__}")
        print(f"       nc (类别数): {getattr(m, 'nc', 'N/A')}")
        print(f"       nl (层数): {getattr(m, 'nl', 'N/A')}")
    
    # 检查自定义模块
    custom_modules = []
    for name, m in model.model.named_modules():
        if any(x in m.__class__.__name__ for x in ['EdgeAware', 'Fourier', 'GSCNN', 'Edge']):
            custom_modules.append((name, m.__class__.__name__))
    
    if custom_modules:
        print(f"\n自定义模块数量: {len(custom_modules)}")
        for name, cls_name in custom_modules[:5]:  # 只显示前5个
            print(f"  - {cls_name}")
    
    return len(detect_modules) == 2

def test_forward_pass(model):
    """测试3: 前向传播"""
    print("\n" + "=" * 80)
    print("🔍 测试3: 前向传播")
    print("=" * 80)
    
    dummy_input = torch.randn(1, 3, 640, 640)
    
    # 测试训练模式
    model.model.train()
    try:
        outputs = model.model(dummy_input)
        print(f"✅ 训练模式前向传播成功")
        print(f"   输出类型: {type(outputs)}")
        if isinstance(outputs, list):
            print(f"   输出数量: {len(outputs)}")
            print(f"   预期: 6 (Detect: 3 + FTInfer: 3)")
            
            if len(outputs) == 6:
                print("   ✅ 双检测头输出正确")
                for i, out in enumerate(outputs):
                    if isinstance(out, torch.Tensor):
                        print(f"   输出 {i}: {out.shape}")
            elif len(outputs) == 3:
                print("   ⚠️  只有3个输出（可能只有单检测头）")
            else:
                print(f"   ⚠️  输出数量异常: {len(outputs)}")
    except Exception as e:
        print(f"❌ 训练模式前向传播失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 测试推理模式
    model.model.eval()
    try:
        with torch.no_grad():
            outputs = model.model(dummy_input)
        print(f"✅ 推理模式前向传播成功")
        print(f"   输出类型: {type(outputs)}")
    except Exception as e:
        print(f"❌ 推理模式前向传播失败: {e}")
        return False
    
    return True

def test_loss_compatibility(model):
    """测试4: Loss兼容性"""
    print("\n" + "=" * 80)
    print("🔍 测试4: Loss 兼容性")
    print("=" * 80)
    
    # 检查 tasks.py 的双检测头支持
    tasks_file = Path('/root/autodl-tmp/ultralytics-main/ultralytics/nn/tasks.py')
    
    with open(tasks_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    has_dual_head_fix = "🔧 双检测头修复" in content
    has_detect_only = "detect_only=True" in content
    
    print(f"双检测头修复存在: {has_dual_head_fix}")
    print(f"detect_only参数存在: {has_detect_only} (应该为 False)")
    
    if has_dual_head_fix and not has_detect_only:
        print("✅ tasks.py 配置正确")
        return True
    else:
        if not has_dual_head_fix:
            print("❌ 缺少双检测头过滤逻辑")
        if has_detect_only:
            print("❌ 仍有 detect_only=True 参数")
        return False

def test_dataset_config():
    """测试5: 数据集配置"""
    print("\n" + "=" * 80)
    print("🔍 测试5: 数据集配置")
    print("=" * 80)
    
    data_yaml = Path('/root/autodl-tmp/ultralytics-main/datasets/safe.yaml')
    
    if not data_yaml.exists():
        print(f"❌ 数据集配置文件不存在: {data_yaml}")
        return False
    
    import yaml
    with open(data_yaml, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    
    print(f"✅ 数据集配置文件存在")
    print(f"   nc (类别数): {data.get('nc', 'N/A')}")
    print(f"   names: {data.get('names', 'N/A')}")
    print(f"   ft_coef: {data.get('ft_coef', 'N/A')} (EdgeAware需要)")
    
    if 'ft_coef' not in data:
        print("⚠️  警告: safe.yaml 中没有 ft_coef 配置")
        print("   EdgeAware 模型需要 ft_coef 来加载傅里叶系数")
    
    return True

def main():
    print("=" * 80)
    print("🧪 EdgeAware 模型快速测试")
    print("=" * 80)
    print()
    
    results = {}
    
    # 测试1: 加载
    model = test_model_loading()
    results['loading'] = model is not None
    
    if model is None:
        print("\n❌ 模型加载失败，无法继续测试")
        return
    
    # 测试2: 结构
    results['structure'] = test_model_structure(model)
    
    # 测试3: 前向传播
    results['forward'] = test_forward_pass(model)
    
    # 测试4: Loss兼容性
    results['loss_compat'] = test_loss_compatibility(model)
    
    # 测试5: 数据集配置
    results['dataset'] = test_dataset_config()
    
    # 总结
    print("\n" + "=" * 80)
    print("📊 测试结果总结")
    print("=" * 80)
    
    all_passed = all(results.values())
    
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} - {test_name}")
    
    print("\n" + "=" * 80)
    if all_passed:
        print("🎉 所有测试通过！EdgeAware 模型可以开始训练")
        print("\n下一步:")
        print("  1. 先确保纯 YOLOv8n 训练正常（Instances > 100）")
        print("  2. 然后运行: python train_edgeaware_official.py")
    else:
        print("⚠️  部分测试失败，请先修复问题")
        print("\n修复建议:")
        if not results.get('loss_compat'):
            print("  - 运行: python restore_official_utils_complete.py")
        if not results.get('structure'):
            print("  - 检查 yolov8-EdgeAware.yaml 配置")
        if not results.get('forward'):
            print("  - 检查自定义模块的实现")
    print("=" * 80)

if __name__ == "__main__":
    main()

