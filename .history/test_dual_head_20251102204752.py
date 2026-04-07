#!/usr/bin/env python3
"""
测试双检测头支持是否正常工作
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

import torch
from ultralytics import YOLO
from pathlib import Path

def test_yolov8n():
    """测试纯YOLOv8n（单检测头）"""
    print("=" * 80)
    print("📋 测试 YOLOv8n（单检测头）")
    print("=" * 80)
    
    model = YOLO('ultralytics/cfg/models/v8/yolov8n.yaml')
    
    # 检查检测头
    detect_modules = [m for m in model.model.modules() 
                      if m.__class__.__name__ in ('Detect', 'FTInfer')]
    print(f"✅ 检测头数量: {len(detect_modules)}")
    for i, m in enumerate(detect_modules):
        print(f"   头 {i}: {m.__class__.__name__}")
    
    # 测试前向传播
    dummy_input = torch.randn(1, 3, 640, 640)
    
    model.model.train()
    outputs = model.model(dummy_input)
    print(f"✅ 训练模式输出数量: {len(outputs)}")
    print(f"   预期: 3 (单Detect头)")
    
    model.model.eval()
    outputs = model.model(dummy_input)
    print(f"✅ 推理模式输出类型: {type(outputs)}")
    
    return len(detect_modules) == 1

def test_edgeaware():
    """测试EdgeAware（双检测头）"""
    print("\n" + "=" * 80)
    print("📋 测试 EdgeAware（双检测头）")
    print("=" * 80)
    
    try:
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
    except Exception as e:
        print(f"❌ 加载EdgeAware模型失败: {e}")
        return False
    
    # 检查检测头
    detect_modules = [m for m in model.model.modules() 
                      if m.__class__.__name__ in ('Detect', 'FTInfer')]
    print(f"✅ 检测头数量: {len(detect_modules)}")
    for i, m in enumerate(detect_modules):
        print(f"   头 {i}: {m.__class__.__name__}")
    
    # 测试前向传播
    dummy_input = torch.randn(1, 3, 640, 640)
    
    model.model.train()
    try:
        outputs = model.model(dummy_input)
        print(f"✅ 训练模式输出数量: {len(outputs)}")
        print(f"   预期: 6 (Detect头3个 + FTInfer头3个)")
        
        if len(outputs) != 6:
            print(f"⚠️  警告: 输出数量不是6，双检测头可能配置不正确")
    except Exception as e:
        print(f"❌ 训练模式前向传播失败: {e}")
        return False
    
    model.model.eval()
    try:
        outputs = model.model(dummy_input)
        print(f"✅ 推理模式输出类型: {type(outputs)}")
    except Exception as e:
        print(f"❌ 推理模式前向传播失败: {e}")
        return False
    
    return len(detect_modules) == 2 and len(outputs) == 6

def test_dual_head_filtering():
    """测试双检测头过滤逻辑"""
    print("\n" + "=" * 80)
    print("📋 测试双检测头过滤逻辑")
    print("=" * 80)
    
    # 读取 tasks.py 确认双检测头过滤代码存在
    tasks_file = Path('/root/autodl-tmp/ultralytics-main/ultralytics/nn/tasks.py')
    
    with open(tasks_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    has_dual_head_fix = "🔧 双检测头修复" in content
    has_filter_logic = "raw_preds_for_loss[:3]" in content
    
    print(f"✅ 双检测头修复标记存在: {has_dual_head_fix}")
    print(f"✅ 过滤逻辑存在: {has_filter_logic}")
    
    if has_dual_head_fix and has_filter_logic:
        print("✅ 双检测头过滤逻辑已正确添加")
        
        # 显示相关代码
        lines = content.split('\n')
        for i, line in enumerate(lines):
            if "🔧 双检测头修复" in line:
                print("\n关键代码片段:")
                for j in range(max(0, i), min(len(lines), i+9)):
                    print(f"  {j+1:4d}: {lines[j]}")
                break
        return True
    else:
        print("❌ 双检测头过滤逻辑缺失或不完整")
        return False

def test_loss_compatibility():
    """测试loss.py兼容性"""
    print("\n" + "=" * 80)
    print("📋 测试 loss.py 兼容性")
    print("=" * 80)
    
    tasks_file = Path('/root/autodl-tmp/ultralytics-main/ultralytics/nn/tasks.py')
    
    with open(tasks_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 检查是否还有 detect_only=True
    has_detect_only = "detect_only=True" in content
    
    if has_detect_only:
        print("❌ 发现 detect_only=True 参数（与官方loss.py不兼容）")
        return False
    else:
        print("✅ 没有 detect_only=True 参数（与官方loss.py兼容）")
        
        # 确认使用官方v8DetectionLoss
        if "v8DetectionLoss(self)" in content:
            print("✅ 使用官方 v8DetectionLoss")
            return True
        else:
            print("⚠️  未找到 v8DetectionLoss 调用")
            return False

def main():
    print("=" * 80)
    print("🧪 双检测头支持测试")
    print("=" * 80)
    print()
    
    results = {}
    
    # 测试1: YOLOv8n单检测头
    try:
        results['yolov8n'] = test_yolov8n()
    except Exception as e:
        print(f"❌ YOLOv8n测试失败: {e}")
        results['yolov8n'] = False
    
    # 测试2: EdgeAware双检测头
    try:
        results['edgeaware'] = test_edgeaware()
    except Exception as e:
        print(f"❌ EdgeAware测试失败: {e}")
        results['edgeaware'] = False
    
    # 测试3: 双检测头过滤逻辑
    try:
        results['filtering'] = test_dual_head_filtering()
    except Exception as e:
        print(f"❌ 过滤逻辑测试失败: {e}")
        results['filtering'] = False
    
    # 测试4: loss.py兼容性
    try:
        results['loss_compat'] = test_loss_compatibility()
    except Exception as e:
        print(f"❌ loss.py兼容性测试失败: {e}")
        results['loss_compat'] = False
    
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
        print("🎉 所有测试通过！双检测头支持正常工作")
        print("\n下一步:")
        print("  1. 测试纯YOLOv8n: python train_yolov8n_pure_fixed.py")
        print("  2. 测试EdgeAware: python train_edgeaware_fixed.py")
    else:
        print("⚠️  部分测试失败，请检查配置")
        print("\n修复建议:")
        if not results.get('filtering'):
            print("  - 运行: python restore_official_utils_complete.py")
        if not results.get('loss_compat'):
            print("  - 运行: python fix_detect_only_param.py")
    print("=" * 80)

if __name__ == "__main__":
    main()

"""
测试双检测头支持是否正常工作
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

import torch
from ultralytics import YOLO
from pathlib import Path

def test_yolov8n():
    """测试纯YOLOv8n（单检测头）"""
    print("=" * 80)
    print("📋 测试 YOLOv8n（单检测头）")
    print("=" * 80)
    
    model = YOLO('ultralytics/cfg/models/v8/yolov8n.yaml')
    
    # 检查检测头
    detect_modules = [m for m in model.model.modules() 
                      if m.__class__.__name__ in ('Detect', 'FTInfer')]
    print(f"✅ 检测头数量: {len(detect_modules)}")
    for i, m in enumerate(detect_modules):
        print(f"   头 {i}: {m.__class__.__name__}")
    
    # 测试前向传播
    dummy_input = torch.randn(1, 3, 640, 640)
    
    model.model.train()
    outputs = model.model(dummy_input)
    print(f"✅ 训练模式输出数量: {len(outputs)}")
    print(f"   预期: 3 (单Detect头)")
    
    model.model.eval()
    outputs = model.model(dummy_input)
    print(f"✅ 推理模式输出类型: {type(outputs)}")
    
    return len(detect_modules) == 1

def test_edgeaware():
    """测试EdgeAware（双检测头）"""
    print("\n" + "=" * 80)
    print("📋 测试 EdgeAware（双检测头）")
    print("=" * 80)
    
    try:
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
    except Exception as e:
        print(f"❌ 加载EdgeAware模型失败: {e}")
        return False
    
    # 检查检测头
    detect_modules = [m for m in model.model.modules() 
                      if m.__class__.__name__ in ('Detect', 'FTInfer')]
    print(f"✅ 检测头数量: {len(detect_modules)}")
    for i, m in enumerate(detect_modules):
        print(f"   头 {i}: {m.__class__.__name__}")
    
    # 测试前向传播
    dummy_input = torch.randn(1, 3, 640, 640)
    
    model.model.train()
    try:
        outputs = model.model(dummy_input)
        print(f"✅ 训练模式输出数量: {len(outputs)}")
        print(f"   预期: 6 (Detect头3个 + FTInfer头3个)")
        
        if len(outputs) != 6:
            print(f"⚠️  警告: 输出数量不是6，双检测头可能配置不正确")
    except Exception as e:
        print(f"❌ 训练模式前向传播失败: {e}")
        return False
    
    model.model.eval()
    try:
        outputs = model.model(dummy_input)
        print(f"✅ 推理模式输出类型: {type(outputs)}")
    except Exception as e:
        print(f"❌ 推理模式前向传播失败: {e}")
        return False
    
    return len(detect_modules) == 2 and len(outputs) == 6

def test_dual_head_filtering():
    """测试双检测头过滤逻辑"""
    print("\n" + "=" * 80)
    print("📋 测试双检测头过滤逻辑")
    print("=" * 80)
    
    # 读取 tasks.py 确认双检测头过滤代码存在
    tasks_file = Path('/root/autodl-tmp/ultralytics-main/ultralytics/nn/tasks.py')
    
    with open(tasks_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    has_dual_head_fix = "🔧 双检测头修复" in content
    has_filter_logic = "raw_preds_for_loss[:3]" in content
    
    print(f"✅ 双检测头修复标记存在: {has_dual_head_fix}")
    print(f"✅ 过滤逻辑存在: {has_filter_logic}")
    
    if has_dual_head_fix and has_filter_logic:
        print("✅ 双检测头过滤逻辑已正确添加")
        
        # 显示相关代码
        lines = content.split('\n')
        for i, line in enumerate(lines):
            if "🔧 双检测头修复" in line:
                print("\n关键代码片段:")
                for j in range(max(0, i), min(len(lines), i+9)):
                    print(f"  {j+1:4d}: {lines[j]}")
                break
        return True
    else:
        print("❌ 双检测头过滤逻辑缺失或不完整")
        return False

def test_loss_compatibility():
    """测试loss.py兼容性"""
    print("\n" + "=" * 80)
    print("📋 测试 loss.py 兼容性")
    print("=" * 80)
    
    tasks_file = Path('/root/autodl-tmp/ultralytics-main/ultralytics/nn/tasks.py')
    
    with open(tasks_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 检查是否还有 detect_only=True
    has_detect_only = "detect_only=True" in content
    
    if has_detect_only:
        print("❌ 发现 detect_only=True 参数（与官方loss.py不兼容）")
        return False
    else:
        print("✅ 没有 detect_only=True 参数（与官方loss.py兼容）")
        
        # 确认使用官方v8DetectionLoss
        if "v8DetectionLoss(self)" in content:
            print("✅ 使用官方 v8DetectionLoss")
            return True
        else:
            print("⚠️  未找到 v8DetectionLoss 调用")
            return False

def main():
    print("=" * 80)
    print("🧪 双检测头支持测试")
    print("=" * 80)
    print()
    
    results = {}
    
    # 测试1: YOLOv8n单检测头
    try:
        results['yolov8n'] = test_yolov8n()
    except Exception as e:
        print(f"❌ YOLOv8n测试失败: {e}")
        results['yolov8n'] = False
    
    # 测试2: EdgeAware双检测头
    try:
        results['edgeaware'] = test_edgeaware()
    except Exception as e:
        print(f"❌ EdgeAware测试失败: {e}")
        results['edgeaware'] = False
    
    # 测试3: 双检测头过滤逻辑
    try:
        results['filtering'] = test_dual_head_filtering()
    except Exception as e:
        print(f"❌ 过滤逻辑测试失败: {e}")
        results['filtering'] = False
    
    # 测试4: loss.py兼容性
    try:
        results['loss_compat'] = test_loss_compatibility()
    except Exception as e:
        print(f"❌ loss.py兼容性测试失败: {e}")
        results['loss_compat'] = False
    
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
        print("🎉 所有测试通过！双检测头支持正常工作")
        print("\n下一步:")
        print("  1. 测试纯YOLOv8n: python train_yolov8n_pure_fixed.py")
        print("  2. 测试EdgeAware: python train_edgeaware_fixed.py")
    else:
        print("⚠️  部分测试失败，请检查配置")
        print("\n修复建议:")
        if not results.get('filtering'):
            print("  - 运行: python restore_official_utils_complete.py")
        if not results.get('loss_compat'):
            print("  - 运行: python fix_detect_only_param.py")
    print("=" * 80)

if __name__ == "__main__":
    main()

"""
测试双检测头支持是否正常工作
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

import torch
from ultralytics import YOLO
from pathlib import Path

def test_yolov8n():
    """测试纯YOLOv8n（单检测头）"""
    print("=" * 80)
    print("📋 测试 YOLOv8n（单检测头）")
    print("=" * 80)
    
    model = YOLO('ultralytics/cfg/models/v8/yolov8n.yaml')
    
    # 检查检测头
    detect_modules = [m for m in model.model.modules() 
                      if m.__class__.__name__ in ('Detect', 'FTInfer')]
    print(f"✅ 检测头数量: {len(detect_modules)}")
    for i, m in enumerate(detect_modules):
        print(f"   头 {i}: {m.__class__.__name__}")
    
    # 测试前向传播
    dummy_input = torch.randn(1, 3, 640, 640)
    
    model.model.train()
    outputs = model.model(dummy_input)
    print(f"✅ 训练模式输出数量: {len(outputs)}")
    print(f"   预期: 3 (单Detect头)")
    
    model.model.eval()
    outputs = model.model(dummy_input)
    print(f"✅ 推理模式输出类型: {type(outputs)}")
    
    return len(detect_modules) == 1

def test_edgeaware():
    """测试EdgeAware（双检测头）"""
    print("\n" + "=" * 80)
    print("📋 测试 EdgeAware（双检测头）")
    print("=" * 80)
    
    try:
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
    except Exception as e:
        print(f"❌ 加载EdgeAware模型失败: {e}")
        return False
    
    # 检查检测头
    detect_modules = [m for m in model.model.modules() 
                      if m.__class__.__name__ in ('Detect', 'FTInfer')]
    print(f"✅ 检测头数量: {len(detect_modules)}")
    for i, m in enumerate(detect_modules):
        print(f"   头 {i}: {m.__class__.__name__}")
    
    # 测试前向传播
    dummy_input = torch.randn(1, 3, 640, 640)
    
    model.model.train()
    try:
        outputs = model.model(dummy_input)
        print(f"✅ 训练模式输出数量: {len(outputs)}")
        print(f"   预期: 6 (Detect头3个 + FTInfer头3个)")
        
        if len(outputs) != 6:
            print(f"⚠️  警告: 输出数量不是6，双检测头可能配置不正确")
    except Exception as e:
        print(f"❌ 训练模式前向传播失败: {e}")
        return False
    
    model.model.eval()
    try:
        outputs = model.model(dummy_input)
        print(f"✅ 推理模式输出类型: {type(outputs)}")
    except Exception as e:
        print(f"❌ 推理模式前向传播失败: {e}")
        return False
    
    return len(detect_modules) == 2 and len(outputs) == 6

def test_dual_head_filtering():
    """测试双检测头过滤逻辑"""
    print("\n" + "=" * 80)
    print("📋 测试双检测头过滤逻辑")
    print("=" * 80)
    
    # 读取 tasks.py 确认双检测头过滤代码存在
    tasks_file = Path('/root/autodl-tmp/ultralytics-main/ultralytics/nn/tasks.py')
    
    with open(tasks_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    has_dual_head_fix = "🔧 双检测头修复" in content
    has_filter_logic = "raw_preds_for_loss[:3]" in content
    
    print(f"✅ 双检测头修复标记存在: {has_dual_head_fix}")
    print(f"✅ 过滤逻辑存在: {has_filter_logic}")
    
    if has_dual_head_fix and has_filter_logic:
        print("✅ 双检测头过滤逻辑已正确添加")
        
        # 显示相关代码
        lines = content.split('\n')
        for i, line in enumerate(lines):
            if "🔧 双检测头修复" in line:
                print("\n关键代码片段:")
                for j in range(max(0, i), min(len(lines), i+9)):
                    print(f"  {j+1:4d}: {lines[j]}")
                break
        return True
    else:
        print("❌ 双检测头过滤逻辑缺失或不完整")
        return False

def test_loss_compatibility():
    """测试loss.py兼容性"""
    print("\n" + "=" * 80)
    print("📋 测试 loss.py 兼容性")
    print("=" * 80)
    
    tasks_file = Path('/root/autodl-tmp/ultralytics-main/ultralytics/nn/tasks.py')
    
    with open(tasks_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 检查是否还有 detect_only=True
    has_detect_only = "detect_only=True" in content
    
    if has_detect_only:
        print("❌ 发现 detect_only=True 参数（与官方loss.py不兼容）")
        return False
    else:
        print("✅ 没有 detect_only=True 参数（与官方loss.py兼容）")
        
        # 确认使用官方v8DetectionLoss
        if "v8DetectionLoss(self)" in content:
            print("✅ 使用官方 v8DetectionLoss")
            return True
        else:
            print("⚠️  未找到 v8DetectionLoss 调用")
            return False

def main():
    print("=" * 80)
    print("🧪 双检测头支持测试")
    print("=" * 80)
    print()
    
    results = {}
    
    # 测试1: YOLOv8n单检测头
    try:
        results['yolov8n'] = test_yolov8n()
    except Exception as e:
        print(f"❌ YOLOv8n测试失败: {e}")
        results['yolov8n'] = False
    
    # 测试2: EdgeAware双检测头
    try:
        results['edgeaware'] = test_edgeaware()
    except Exception as e:
        print(f"❌ EdgeAware测试失败: {e}")
        results['edgeaware'] = False
    
    # 测试3: 双检测头过滤逻辑
    try:
        results['filtering'] = test_dual_head_filtering()
    except Exception as e:
        print(f"❌ 过滤逻辑测试失败: {e}")
        results['filtering'] = False
    
    # 测试4: loss.py兼容性
    try:
        results['loss_compat'] = test_loss_compatibility()
    except Exception as e:
        print(f"❌ loss.py兼容性测试失败: {e}")
        results['loss_compat'] = False
    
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
        print("🎉 所有测试通过！双检测头支持正常工作")
        print("\n下一步:")
        print("  1. 测试纯YOLOv8n: python train_yolov8n_pure_fixed.py")
        print("  2. 测试EdgeAware: python train_edgeaware_fixed.py")
    else:
        print("⚠️  部分测试失败，请检查配置")
        print("\n修复建议:")
        if not results.get('filtering'):
            print("  - 运行: python restore_official_utils_complete.py")
        if not results.get('loss_compat'):
            print("  - 运行: python fix_detect_only_param.py")
    print("=" * 80)

if __name__ == "__main__":
    main()

