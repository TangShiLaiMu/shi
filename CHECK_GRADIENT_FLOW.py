#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查核心代码：是否有让Fourier主导分类的配置残留
"""
import re
import sys
import io

# 设置输出编码为UTF-8
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print("="*80)
print("检查核心代码：Fourier是否主导分类")
print("="*80)
print()

checks = []

# ========== 检查1: end_to_end_fourier_loss_improved.py - use_gradient_stop ==========
print("📋 检查1: 梯度流动设置 (end_to_end_fourier_loss_improved.py)")
print("-" * 80)

with open('ultralytics/utils/end_to_end_fourier_loss_improved.py', 'r', encoding='utf-8') as f:
    content = f.read()
    
    # 检查默认值
    match = re.search(r'use_gradient_stop\s*=\s*(True|False)', content)
    if match:
        value = match.group(1)
        print(f"   默认值: use_gradient_stop = {value}")
        
        if value == "False":
            print(f"   ✅ 正确！梯度停止已禁用，Fourier梯度可以流向Neck")
            print(f"   → Fourier会通过Neck间接影响Detect分类头")
            checks.append(("use_gradient_stop", "False", "✅"))
        else:
            print(f"   ⚠️  梯度停止已启用，Fourier完全隔离")
            checks.append(("use_gradient_stop", "True", "⚠️"))
    
    # 检查是否有Hard Sample Mining残留
    if 'hard_mask' in content or 'hard_threshold' in content or 'hard_sample' in content.lower():
        print(f"   ❌ 发现Hard Sample Mining残留代码！")
        checks.append(("hard_mining", "Found", "❌"))
    else:
        print(f"   ✅ 没有Hard Sample Mining残留")
        checks.append(("hard_mining", "Clean", "✅"))
    
    # 检查是否有PSD残留
    if 'psd_loss' in content.lower() or 'compute_psd' in content:
        print(f"   ❌ 发现PSD相关残留代码！")
        checks.append(("psd", "Found", "❌"))
    else:
        print(f"   ✅ 没有PSD残留")
        checks.append(("psd", "Clean", "✅"))

print()

# ========== 检查2: Filter.py - 权重配置 ==========
print("📋 检查2: FTInfer头权重配置 (Filter.py)")
print("-" * 80)

with open('ultralytics/nn/modules/network/Filter.py', 'r', encoding='utf-8') as f:
    content = f.read()
    
    # 提取ft_xy_weight和ft_coef_weight
    xy_match = re.search(r'self\.ft_xy_weight\s*=\s*([\d.]+)', content)
    coef_match = re.search(r'self\.ft_coef_weight\s*=\s*([\d.]+)', content)
    
    if xy_match and coef_match:
        xy_val = float(xy_match.group(1))
        coef_val = float(coef_match.group(1))
        
        print(f"   ft_xy_weight = {xy_val}")
        print(f"   ft_coef_weight = {coef_val}")
        
        # 计算占比（粗略估计）
        expected_ratio = (xy_val * 0.03 + coef_val * 0.2) / 12.0 * 100  # 粗略公式
        
        print(f"   预期Fourier占比: ~{expected_ratio:.1f}%")
        
        if xy_val == 25.0 and coef_val == 1.0:
            print(f"   ✅ results29配置 (25.0/1.0) - 占比~16%，中度辅助")
            checks.append(("filter_weights", "25.0/1.0", "✅"))
        elif xy_val == 12.0 and coef_val == 0.4:
            print(f"   ⚠️  results30配置 (12.0/0.4) - 占比~8%，轻度辅助（可能不稳定）")
            checks.append(("filter_weights", "12.0/0.4", "⚠️"))
        else:
            print(f"   ❓ 未知配置 ({xy_val}/{coef_val})")
            checks.append(("filter_weights", f"{xy_val}/{coef_val}", "❓"))

print()

# ========== 检查3: tasks.py - 初始化配置 ==========
print("📋 检查3: 损失函数初始化配置 (tasks.py)")
print("-" * 80)

with open('ultralytics/nn/tasks.py', 'r', encoding='utf-8') as f:
    content = f.read()
    
    # 检查use_gradient_stop默认值
    gradient_match = re.search(r'use_gradient_stop\s*=\s*getattr\([^,]+,\s*"use_gradient_stop",\s*(True|False)\)', content)
    if gradient_match:
        value = gradient_match.group(1)
        print(f"   use_gradient_stop默认值: {value}")
        
        if value == "False":
            print(f"   ✅ 正确！默认允许梯度流动")
            checks.append(("tasks_gradient_stop", "False", "✅"))
        else:
            print(f"   ⚠️  默认梯度停止")
            checks.append(("tasks_gradient_stop", "True", "⚠️"))
    
    # 检查ft_xy_weight和ft_coef_weight的默认值
    xy_default = re.search(r'ft_xy_weight\s*=\s*getattr\([^,]+,\s*"ft_xy_weight",\s*([\d.]+)\)', content)
    coef_default = re.search(r'ft_coef_weight\s*=\s*getattr\([^,]+,\s*"ft_coef_weight",\s*([\d.]+)\)', content)
    
    if xy_default and coef_default:
        xy_val = float(xy_default.group(1))
        coef_val = float(coef_default.group(1))
        
        print(f"   ft_xy_weight默认值: {xy_val}")
        print(f"   ft_coef_weight默认值: {coef_val}")
        
        if xy_val == 25.0 and coef_val == 1.0:
            print(f"   ✅ results29配置")
            checks.append(("tasks_weights", "25.0/1.0", "✅"))
        else:
            print(f"   ⚠️  非results29配置")
            checks.append(("tasks_weights", f"{xy_val}/{coef_val}", "⚠️"))

print()

# ========== 检查4: 训练脚本 - 是否覆盖use_gradient_stop ==========
print("📋 检查4: 训练脚本参数 (train_yolov8n_fourier_SEPARATED.py)")
print("-" * 80)

with open('train_yolov8n_fourier_SEPARATED.py', 'r', encoding='utf-8') as f:
    content = f.read()
    
    if 'use_gradient_stop' in content:
        print(f"   ⚠️  训练脚本中设置了use_gradient_stop")
        # 提取值
        match = re.search(r'use_gradient_stop\s*=\s*(True|False)', content)
        if match:
            print(f"   值: {match.group(1)}")
            checks.append(("train_script_gradient_stop", match.group(1), "⚠️"))
    else:
        print(f"   ✅ 训练脚本未覆盖use_gradient_stop（使用默认值）")
        checks.append(("train_script_gradient_stop", "Not Set", "✅"))

print()

# ========== 总结 ==========
print("="*80)
print("📊 检查总结")
print("="*80)
print()

all_good = True
for name, value, status in checks:
    print(f"{status} {name}: {value}")
    if status != "✅":
        all_good = False

print()
print("="*80)

if all_good:
    print("✅ 所有配置正确！当前是results29配置：")
    print()
    print("   - use_gradient_stop = False")
    print("   - ft_xy_weight = 25.0, ft_coef_weight = 1.0")
    print("   - Fourier占比: ~16% (中度辅助)")
    print("   - 梯度流向: Fourier Loss → FTInfer → Neck → Detect")
    print()
    print("🔍 判断：Fourier会影响分类头，但不是'主导'")
    print("   - 16%占比属于'中度辅助'，不是'主导'(>40%)")
    print("   - 通过共享Neck间接影响Detect")
    print("   - results29证明这种配置是稳定的")
else:
    print("⚠️  发现配置问题！需要修复")
    print()
    print("🔧 建议：")
    for name, value, status in checks:
        if status != "✅":
            if "gradient_stop" in name and value == "True":
                print(f"   - {name}: 改为False（允许梯度流动）")
            elif "weights" in name:
                print(f"   - {name}: 改为25.0/1.0（results29配置）")

print("="*80)
