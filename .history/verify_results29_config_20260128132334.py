#!/usr/bin/env python3
"""
验证代码是否已正确配置为 results29 版本
"""

import sys
import os

print("="*80)
print("🔍 Results29 配置验证")
print("="*80)
print()

errors = []
warnings = []
success = []

# 1. 检查 Filter.py 的权重配置
print("1️⃣ 检查 Filter.py 傅里叶权重...")
try:
    with open('ultralytics/nn/modules/network/Filter.py', 'r', encoding='utf-8') as f:
        content = f.read()
        if 'self.ft_xy_weight = 25.0' in content:
            success.append("✅ Filter.py: ft_xy_weight = 25.0 (正确)")
        else:
            errors.append("❌ Filter.py: ft_xy_weight 不是 25.0")
            
        if 'self.ft_coef_weight = 1.0' in content:
            success.append("✅ Filter.py: ft_coef_weight = 1.0 (正确)")
        else:
            errors.append("❌ Filter.py: ft_coef_weight 不是 1.0")
except Exception as e:
    errors.append(f"❌ 无法读取 Filter.py: {e}")

print()

# 2. 检查训练脚本配置
print("2️⃣ 检查训练脚本配置...")
try:
    with open('train_yolov8n_fourier_SEPARATED.py', 'r', encoding='utf-8') as f:
        content = f.read()
        
        # 检查epochs
        if 'epochs=100' in content:
            success.append("✅ 训练脚本: epochs = 100 (正确)")
        else:
            errors.append("❌ 训练脚本: epochs 不是 100")
            
        # 检查mixup
        if 'mixup=0.0' in content:
            success.append("✅ 训练脚本: mixup = 0.0 (正确)")
        else:
            errors.append("❌ 训练脚本: mixup 不是 0.0")
            
        # 检查scale
        if 'scale=0.5' in content:
            success.append("✅ 训练脚本: scale = 0.5 (正确)")
        else:
            errors.append("❌ 训练脚本: scale 不是 0.5")
            
        # 检查degrees
        if 'degrees=0.0' in content:
            success.append("✅ 训练脚本: degrees = 0.0 (正确)")
        else:
            errors.append("❌ 训练脚本: degrees 不是 0.0")
            
except Exception as e:
    errors.append(f"❌ 无法读取训练脚本: {e}")

print()

# 3. 检查 tasks.py 默认值
print("3️⃣ 检查 tasks.py 默认权重...")
try:
    with open('ultralytics/nn/tasks.py', 'r', encoding='utf-8') as f:
        content = f.read()
        
        if 'ft_xy_weight", 25.0' in content:
            success.append("✅ tasks.py: 默认 ft_xy_weight = 25.0 (正确)")
        else:
            warnings.append("⚠️  tasks.py: ft_xy_weight 默认值可能不是 25.0")
            
        if 'ft_coef_weight", 1.0' in content:
            success.append("✅ tasks.py: 默认 ft_coef_weight = 1.0 (正确)")
        else:
            warnings.append("⚠️  tasks.py: ft_coef_weight 默认值可能不是 1.0")
            
except Exception as e:
    errors.append(f"❌ 无法读取 tasks.py: {e}")

print()

# 4. 检查损失函数默认值
print("4️⃣ 检查损失函数默认权重...")
try:
    with open('ultralytics/utils/end_to_end_fourier_loss_improved.py', 'r', encoding='utf-8') as f:
        content = f.read()
        
        if 'ft_coef_weight=1.0' in content:
            success.append("✅ 损失函数: 默认 ft_coef_weight = 1.0 (正确)")
        else:
            warnings.append("⚠️  损失函数: ft_coef_weight 默认值可能不是 1.0")
            
        if 'ft_xy_weight=25.0' in content:
            success.append("✅ 损失函数: 默认 ft_xy_weight = 25.0 (正确)")
        else:
            warnings.append("⚠️  损失函数: ft_xy_weight 默认值可能不是 25.0")
            
except Exception as e:
    errors.append(f"❌ 无法读取损失函数文件: {e}")

print()
print("="*80)
print("📊 验证结果汇总")
print("="*80)
print()

# 显示成功项
if success:
    print("✅ 正确配置:")
    for item in success:
        print(f"  {item}")
    print()

# 显示警告
if warnings:
    print("⚠️  警告:")
    for item in warnings:
        print(f"  {item}")
    print()

# 显示错误
if errors:
    print("❌ 错误 (需要修复):")
    for item in errors:
        print(f"  {item}")
    print()
    print("❌ 配置验证失败！请根据上述错误信息修复配置。")
    sys.exit(1)
else:
    print("="*80)
    print("🎉 配置验证成功！所有配置已正确设置为 results29 版本")
    print("="*80)
    print()
    print("📋 Results29 配置总结:")
    print("  - 傅里叶权重: ft_xy=25.0, ft_coef=1.0")
    print("  - 训练轮数: 100 epochs")
    print("  - 数据增强: Mosaic=1.0, Mixup=0.0, Scale=0.5, Degrees=0.0")
    print()
    print("✅ 现在可以开始训练了！")
    print()
    print("运行命令:")
    print("  python train_yolov8n_fourier_SEPARATED.py")
    print()

print("="*80)
