#!/usr/bin/env python3
"""
🔍 简单直接的.ft文件使用验证
不创建数据集，直接检查文件和训练日志
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from pathlib import Path
import numpy as np

print("="*80)
print("🔍 简单验证.ft文件是否被使用")
print("="*80)
print()

# ========== 1. 检查.ft文件是否存在 ==========
print("📋 [检查1] .ft文件是否存在？")
print()

train_dir = Path("/root/autodl-tmp/calibration_dataset/train")
ft_files = list(train_dir.glob("*.ft"))

print(f"✅ 找到 {len(ft_files)} 个.ft文件")
print()

if len(ft_files) == 0:
    print("❌ 错误：没有找到.ft文件！")
    print("   .ft文件应该在: /root/autodl-tmp/calibration_dataset/train/")
    exit(1)

# 检查前3个文件
print("📄 前3个.ft文件内容检查:")
print()

ft_data_samples = []
for ft_file in ft_files[:3]:
    with open(ft_file, 'r') as f:
        lines = f.read().strip().splitlines()
        if len(lines) > 0:
            parts = lines[0].split()
            class_id = int(parts[0])
            coeffs = [float(x) for x in parts[1:]]
            
            print(f"📄 {ft_file.name}")
            print(f"   对象数: {len(lines)}")
            print(f"   第一行: class={class_id}, 维度={len(coeffs)}")
            print(f"   系数范围: [{min(coeffs):.4f}, {max(coeffs):.4f}]")
            print(f"   系数均值: {np.mean(np.abs(coeffs)):.4f}")
            
            # 存储用于判断
            ft_data_samples.append({
                'file': ft_file.name,
                'coeffs': coeffs,
                'mean': np.mean(np.abs(coeffs)),
                'range': (min(coeffs), max(coeffs))
            })
            print()

# ========== 2. 判断数据类型 ==========
print("📋 [检查2] 数据类型判断")
print()

if ft_data_samples:
    avg_mean = np.mean([s['mean'] for s in ft_data_samples])
    avg_range = np.mean([max(abs(s['range'][0]), abs(s['range'][1])) for s in ft_data_samples])
    
    print(f"平均系数绝对值均值: {avg_mean:.4f}")
    print(f"平均系数范围: ±{avg_range:.4f}")
    print()
    
    if avg_mean < 0.001:
        print("⚠️  判断：系数非常小 → 可能是矩形bbox生成的")
        print("   真实轮廓数据通常系数均值 > 0.01")
    elif avg_mean < 0.01:
        print("❓ 判断：系数较小 → 可能是简单形状或归一化差异")
    else:
        print("✅ 判断：系数有显著变化 → 很可能是真实轮廓数据")

print()

# ========== 3. 检查训练配置 ==========
print("📋 [检查3] 训练配置是否正确？")
print()

# 检查训练脚本
train_scripts = [
    'train_yolov8n_fourier_FINAL_FIX.py',
    'train_yolov8n_fourier_SEPARATED.py',
    'train_yolov8n_fourier_NO_AUGMENT.py'
]

for script in train_scripts:
    if Path(script).exists():
        print(f"✅ 找到训练脚本: {script}")

print()

# 检查safe.yaml
safe_yaml = Path('datasets/safe.yaml')
if safe_yaml.exists():
    print("✅ 找到数据集配置: datasets/safe.yaml")
    with open(safe_yaml, 'r') as f:
        content = f.read()
        if 'ft_coef' in content:
            print("   ✅ 配置中包含 ft_coef 参数")
        else:
            print("   ⚠️  配置中没有 ft_coef 参数（可能从模型配置读取）")
else:
    print("⚠️  未找到 datasets/safe.yaml")

print()

# ========== 4. 检查模型配置 ==========
print("📋 [检查4] 模型配置检查")
print()

model_yaml = Path('ultralytics/cfg/models/v8/yolov8n-Fourier-Separated.yaml')
if model_yaml.exists():
    print("✅ 找到模型配置: yolov8n-Fourier-Separated.yaml")
    with open(model_yaml, 'r') as f:
        content = f.read()
        if 'ft_num: 4' in content or 'ft_coef: 4' in content:
            print("   ✅ 模型配置 ft_num=4 (对应18维傅里叶系数)")
        else:
            print("   ⚠️  未找到 ft_num/ft_coef 配置")
else:
    print("⚠️  未找到模型配置文件")

print()

# ========== 5. 提供验证建议 ==========
print("="*80)
print("📊 验证总结")
print("="*80)
print()

if len(ft_files) > 0:
    print("✅ .ft文件存在")
else:
    print("❌ .ft文件不存在")

if ft_data_samples:
    if avg_mean > 0.01:
        print("✅ .ft文件包含真实轮廓数据（系数有显著变化）")
    else:
        print("⚠️  .ft文件可能是矩形数据（系数很小）")

print()
print("🔍 如何确认训练时是否真正使用？")
print()
print("方法1: 查看训练日志（推荐）")
print("  运行训练后，检查第一个batch的输出：")
print("  ✅ 看到: '✅ 从.ft文件加载真实轮廓数据'")
print("  ✅ 看到: '预测范围: [-1.0, 1.0]' (Tanh约束)")
print("  ✅ 看到: '目标范围: [-0.3, 0.3]' (真实轮廓)")
print()
print("方法2: 检查损失值")
print("  ft_xy_loss:    0.015-0.025 (合理范围)")
print("  ft_coef_loss:  0.0005-0.002 (合理范围)")
print("  如果这两个值是0或NaN，说明没有使用")
print()
print("方法3: 对比实验")
print("  - 删除所有.ft文件")
print("  - 重新训练")
print("  - 对比性能差异")
print("  如果性能一样 → 没有真正使用.ft文件")
print()

# ========== 6. 下一步操作 ==========
print("="*80)
print("🚀 建议的下一步操作")
print("="*80)
print()

print("1️⃣  删除缓存（重要！）:")
print("   rm -f /root/autodl-tmp/calibration_dataset/train/labels.cache")
print("   rm -f /root/autodl-tmp/calibration_dataset/valid/labels.cache")
print()

print("2️⃣  开始训练:")
print("   cd /root/autodl-tmp/ultralytics-main")
print("   bash RUN_FINAL_FIX.sh")
print()

print("3️⃣  监控训练日志:")
print("   - 第一个batch的 '系数对比' 输出")
print("   - 预测范围应该在 [-1, 1] (Tanh约束)")
print("   - 目标范围应该在 [-0.3, 0.3] (真实轮廓)")
print("   - ft_xy_loss 和 ft_coef_loss 应该非零")
print()

print("4️⃣  验证学习效果:")
print("   - 检查 ft_coef_loss 是否稳定下降")
print("   - 对比 mAP50 是否超过 baseline (0.719)")
print()

print("="*80)
print("✅ 简单验证完成！")
print("="*80)

