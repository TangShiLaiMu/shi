#!/usr/bin/env python3
"""
分析results19.csv的训练结果
"""
import pandas as pd
import numpy as np

# 读取CSV
df = pd.read_csv('runs/results19.csv', skipinitialspace=True)

# 提取关键指标
mAP50 = df['metrics/mAP50(B)'].values
mAP50_95 = df['metrics/mAP50-95(B)'].values
ft_xy_loss = df['train/ft_xy_loss'].values
ft_coef_loss = df['train/ft_coef_loss'].values
epochs = df['epoch'].values

# 找到最高mAP50
best_epoch = np.argmax(mAP50)
best_mAP50 = mAP50[best_epoch]
best_mAP50_95 = mAP50_95[best_epoch]

print("="*80)
print("📊 Results19 训练结果分析")
print("="*80)
print()

print("🎯 最佳性能:")
print(f"  最佳 epoch: {int(epochs[best_epoch])}")
print(f"  最佳 mAP50: {best_mAP50:.4f}")
print(f"  最佳 mAP50-95: {best_mAP50_95:.4f}")
print()

print("📈 性能对比:")
print(f"  YOLOv8n baseline:           0.719")
print(f"  results18 (无Tanh):          0.639  (-11.1%)")
print(f"  results19 (有Tanh):          {best_mAP50:.4f}  ({(best_mAP50-0.719)/0.719*100:+.1f}%)")
print()

print("📉 训练曲线:")
print(f"  Epoch 1:  mAP50={mAP50[0]:.4f}")
print(f"  Epoch 10: mAP50={mAP50[9]:.4f}")
print(f"  Epoch 20: mAP50={mAP50[19]:.4f}")
print(f"  Epoch 40: mAP50={mAP50[39]:.4f}")
print(f"  Epoch 60: mAP50={mAP50[59]:.4f}")
print(f"  Epoch 80: mAP50={mAP50[79]:.4f}")
print()

print("🔍 傅里叶损失变化:")
print(f"  Epoch 1:  ft_xy={ft_xy_loss[0]:.5f}, ft_coef={ft_coef_loss[0]:.5f}")
print(f"  Epoch 40: ft_xy={ft_xy_loss[39]:.5f}, ft_coef={ft_coef_loss[39]:.5f}")
print(f"  Epoch 80: ft_xy={ft_xy_loss[79]:.5f}, ft_coef={ft_coef_loss[79]:.5f}")
print()

# 检查是否收敛
last_10_mean = np.mean(mAP50[-10:])
last_10_std = np.std(mAP50[-10:])
print("🔍 收敛性分析:")
print(f"  最后10个epoch的mAP50均值: {last_10_mean:.4f}")
print(f"  最后10个epoch的mAP50标准差: {last_10_std:.4f}")
if last_10_std < 0.005:
    print("  ✅ 训练已收敛（标准差 < 0.005）")
else:
    print("  ⚠️  训练可能未完全收敛")
print()

# 分析问题
print("="*80)
print("🔍 问题分析")
print("="*80)
print()

if best_mAP50 < 0.639:
    print("❌ 性能比results18更差！")
    print()
    print("可能原因:")
    print("  1. Tanh约束太激进？真实轮廓系数范围 [-0.256, 0.182]")
    print("     但Tanh限制到 [-1, 1]，可能需要缩放？")
    print("  2. 傅里叶损失权重过小？")
    print(f"     ft_xy_weight=0.1, ft_coef_weight=0.004")
    print("  3. 训练epochs不够？mAP50仍在波动")
    print()
elif best_mAP50 < 0.719:
    print("⚠️  性能改善但仍低于baseline")
    print()
    print("可能原因:")
    print("  1. 傅里叶头的贡献不足")
    print("  2. 需要调整损失权重")
    print("  3. 需要更长时间训练")
    print()
else:
    print("✅ 成功超越baseline！")
    print()

print("="*80)





