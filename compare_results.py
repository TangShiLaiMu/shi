#!/usr/bin/env python3
"""
对比results29和results37的稳定性
"""
import pandas as pd
import numpy as np

# 读取数据
r29 = pd.read_csv('runs/results29.csv')
r37 = pd.read_csv('runs/results37.csv')

print('='*80)
print('📊 results29 vs results37 稳定性对比')
print('='*80)
print()

# 计算mAP50的标准差（波动）
map50_29 = r29['metrics/mAP50(B)'].values[10:30]  # Epoch 10-30
map50_37 = r37['metrics/mAP50(B)'].values[10:30]

print('Epoch 10-30的mAP50波动：')
print(f'  results29: 均值={map50_29.mean():.4f}, 标准差={map50_29.std():.4f}')
print(f'  results37: 均值={map50_37.mean():.4f}, 标准差={map50_37.std():.4f}')
print(f'  波动比: {map50_37.std() / map50_29.std():.2f}x')
print()

# 检查Fourier loss占比
print('Fourier Loss占比（第1个epoch）：')
det29 = r29.iloc[0]['train/box_loss'] + r29.iloc[0]['train/cls_loss'] + r29.iloc[0]['train/dfl_loss']
ft29 = r29.iloc[0]['train/ft_total_loss']
ratio29 = ft29/det29*100
print(f'  results29: ft_total={ft29:.3f}, detection={det29:.3f}, 占比={ratio29:.1f}%')

det37 = r37.iloc[0]['train/box_loss'] + r37.iloc[0]['train/cls_loss'] + r37.iloc[0]['train/dfl_loss']
ft37 = r37.iloc[0]['train/ft_total_loss']
ratio37 = ft37/det37*100
print(f'  results37: ft_total={ft37:.3f}, detection={det37:.3f}, 占比={ratio37:.1f}%')
print()

# 检查是否Fourier主导
if ratio29 > 50:
    print(f'  ❌ results29: Fourier占比{ratio29:.1f}% > 50%, 可能主导分类！')
elif ratio29 > 30:
    print(f'  ⚠️  results29: Fourier占比{ratio29:.1f}%，影响较大')
else:
    print(f'  ✅ results29: Fourier占比{ratio29:.1f}%，正常辅助')

if ratio37 > 50:
    print(f'  ❌ results37: Fourier占比{ratio37:.1f}% > 50%, 可能主导分类！')
elif ratio37 > 30:
    print(f'  ⚠️  results37: Fourier占比{ratio37:.1f}%，影响较大')
else:
    print(f'  ✅ results37: Fourier占比{ratio37:.1f}%，正常辅助')
print()

# 检查cls_loss波动（分类稳定性指标）
print('分类损失波动（Epoch 10-30）：')
cls29 = r29['train/cls_loss'].values[10:30]
cls37 = r37['train/cls_loss'].values[10:30]
print(f'  results29 cls_loss: 均值={cls29.mean():.4f}, 标准差={cls29.std():.4f}')
print(f'  results37 cls_loss: 均值={cls37.mean():.4f}, 标准差={cls37.std():.4f}')
print(f'  波动比: {cls37.std() / cls29.std():.2f}x')
print()

# 检查是否过拟合
print('过拟合检查（train/val loss比值）：')
for name, df in [('results29', r29), ('results37', r37)]:
    if len(df) >= 40:
        epoch20 = df.iloc[19]
        epoch30 = df.iloc[29]
        epoch40 = df.iloc[39]
        
        for ep, row in [(20, epoch20), (30, epoch30), (40, epoch40)]:
            train_loss = row['train/box_loss'] + row['train/cls_loss'] + row['train/dfl_loss']
            val_loss = row['val/box_loss'] + row['val/cls_loss'] + row['val/dfl_loss']
            ratio = val_loss / train_loss
            print(f'  {name} Epoch{ep}: train={train_loss:.2f}, val={val_loss:.2f}, ratio={ratio:.2f}x')
        print()

print('='*80)
print('🔍 结论：')
print()

# 波动分析
if map50_37.std() > map50_29.std() * 1.5:
    print('❌ results37波动明显大于results29')
    print('   可能原因：')
    print('   1. Fourier权重配置不同')
    print('   2. 训练不稳定')
else:
    print('✅ results37波动与results29相当')

print()

# Fourier占比分析
if abs(ratio29 - ratio37) > 5:
    print(f'⚠️  Fourier占比差异大：results29={ratio29:.1f}% vs results37={ratio37:.1f}%')
    print('   这可能导致训练行为不同')
else:
    print(f'✅ Fourier占比接近：results29={ratio29:.1f}% vs results37={ratio37:.1f}%')

print('='*80)
