#!/usr/bin/env python3
"""
验证傅里叶损失权重是否正确加载
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

import torch
from ultralytics import YOLO

print("="*80)
print("🔍 验证傅里叶损失权重加载")
print("="*80)
print()

# 创建模型
print("步骤1：创建模型...")
model = YOLO('ultralytics/cfg/models/v8/yolov8n-Fourier-Pure.yaml')
model.model.train()

print()
print("步骤2：检查FTInfer头的权重...")
ftinfer_head = None
for i, m in enumerate(model.model.model):
    if hasattr(m, 'ft_coef'):
        ftinfer_head = m
        print(f"  ✅ 找到FTInfer头（层{i}）")
        print(f"     ft_coef: {m.ft_coef}")
        print(f"     ft_xy_weight: {m.ft_xy_weight}")
        print(f"     ft_coef_weight: {m.ft_coef_weight}")
        print(f"     n_loop: {m.n_loop}")
        print(f"     ec: {m.ec}")
        print(f"     cm: {m.cm.tolist() if hasattr(m, 'cm') else 'None'}")
        break

if ftinfer_head is None:
    print("  ❌ 未找到FTInfer头")
    sys.exit(1)

print()
print("步骤3：初始化损失函数...")

# 准备假数据
batch = {
    'img': torch.randn(2, 3, 640, 640),
    'cls': torch.randint(0, 8, (5, 1)).float(),
    'bboxes': torch.rand(5, 4),
    'batch_idx': torch.tensor([0, 0, 0, 1, 1]),
    'fourier_targets': torch.randn(5, 14),  # term=3
    'ft_batch_idx': torch.tensor([0, 0, 0, 1, 1]),
}

# 触发损失函数初始化
print("  调用model.init_criterion()...")
criterion = model.model.init_criterion()

print()
print("步骤4：检查损失函数的权重...")
if hasattr(criterion, 'ft_xy_weight'):
    print(f"  ✅ 损失函数中的权重:")
    print(f"     ft_xy_weight: {criterion.ft_xy_weight}")
    print(f"     ft_coef_weight: {criterion.ft_coef_weight}")
    print(f"     n_loop: {criterion.n_loop}")
    print(f"     ec: {criterion.ec}")
    
    print()
    print("="*80)
    print("🎯 验证结果")
    print("="*80)
    
    if criterion.ft_xy_weight == 1.0 and criterion.ft_coef_weight == 0.04:
        print("✅ 成功！权重正确加载（1.0 / 0.04）")
        print("   新权重是旧权重的10倍")
        print("   预期傅里叶损失占比将从0.05%提升到0.5%")
    elif criterion.ft_xy_weight == 0.1 and criterion.ft_coef_weight == 0.004:
        print("❌ 失败！仍在使用旧权重（0.1 / 0.004）")
        print("   可能原因：")
        print("   1. Filter.py修改未生效")
        print("   2. 损失函数未从FTInfer头读取")
        print("   3. 需要重新创建模型")
    else:
        print(f"⚠️  未知权重: {criterion.ft_xy_weight} / {criterion.ft_coef_weight}")
else:
    print("  ❌ 损失函数中没有ft_xy_weight属性")

print("="*80)

