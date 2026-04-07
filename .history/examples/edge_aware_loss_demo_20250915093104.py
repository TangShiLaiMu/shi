#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EdgeAwareLoss 使用示例和功能演示
展示如何使用完善的边缘感知损失函数
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from ultralytics.utils.loss import EdgeAwareLoss

def create_sample_data():
    """创建示例边缘数据"""
    batch_size = 2
    height, width = 128, 128
    
    # 创建模拟的边缘预测（logits）
    edge_preds = []
    for i in range(3):  # 3个不同尺度的预测
        scale_factor = 2 ** i
        h, w = height // scale_factor, width // scale_factor
        pred = torch.randn(batch_size, 1, h, w) * 2.0  # logits
        edge_preds.append(pred)
    
    # 创建模拟的真实边缘图（二值图）
    edge_targets = torch.zeros(batch_size, 1, height, width)
    
    # 添加一些边缘
    for b in range(batch_size):
        # 水平边缘
        edge_targets[b, 0, 30:35, 20:100] = 1.0
        # 垂直边缘
        edge_targets[b, 0, 20:100, 60:65] = 1.0
        # 圆形边缘
        center_y, center_x = 80, 80
        radius = 15
        for y in range(height):
            for x in range(width):
                if abs((y - center_y)**2 + (x - center_x)**2 - radius**2) <= 30:
                    edge_targets[b, 0, y, x] = 1.0
    
    # 创建模拟的傅里叶系数
    ft_coef = 8
    fourier_coeffs = torch.randn(batch_size, 2 + 4 * (ft_coef - 1)) * 0.1
    
    return edge_preds, edge_targets, fourier_coeffs

def demo_basic_usage():
    """演示基本用法"""
    print("🔧 EdgeAwareLoss 基本用法演示")
    print("=" * 50)
    
    # 1. 创建损失函数（默认配置）
    edge_loss = EdgeAwareLoss()
    
    # 2. 准备数据
    edge_preds, edge_targets, fourier_coeffs = create_sample_data()
    
    # 3. 计算损失
    total_loss, loss_dict = edge_loss(edge_preds, edge_targets)
    
    # 4. 显示结果
    print(f"总损失: {total_loss.item():.6f}")
    print(f"各项损失分解:")
    for key, value in loss_dict.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.item():.6f}")
        else:
            print(f"  {key}: {value}")
    
    return edge_loss, loss_dict

def demo_advanced_configuration():
    """演示高级配置"""
    print("\n🚀 EdgeAwareLoss 高级配置演示")
    print("=" * 50)
    
    # 创建自定义配置的损失函数
    edge_loss = EdgeAwareLoss(
        edge_weight=2.0,          # 增加边缘损失权重
        grad_weight=1.0,          # 增加梯度损失权重
        fourier_weight=0.5,       # 启用傅里叶损失
        shape_weight=0.3,         # 调整形状损失权重
        use_class_balance=True,   # 启用类别平衡
        use_grad_loss=True,       # 启用梯度损失
        use_fourier_loss=True,    # 启用傅里叶损失
        use_shape_loss=True       # 启用形状损失
    )
    
    # 准备数据
    edge_preds, edge_targets, fourier_coeffs = create_sample_data()
    
    # 计算包含傅里叶损失的完整损失
    total_loss, loss_dict = edge_loss(edge_preds, edge_targets, fourier_coeffs)
    
    print(f"高级配置总损失: {total_loss.item():.6f}")
    print(f"各项损失分解:")
    for key, value in loss_dict.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.item():.6f}")
        else:
            print(f"  {key}: {value}")
    
    return edge_loss, loss_dict

def demo_loss_components():
    """演示各个损失组件的功能"""
    print("\n🔍 各个损失组件功能演示")
    print("=" * 50)
    
    edge_preds, edge_targets, fourier_coeffs = create_sample_data()
    
    # 只使用边缘损失
    edge_only = EdgeAwareLoss(
        edge_weight=1.0, grad_weight=0.0, shape_weight=0.0, fourier_weight=0.0,
        use_grad_loss=False, use_shape_loss=False, use_fourier_loss=False
    )
    loss_edge, _ = edge_only(edge_preds, edge_targets)
    print(f"仅边缘损失: {loss_edge.item():.6f}")
    
    # 只使用梯度损失
    grad_only = EdgeAwareLoss(
        edge_weight=0.0, grad_weight=1.0, shape_weight=0.0, fourier_weight=0.0,
        use_grad_loss=True, use_shape_loss=False, use_fourier_loss=False
    )
    loss_grad, _ = grad_only(edge_preds, edge_targets)
    print(f"仅梯度损失: {loss_grad.item():.6f}")
    
    # 只使用形状损失
    shape_only = EdgeAwareLoss(
        edge_weight=0.0, grad_weight=0.0, shape_weight=1.0, fourier_weight=0.0,
        use_grad_loss=False, use_shape_loss=True, use_fourier_loss=False
    )
    loss_shape, _ = shape_only(edge_preds, edge_targets)
    print(f"仅形状损失: {loss_shape.item():.6f}")
    
    # 只使用傅里叶损失
    fourier_only = EdgeAwareLoss(
        edge_weight=0.0, grad_weight=0.0, shape_weight=0.0, fourier_weight=1.0,
        use_grad_loss=False, use_shape_loss=False, use_fourier_loss=True
    )
    loss_fourier, _ = fourier_only(edge_preds, edge_targets, fourier_coeffs)
    print(f"仅傅里叶损失: {loss_fourier.item():.6f}")

def demo_training_integration():
    """演示训练集成"""
    print("\n🎯 训练集成演示")
    print("=" * 50)
    
    # 模拟训练步骤
    class MockEdgeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
            self.conv2 = nn.Conv2d(64, 32, 3, padding=1)
            self.edge_head = nn.Conv2d(32, 1, 1)
        
        def forward(self, x):
            x = torch.relu(self.conv1(x))
            x = torch.relu(self.conv2(x))
            edge_pred = self.edge_head(x)
            return edge_pred
    
    # 创建模型和损失函数
    model = MockEdgeModel()
    edge_loss_fn = EdgeAwareLoss(
        edge_weight=1.0,
        grad_weight=0.5,
        shape_weight=0.2,
        use_class_balance=True,
        use_grad_loss=True,
        use_shape_loss=True
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # 模拟训练数据
    batch_size = 4
    input_img = torch.randn(batch_size, 3, 128, 128)
    edge_targets = torch.randint(0, 2, (batch_size, 1, 128, 128)).float()
    
    # 训练步骤
    model.train()
    optimizer.zero_grad()
    
    # 前向传播
    edge_pred = model(input_img)
    
    # 计算损失
    loss, loss_dict = edge_loss_fn([edge_pred], edge_targets)
    
    # 反向传播
    loss.backward()
    optimizer.step()
    
    print(f"训练步骤完成")
    print(f"训练损失: {loss.item():.6f}")
    print(f"梯度范数: {torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf')):.6f}")

def main():
    """主函数"""
    print("🎨 EdgeAwareLoss 完整功能演示")
    print("=" * 60)
    
    # 基本用法演示
    demo_basic_usage()
    
    # 高级配置演示
    demo_advanced_configuration()
    
    # 各组件功能演示
    demo_loss_components()
    
    # 训练集成演示
    demo_training_integration()
    
    print("\n✅ 所有演示完成!")
    print("\n📚 EdgeAwareLoss 功能总结:")
    print("1. 🎯 类别平衡的二元交叉熵损失 - 处理边缘/非边缘样本不平衡")
    print("2. 📐 梯度幅值损失 - 确保预测边缘的梯度特征与真实边缘一致")
    print("3. 📏 多尺度边缘损失 - 支持多个预测层的边缘损失计算")
    print("4. 🌊 傅里叶增强损失 - 可选的傅里叶系数约束")
    print("5. 🔗 形状一致性损失 - 确保边缘形状的连续性")
    print("6. ⚙️  灵活配置 - 可根据需求开启/关闭各个损失组件")
    print("7. 🔄 自动尺寸匹配 - 自动处理不同尺度的预测和目标")

if __name__ == "__main__":
    main()
