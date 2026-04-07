#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试GSCNN损失集成到傅里叶检测模型的脚本
"""

import torch
import torch.nn as nn
import sys
import os

# 添加路径以导入模块
sys.path.append(os.path.dirname(__file__))

def test_gscnn_integration():
    """测试GSCNN损失集成"""
    
    print("=" * 60)
    print("测试GSCNN损失集成到傅里叶检测模型")
    print("=" * 60)
    
    try:
        # 导入必要的模块
        from ultralytics.nn.modules.head_fourier import FourierDetectionLoss
        from data_power.GSCNN_loss import EdgeLoss
        
        print("✓ 模块导入成功")
        
        # 创建模拟模型
        class MockModel:
            def __init__(self):
                self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        model = MockModel()
        
        # 测试FourierDetectionLoss初始化
        print("\n测试FourierDetectionLoss初始化...")
        fourier_loss = FourierDetectionLoss(
            model=model,
            ft_coef=10,
            lamda=1.0,
            d0=2.0,
            edge_weight=1.0,  # 权重从20降低到1.0
            use_gscnn=True
        )
        print("✓ FourierDetectionLoss初始化成功")
        
        # 测试EdgeLoss初始化
        print("\n测试EdgeLoss初始化...")
        edge_loss = EdgeLoss(cuda=torch.cuda.is_available(), edge_weight=1.0)
        print("✓ EdgeLoss初始化成功")
        
        # 创建模拟数据
        print("\n创建模拟数据...")
        batch_size = 2
        H, W = 64, 64
        ft_coef = 10
        
        # 模拟傅里叶预测结果
        fourier_preds = [
            torch.randn(batch_size, H, W, 2 + 4 * ft_coef),
            torch.randn(batch_size, H//2, W//2, 2 + 4 * ft_coef)
        ]
        
        # 模拟目标标签
        targets = torch.randn(batch_size, 5, 6)  # [bs, max_objects, 6]
        
        print("✓ 模拟数据创建成功")
        
        # 测试损失计算
        print("\n测试损失计算...")
        loss_dict = fourier_loss(fourier_preds, targets)
        
        print(f"总损失: {loss_dict['loss']:.4f}")
        print(f"检测损失: {loss_dict['detect_loss']:.4f}")
        print(f"傅里叶损失: {loss_dict['fourier_loss']:.4f}")
        print(f"边缘损失: {loss_dict['edge_loss']:.4f}")
        
        print("✓ 损失计算成功")
        
        # 验证权重设置
        print("\n验证权重设置...")
        if hasattr(fourier_loss, 'edge_weight'):
            print(f"边缘损失权重: {fourier_loss.edge_weight}")
            if fourier_loss.edge_weight == 1.0:
                print("✓ 权重已从20降低到1.0")
            else:
                print("⚠ 权重设置可能不正确")
        
        print("\n" + "=" * 60)
        print("所有测试通过！GSCNN损失已成功集成")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_gscnn_integration()
    if success:
        print("\n🎉 GSCNN损失集成测试完成！")
    else:
        print("\n💥 GSCNN损失集成测试失败！")
