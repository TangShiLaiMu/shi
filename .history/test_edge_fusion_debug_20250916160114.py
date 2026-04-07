#!/usr/bin/env python3
"""快速测试EdgeFusion尺寸问题"""

import torch
import torch.nn as nn
import sys
import os
sys.path.append('.')

# 模拟EdgeFusion模块进行独立测试
from ultralytics.nn.modules.network.edge_fusion import EdgeFusion
from ultralytics.nn.modules.network.global_state import global_state

def test_edge_fusion():
    print("🔍 开始EdgeFusion尺寸测试...")
    
    # 创建EdgeFusion实例
    c1 = 256  # 假设输入通道数
    edge_fusion = EdgeFusion(c1, edge_ch=64)
    
    # 创建测试输入（模拟网络特征）
    batch_size = 2
    height, width = 20, 20  # 较小的尺寸便于测试
    
    x = torch.randn(batch_size, c1, height, width)
    print(f"📊 输入x的形状: {x.shape}")
    
    # 模拟边缘特征（从global_state获取）
    edge_features = torch.randn(batch_size, 64, height, width)  # 与x相同的空间尺寸
    global_state.set_edge_features(edge_features)
    print(f"📊 边缘特征形状: {edge_features.shape}")
    
    try:
        # 执行前向传播
        print("🔄 执行EdgeFusion前向传播...")
        output = edge_fusion(x)
        print(f"✅ 成功！输出形状: {output.shape}")
        
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        
        # 如果出错，尝试不同的尺寸组合
        print("\n🔍 尝试不同的尺寸组合...")
        
        # 测试不同的边缘特征尺寸
        for edge_h, edge_w in [(height//2, width//2), (height*2, width*2), (8, 8), (3, 3)]:
            try:
                print(f"\n📊 测试边缘特征尺寸: {edge_h}x{edge_w}")
                edge_features_test = torch.randn(batch_size, 64, edge_h, edge_w)
                global_state.set_edge_features(edge_features_test)
                
                output = edge_fusion(x)
                print(f"✅ 尺寸 {edge_h}x{edge_w} 成功！")
                break
                
            except Exception as e2:
                print(f"❌ 尺寸 {edge_h}x{edge_w} 失败: {e2}")

if __name__ == "__main__":
    test_edge_fusion()
