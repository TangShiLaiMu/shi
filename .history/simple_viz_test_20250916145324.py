#!/usr/bin/env python3
"""
简化的可视化功能测试
"""

import torch
import torch.nn as nn
from ultralytics.utils.feature_visualizer import (
    enable_feature_visualization, 
    disable_feature_visualization,
    FeatureVisualizationMixin,
    visualize_feature_map
)

class TestModule(nn.Module, FeatureVisualizationMixin):
    """测试模块"""
    
    def __init__(self):
        super().__init__()
        FeatureVisualizationMixin.__init__(self)
        self._set_viz_module_name("test_module")
        
        self.conv = nn.Conv2d(3, 16, 3, padding=1)
        
    def forward(self, x):
        # 可视化输入
        self._visualize_features(x, "input", "original")
        
        # 执行卷积
        output = self.conv(x)
        
        # 可视化输出
        self._visualize_features(output, "conv_output", "processed")
        
        return output

def test_visualization():
    print("🧪 测试集成的特征可视化功能")
    print("=" * 40)
    
    # 1. 启用可视化
    print("✅ 启用可视化...")
    enable_feature_visualization(
        save_dir="simple_viz_test",
        save_every_n_steps=1,  # 每步都保存
        modules={'test_module': True},
        max_channels=8,
        async_save=False  # 同步保存便于测试
    )
    
    # 2. 创建测试模块
    print("🔧 创建测试模块...")
    model = TestModule()
    
    # 3. 创建测试数据
    print("📊 创建测试数据...")
    test_input = torch.randn(1, 3, 64, 64)  # [B, C, H, W]
    
    # 4. 运行测试
    print("🚀 运行前向传播...")
    try:
        with torch.no_grad():
            output = model(test_input)
        print(f"✅ 前向传播成功，输出形状: {output.shape}")
        
        # 5. 检查输出
        import os
        from pathlib import Path
        
        output_dir = Path("simple_viz_test")
        if output_dir.exists():
            files = list(output_dir.glob("**/*.png"))
            print(f"📁 生成了 {len(files)} 个可视化文件")
            
            for file in files:
                print(f"   📄 {file}")
                
            if len(files) > 0:
                print("🎉 可视化功能正常工作!")
            else:
                print("⚠️  未生成可视化文件")
        else:
            print("❌ 输出目录不存在")
            
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 6. 禁用可视化
    print("🔴 禁用可视化...")
    disable_feature_visualization()
    
    print("✅ 测试完成!")

if __name__ == "__main__":
    test_visualization()
