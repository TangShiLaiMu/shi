#!/usr/bin/env python3
"""
测试边缘傅里叶增强模型
"""

import torch
import yaml
from pathlib import Path

def test_model_loading():
    """测试模型加载"""
    try:
        from ultralytics import YOLO
        
        # 测试模型配置加载
        model_path = "ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml"
        
        print(f"正在测试模型配置: {model_path}")
        
        # 创建模型
        model = YOLO(model_path)
        
        print("✅ 模型创建成功")
        
        # 测试前向传播
        dummy_input = torch.randn(1, 3, 640, 640)
        
        print("正在测试前向传播...")
        with torch.no_grad():
            output = model.model(dummy_input)
        
        print(f"✅ 前向传播成功，输出形状: {[x.shape for x in output] if isinstance(output, (list, tuple)) else output.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ 模型测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_edge_features():
    """测试边缘特征生成"""
    try:
        from ultralytics.nn.modules.network.global_state import global_state
        from ultralytics.nn.modules.network.model3 import OptimizedGSCNN_edge
        
        print("正在测试边缘特征生成...")
        
        # 创建OptimizedGSCNN_edge模块
        edge_module = OptimizedGSCNN_edge(3, 16, 6, 2)
        
        # 测试输入
        dummy_input = torch.randn(2, 3, 640, 640)
        
        # 前向传播
        with torch.no_grad():
            output = edge_module(dummy_input)
        
        print(f"✅ 边缘特征生成成功，输出形状: {output.shape}")
        
        # 检查全局状态中的边缘特征
        edge_features = global_state.get_edge_features()
        if edge_features is not None:
            print(f"✅ 全局边缘特征存储成功，形状: {edge_features.shape}")
        else:
            print("⚠️ 全局边缘特征未存储")
        
        return True
        
    except Exception as e:
        print(f"❌ 边缘特征测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_fourier_processor():
    """测试傅里叶处理器"""
    try:
        from ultralytics.nn.modules.network.fourier_edge_generator import SobelAttentionFourierProcessor
        
        print("正在测试傅里叶处理器...")
        
        # 创建处理器
        processor = SobelAttentionFourierProcessor(ft_terms=8, feature_dim=128)
        
        # 测试输入
        dummy_input = torch.randn(2, 3, 640, 640)
        
        # 前向传播
        with torch.no_grad():
            feature_maps, coeffs = processor(dummy_input)
        
        print(f"✅ 傅里叶处理成功")
        print(f"   特征图形状: {feature_maps.shape}")
        print(f"   系数数量: {len(coeffs)}")
        
        return True
        
    except Exception as e:
        print(f"❌ 傅里叶处理器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主测试函数"""
    print("🧪 开始测试边缘傅里叶增强模型...")
    print("=" * 50)
    
    tests = [
        ("边缘特征生成", test_edge_features),
        ("傅里叶处理器", test_fourier_processor),
        ("模型加载", test_model_loading),
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n📋 测试: {test_name}")
        print("-" * 30)
        result = test_func()
        results.append((test_name, result))
        print()
    
    # 汇总结果
    print("=" * 50)
    print("📊 测试结果汇总:")
    passed = 0
    for test_name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"   {test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\n总计: {passed}/{len(results)} 测试通过")
    
    if passed == len(results):
        print("🎉 所有测试通过！模型修复成功！")
    else:
        print("⚠️ 部分测试失败，需要进一步调试")

if __name__ == "__main__":
    main()
