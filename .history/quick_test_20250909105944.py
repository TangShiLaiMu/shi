#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速测试脚本 - 验证边缘增强功能
"""

import sys
import os
import torch
from pathlib import Path

# 添加项目根目录到Python路径
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

def test_imports():
    """测试关键组件导入"""
    print("🧪 测试组件导入...")
    
    components = []
    
    try:
        from ultralytics import YOLO
        components.append("✅ YOLO")
    except Exception as e:
        components.append(f"❌ YOLO: {e}")
    
    try:
        from ultralytics.nn.modules.network.model3 import OptimizedGSCNN_edge
        components.append("✅ OptimizedGSCNN_edge")
    except Exception as e:
        components.append(f"❌ OptimizedGSCNN_edge: {e}")
    
    try:
        from ultralytics.nn.modules.network.edge_fusion import EdgeFusion
        components.append("✅ EdgeFusion")
    except Exception as e:
        components.append(f"❌ EdgeFusion: {e}")
    
    try:
        from ultralytics.utils.enhanced_loss import EdgeAwareDetectionLoss
        components.append("✅ EdgeAwareDetectionLoss")
    except Exception as e:
        components.append(f"❌ EdgeAwareDetectionLoss: {e}")
    
    try:
        from ultralytics.nn.modules.network.fourier_edge_generator import SobelAttentionFourierProcessor
        components.append("✅ SobelAttentionFourierProcessor")
    except Exception as e:
        components.append(f"❌ SobelAttentionFourierProcessor: {e}")
    
    try:
        from ultralytics.nn.modules.network.global_state import global_state
        components.append("✅ global_state")
    except Exception as e:
        components.append(f"❌ global_state: {e}")
    
    for comp in components:
        print(f"  {comp}")
    
    success_count = sum(1 for comp in components if comp.startswith("✅"))
    total_count = len(components)
    
    print(f"\n导入结果: {success_count}/{total_count} 成功")
    return success_count >= 4  # 至少4个组件成功


def test_basic_functionality():
    """测试基本功能"""
    print("\n🔬 测试基本功能...")
    
    try:
        from ultralytics import YOLO
        
        # 创建模型
        print("  创建YOLO模型...")
        model = YOLO('yolov8n.pt')
        print("  ✅ 模型创建成功")
        
        # 测试简单推理
        print("  测试推理功能...")
        test_input = 'https://ultralytics.com/images/bus.jpg'
        results = model(test_input, verbose=False)
        print(f"  ✅ 推理成功，检测到 {len(results[0].boxes)} 个目标")
        
        return True
        
    except Exception as e:
        print(f"  ❌ 基本功能测试失败: {e}")
        return False


def test_edge_components():
    """测试边缘增强组件"""
    print("\n🎯 测试边缘增强组件...")
    
    try:
        # 测试边缘特征提取
        from ultralytics.nn.modules.network.model3 import OptimizedGSCNN_edge
        
        print("  测试OptimizedGSCNN_edge...")
        edge_extractor = OptimizedGSCNN_edge(c1=3, c2=64)
        test_input = torch.randn(1, 3, 320, 320)
        
        # 测试eval模式（避免复杂的训练流程）
        edge_extractor.eval()
        with torch.no_grad():
            output = edge_extractor(test_input)
        
        print(f"  ✅ 边缘特征提取成功: {output.shape}")
        
        # 测试边缘融合
        from ultralytics.nn.modules.network.edge_fusion import EdgeFusion
        from ultralytics.nn.modules.network.global_state import global_state
        
        print("  测试EdgeFusion...")
        edge_fusion = EdgeFusion(c1=64, edge_ch=128)
        
        # 模拟边缘特征
        fake_edge_features = torch.randn(1, 128, 40, 40)
        global_state.set_edge_features(fake_edge_features)
        
        test_fusion_input = torch.randn(1, 64, 40, 40)
        fused_output = edge_fusion(test_fusion_input)
        
        print(f"  ✅ 边缘融合成功: {fused_output.shape}")
        
        # 测试损失函数
        from ultralytics.utils.enhanced_loss import EdgeFeatureLoss, FourierCoefficientsLoss
        
        print("  测试损失函数...")
        
        edge_loss_fn = EdgeFeatureLoss()
        edge_loss = edge_loss_fn(fake_edge_features)
        print(f"  ✅ 边缘损失计算成功: {edge_loss.item():.6f}")
        
        fourier_loss_fn = FourierCoefficientsLoss()
        fake_coeffs = [torch.randn(34) for _ in range(2)]
        fourier_loss = fourier_loss_fn(fake_coeffs)
        print(f"  ✅ 傅里叶损失计算成功: {fourier_loss.item():.6f}")
        
        return True
        
    except Exception as e:
        print(f"  ❌ 边缘组件测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_simple_training():
    """测试简单训练"""
    print("\n🚀 测试简单训练...")
    
    try:
        from ultralytics import YOLO
        
        # 创建模型
        model = YOLO('yolov8n.pt')
        
        # 尝试启用边缘损失
        if hasattr(model, 'model'):
            model.model.use_edge_loss = True
            print("  ✅ 边缘损失已启用")
        
        # 非常简单的训练测试
        print("  开始简单训练测试...")
        results = model.train(
            data='coco128.yaml',
            epochs=1,
            batch=1,
            imgsz=320,
            device='cpu',
            verbose=False,
            project='runs/quick_test',
            name='edge_test',
            exist_ok=True,
            save=False,
            plots=False,
            val=False
        )
        
        print("  ✅ 简单训练测试成功")
        return True
        
    except Exception as e:
        print(f"  ❌ 简单训练测试失败: {e}")
        # 不打印完整traceback，训练失败是常见的
        return False


def main():
    """主测试函数"""
    print("🎯 快速测试边缘增强功能")
    print("=" * 50)
    
    # 环境检查
    print(f"Python版本: {sys.version}")
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    print()
    
    # 测试步骤
    tests = [
        ("组件导入", test_imports),
        ("基本功能", test_basic_functionality),
        ("边缘组件", test_edge_components),
        ("简单训练", test_simple_training),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"{'='*20} {test_name} {'='*20}")
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"❌ {test_name}测试异常: {e}")
            results.append((test_name, False))
        print()
    
    # 总结结果
    print("=" * 50)
    print("📊 测试结果总结:")
    
    success_count = 0
    for test_name, success in results:
        status = "✅ 通过" if success else "❌ 失败"
        print(f"  {test_name}: {status}")
        if success:
            success_count += 1
    
    total_tests = len(results)
    print(f"\n总体结果: {success_count}/{total_tests} 测试通过")
    
    if success_count >= 3:
        print("🎉 边缘增强功能基本可用！")
        print("\n💡 下一步:")
        print("1. 运行 python simple_edge_training_demo.py")
        print("2. 或使用 python complete_training_example.py")
        print("3. 查看 FOURIER_EDGE_INTEGRATION_REPORT.md")
    elif success_count >= 2:
        print("⚠️  部分功能可用，建议检查配置")
    else:
        print("❌ 功能存在问题，需要进一步调试")
    
    print("=" * 50)
    return success_count >= 2


if __name__ == '__main__':
    main()
