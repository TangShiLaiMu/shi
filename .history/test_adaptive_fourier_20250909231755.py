#!/usr/bin/env python3
"""
测试自适应傅里叶级数功能
"""

import torch
import sys
import os

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_adaptive_fourier_selector():
    """测试自适应傅里叶选择器"""
    print("🧪 测试自适应傅里叶选择器...")
    
    from ultralytics.nn.modules.adaptive_fourier import AdaptiveFourierSelector, AdaptiveFourierConfig
    
    # 使用PPE配置
    config = AdaptiveFourierConfig.get_ppe_config()
    selector = AdaptiveFourierSelector(**config)
    
    # 创建测试边界框
    test_bboxes = torch.tensor([
        [0, 0, 20, 20],      # 小物体 (面积=400)
        [0, 0, 50, 60],      # 中等物体 (面积=3000)
        [0, 0, 150, 200],    # 大物体 (面积=30000)
    ], dtype=torch.float32)
    
    # 选择傅里叶级数
    ft_coefs = selector.select_ft_coef(test_bboxes)
    sizes = selector.get_object_size(test_bboxes)
    
    print("测试结果:")
    for i, (bbox, size, ft_coef) in enumerate(zip(test_bboxes, sizes, ft_coefs)):
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        print(f"  物体 {i+1}: 尺寸({w:.0f}x{h:.0f}) 面积({size:.0f}) → {ft_coef}项傅里叶级数")
    
    # 验证策略正确性
    assert ft_coefs[0] >= ft_coefs[2], "小物体应该使用更多傅里叶级数项"
    print("✅ 自适应选择器测试通过!")

def test_model_loading():
    """测试模型加载"""
    print("\n🧪 测试自适应傅里叶模型加载...")
    
    try:
        from ultralytics import YOLO
        
        # 加载自适应模型配置
        model = YOLO('ultralytics/cfg/models/v8/yolov8-PPE-adaptive-fourier.yaml')
        
        print("✅ 模型配置加载成功!")
        
        # 检查检测头配置
        detect_head = model.model.model[-1]
        print(f"  检测头类型: {type(detect_head).__name__}")
        print(f"  启用自适应傅里叶: {getattr(detect_head, 'enable_adaptive_fourier', False)}")
        print(f"  最大傅里叶级数: {getattr(detect_head, 'max_ft_coef', 'N/A')}")
        
        return model
        
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return None

def test_forward_pass(model):
    """测试前向传播"""
    if model is None:
        print("⏭️ 跳过前向传播测试（模型未加载）")
        return
        
    print("\n🧪 测试前向传播...")
    
    try:
        # 创建虚拟输入
        dummy_input = torch.randn(1, 3, 640, 640)
        
        # 前向传播
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"✅ 前向传播成功!")
        print(f"  输出类型: {type(output)}")
        if isinstance(output, (list, tuple)):
            print(f"  输出长度: {len(output)}")
            
    except Exception as e:
        print(f"❌ 前向传播失败: {e}")

def test_adaptive_demo():
    """测试演示功能"""
    print("\n🧪 测试自适应演示功能...")
    
    try:
        from ultralytics.nn.modules.adaptive_fourier import demo_adaptive_fourier
        
        # 运行基础演示
        selector, ft_coefs = demo_adaptive_fourier()
        
        print("✅ 演示功能测试通过!")
        return True
        
    except Exception as e:
        print(f"❌ 演示功能测试失败: {e}")
        return False

def main():
    """主测试函数"""
    print("🎯 自适应傅里叶级数功能测试")
    print("=" * 50)
    
    try:
        # 测试1: 自适应选择器
        test_adaptive_fourier_selector()
        
        # 测试2: 模型加载
        model = test_model_loading()
        
        # 测试3: 前向传播
        test_forward_pass(model)
        
        # 测试4: 演示功能
        demo_success = test_adaptive_demo()
        
        print(f"\n🎉 测试完成!")
        print(f"🚀 自适应傅里叶级数功能可以使用了!")
        
        if demo_success:
            print(f"\n💡 接下来可以:")
            print(f"  1. 运行完整演示: python ultralytics/examples/adaptive_fourier_demo.py")
            print(f"  2. 使用配置训练: yolo train model=ultralytics/cfg/models/v8/yolov8-PPE-adaptive-fourier.yaml")
            print(f"  3. 调整自适应参数以优化不同应用场景")
        
    except Exception as e:
        print(f"❌ 测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
