#!/usr/bin/env python3
"""测试傅里叶检测头修复"""

import torch
from ultralytics.nn.modules.head_fourier_detect import FourierDetect

def test_fourier_detect():
    print("🧪 测试傅里叶检测头修复")
    print("=" * 40)
    
    # 创建测试数据
    batch_size = 2
    test_features = [
        torch.randn(batch_size, 256, 80, 80),   # P3
        torch.randn(batch_size, 512, 40, 40),   # P4  
        torch.randn(batch_size, 1024, 20, 20),  # P5
    ]
    
    # 创建检测头
    print("🔧 创建傅里叶检测头...")
    ch = [256, 512, 1024]  # 输入通道数
    fourier_head = FourierDetect(nc=3, ft_coef=8, ch=ch)
    
    # 测试训练模式
    print("📊 测试训练模式...")
    fourier_head.train()
    try:
        train_output = fourier_head(test_features)
        print(f"✅ 训练模式成功，输出数量: {len(train_output)}")
        for i, out in enumerate(train_output):
            print(f"   层 {i}: {out.shape}")
    except Exception as e:
        print(f"❌ 训练模式失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 测试推理模式
    print("🚀 测试推理模式...")
    fourier_head.eval()
    try:
        with torch.no_grad():
            infer_output = fourier_head(test_features)
        print(f"✅ 推理模式成功，输出形状: {infer_output.shape if hasattr(infer_output, 'shape') else 'multiple outputs'}")
    except Exception as e:
        print(f"❌ 推理模式失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("🎉 所有测试通过！")
    return True

if __name__ == "__main__":
    success = test_fourier_detect()
    exit(0 if success else 1)

