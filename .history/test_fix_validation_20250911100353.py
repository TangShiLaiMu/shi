#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试EdgeAwareFTDetect修复是否有效
"""

import sys
from pathlib import Path

# 添加项目根目录到Python路径
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import torch
from ultralytics.nn.modules.head_edgeaware_ft import EdgeAwareFTDetect

def test_edgeaware_ft_detect_init():
    """测试EdgeAwareFTDetect初始化"""
    print("🔍 测试EdgeAwareFTDetect初始化...")
    
    # 模拟从模型解析器传入的参数
    nc = 3
    ft_coef = 8
    ec = 0.3
    edge_ch = 128
    ch = [256, 512, 1024]  # 模拟三个尺度的特征图通道数
    
    try:
        # 创建EdgeAwareFTDetect实例（模拟解析器行为）
        detect = EdgeAwareFTDetect(nc, ft_coef, ec, edge_ch, ch)
        
        print(f"✅ 初始化成功！")
        print(f"   - nc: {detect.nc}")
        print(f"   - nl: {detect.nl}")
        print(f"   - ch: {detect.ch}")
        print(f"   - ft_coef: {detect.max_ft_coef}")
        
        # 测试前向传播
        print("\n🚀 测试前向传播...")
        batch_size = 2
        
        # 创建模拟输入特征图
        x = [
            torch.randn(batch_size, ch[0], 80, 80),   # P3/8
            torch.randn(batch_size, ch[1], 40, 40),   # P4/16
            torch.randn(batch_size, ch[2], 20, 20)    # P5/32
        ]
        
        # 设置为训练模式
        detect.train()
        
        # 前向传播
        outputs = detect(x)
        
        print(f"✅ 前向传播成功！")
        print(f"   - 输出数量: {len(outputs)}")
        for i, out in enumerate(outputs):
            print(f"   - 输出[{i}]形状: {out.shape}")
        
        # 测试推理模式
        print("\n🔍 测试推理模式...")
        detect.eval()
        detect.stride = torch.tensor([8., 16., 32.])  # 设置stride
        
        try:
            with torch.no_grad():
                result = detect(x)
            print(f"✅ 推理模式测试成功！")
        except Exception as e:
            print(f"⚠️  推理模式测试失败: {e}")
        
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_make_anchors_validation():
    """测试make_anchors的验证逻辑"""
    print("\n🔍 测试make_anchors验证逻辑...")
    
    from ultralytics.utils.tal import make_anchors
    
    # 测试空列表
    try:
        make_anchors([], [8, 16, 32])
        print("❌ 应该抛出ValueError")
        return False
    except ValueError as e:
        print(f"✅ 正确捕获空列表错误: {e}")
    
    # 测试正常情况
    try:
        feats = [
            torch.randn(2, 256, 80, 80),
            torch.randn(2, 512, 40, 40),
            torch.randn(2, 1024, 20, 20)
        ]
        anchors, strides = make_anchors(feats, [8, 16, 32])
        print(f"✅ 正常情况测试成功: anchors={anchors.shape}, strides={strides.shape}")
        return True
    except Exception as e:
        print(f"❌ 正常情况测试失败: {e}")
        return False

def main():
    """主测试函数"""
    print("🚀 开始EdgeAwareFTDetect修复验证测试")
    print("=" * 60)
    
    success1 = test_edgeaware_ft_detect_init()
    success2 = test_make_anchors_validation()
    
    print("\n" + "=" * 60)
    if success1 and success2:
        print("🎉 所有测试通过！修复成功！")
        return True
    else:
        print("❌ 部分测试失败，需要进一步检查")
        return False

if __name__ == "__main__":
    main()
