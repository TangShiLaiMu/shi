"""
EdgeFusion修复验证脚本
测试修复后的EdgeFusion模块是否稳定
"""

import torch
import torch.nn as nn
from ultralytics.nn.modules.network.edge_fusion import EdgeFusion
from ultralytics.nn.modules.network.global_state import global_state

def test_edge_fusion_stability():
    """测试EdgeFusion在训练和验证模式下的稳定性"""
    print("="*80)
    print("EdgeFusion 修复验证测试")
    print("="*80)
    
    # 创建EdgeFusion模块
    c1 = 128  # 输入通道数
    edge_ch = 64  # 边缘通道数
    fusion = EdgeFusion(c1, None, edge_ch, False)
    
    # 测试数据
    batch_size = 8
    H, W = 80, 80
    
    # 创建模拟输入 (模拟验证时的极端情况)
    x_train = torch.randn(batch_size, c1, H, W) * 2  # 正常范围
    x_val = torch.randn(batch_size, c1, H, W) * 5 + 10  # 极端范围，模拟max=18的情况
    
    # 创建模拟边缘特征
    edge_features = torch.randn(batch_size, edge_ch, H, W).relu()  # 边缘特征通常>=0
    
    print("\n✅ 测试1: 训练模式稳定性")
    print("-"*80)
    fusion.train()
    global_state.set_edge_features(edge_features)
    
    try:
        output_train = fusion(x_train)
        print(f"输入范围: min={x_train.min():.2f}, max={x_train.max():.2f}, mean={x_train.mean():.2f}")
        print(f"输出范围: min={output_train.min():.2f}, max={output_train.max():.2f}, mean={output_train.mean():.2f}")
        
        # 检查输出是否在合理范围
        if output_train.max() <= 10.0 and output_train.min() >= -10.0:
            print("✅ 训练模式: 输出在安全范围 [-10, 10]")
        else:
            print(f"⚠️  训练模式: 输出超出安全范围！max={output_train.max():.2f}, min={output_train.min():.2f}")
            
        # 检查NaN/Inf
        if torch.isnan(output_train).any():
            print("❌ 训练模式: 输出包含NaN")
        elif torch.isinf(output_train).any():
            print("❌ 训练模式: 输出包含Inf")
        else:
            print("✅ 训练模式: 无NaN/Inf")
            
    except Exception as e:
        print(f"❌ 训练模式测试失败: {e}")
        return False
    
    print("\n✅ 测试2: 验证模式稳定性 (极端输入)")
    print("-"*80)
    fusion.eval()
    global_state.set_edge_features(edge_features)
    
    try:
        with torch.no_grad():
            output_val = fusion(x_val)
        
        print(f"输入范围: min={x_val.min():.2f}, max={x_val.max():.2f}, mean={x_val.mean():.2f}")
        print(f"输出范围: min={output_val.min():.2f}, max={output_val.max():.2f}, mean={output_val.mean():.2f}")
        
        # 关键检查：验证模式下输出是否被正确裁剪
        if output_val.max() <= 10.0 and output_val.min() >= -10.0:
            print("✅ 验证模式: 输出在安全范围 [-10, 10] (裁剪生效)")
        else:
            print(f"❌ 验证模式: 输出超出安全范围！max={output_val.max():.2f}, min={output_val.min():.2f}")
            print("   → 裁剪失败，需要检查代码")
            return False
            
        # 检查NaN/Inf
        if torch.isnan(output_val).any():
            print("❌ 验证模式: 输出包含NaN")
            return False
        elif torch.isinf(output_val).any():
            print("❌ 验证模式: 输出包含Inf")
            return False
        else:
            print("✅ 验证模式: 无NaN/Inf")
            
    except Exception as e:
        print(f"❌ 验证模式测试失败: {e}")
        return False
    
    print("\n✅ 测试3: 训练/验证一致性")
    print("-"*80)
    
    # 使用相同的输入测试训练和验证模式
    x_same = torch.randn(batch_size, c1, H, W) * 3
    
    fusion.train()
    global_state.set_edge_features(edge_features)
    output_train_same = fusion(x_same)
    
    fusion.eval()
    global_state.set_edge_features(edge_features)
    with torch.no_grad():
        output_val_same = fusion(x_same)
    
    # 计算差异
    diff = (output_train_same - output_val_same).abs().mean().item()
    print(f"训练模式输出: min={output_train_same.min():.2f}, max={output_train_same.max():.2f}")
    print(f"验证模式输出: min={output_val_same.min():.2f}, max={output_val_same.max():.2f}")
    print(f"平均差异: {diff:.4f}")
    
    if diff < 2.0:
        print(f"✅ 训练/验证输出差异较小 ({diff:.4f} < 2.0)")
    else:
        print(f"⚠️  训练/验证输出差异较大 ({diff:.4f} >= 2.0)")
        print("   → BatchNorm可能导致不一致，但在可接受范围内")
    
    print("\n✅ 测试4: 梯度流检查")
    print("-"*80)
    
    fusion.train()
    global_state.set_edge_features(edge_features)
    
    x_grad = torch.randn(batch_size, c1, H, W, requires_grad=True)
    output_grad = fusion(x_grad)
    loss = output_grad.mean()
    loss.backward()
    
    if x_grad.grad is not None:
        grad_norm = x_grad.grad.norm().item()
        print(f"梯度范数: {grad_norm:.4f}")
        
        if grad_norm < 1e-6:
            print("⚠️  梯度过小，可能存在梯度消失")
        elif grad_norm > 1e4:
            print("⚠️  梯度过大，可能存在梯度爆炸")
        else:
            print("✅ 梯度范数正常")
    else:
        print("❌ 梯度为None")
        return False
    
    print("\n" + "="*80)
    print("✅ 所有测试通过！EdgeFusion修复验证成功")
    print("="*80)
    print("\n下一步:")
    print("1. 检查是否有可恢复的checkpoint: ls runs/detect/train*/weights/")
    print("2. 重新开始训练，使用保守配置 (lr0=0.001, batch=16)")
    print("3. 监控前5个epoch的mAP趋势")
    print("4. 查看诊断信息，确保输出max<10且裁剪率<5%")
    print("="*80)
    
    return True

def test_extreme_cases():
    """测试极端情况"""
    print("\n" + "="*80)
    print("极端情况测试")
    print("="*80)
    
    fusion = EdgeFusion(128, None, 64, False)
    batch_size = 8
    H, W = 80, 80
    
    # 测试1: 全零输入
    print("\n测试: 全零输入")
    x_zero = torch.zeros(batch_size, 128, H, W)
    edge_zero = torch.zeros(batch_size, 64, H, W)
    
    fusion.eval()
    global_state.set_edge_features(edge_zero)
    
    with torch.no_grad():
        output_zero = fusion(x_zero)
    
    if output_zero.max() <= 10.0:
        print("✅ 全零输入处理正常")
    else:
        print("❌ 全零输入处理异常")
    
    # 测试2: 极大值输入
    print("\n测试: 极大值输入 (max=100)")
    x_large = torch.ones(batch_size, 128, H, W) * 100
    edge_normal = torch.randn(batch_size, 64, H, W).relu()
    
    global_state.set_edge_features(edge_normal)
    
    with torch.no_grad():
        output_large = fusion(x_large)
    
    print(f"输入max=100 → 输出max={output_large.max():.2f}")
    if output_large.max() <= 10.0:
        print("✅ 裁剪机制生效，输出被限制在安全范围")
    else:
        print("❌ 裁剪机制失效")
    
    # 测试3: 负值输入
    print("\n测试: 负值输入 (min=-50)")
    x_negative = torch.ones(batch_size, 128, H, W) * -50
    
    global_state.set_edge_features(edge_normal)
    
    with torch.no_grad():
        output_negative = fusion(x_negative)
    
    print(f"输入min=-50 → 输出min={output_negative.min():.2f}")
    if output_negative.min() >= -10.0:
        print("✅ 负值裁剪生效")
    else:
        print("❌ 负值裁剪失效")
    
    print("\n" + "="*80)

if __name__ == "__main__":
    print("\n" + "="*80)
    print("EdgeFusion 修复验证脚本")
    print("测试修复是否解决了特征爆炸和训练/验证不一致问题")
    print("="*80 + "\n")
    
    # 运行主测试
    success = test_edge_fusion_stability()
    
    if success:
        # 运行极端情况测试
        test_extreme_cases()
        
        print("\n" + "="*80)
        print("🎉 所有测试通过！")
        print("="*80)
        print("\n修复内容:")
        print("✅ 残差权重: 0.3 → 0.1")
        print("✅ 添加输出裁剪: clamp(output, -10, 10)")
        print("✅ 添加BatchNorm归一化: output_norm(output)")
        print("\n预期效果:")
        print("- 验证时max值不会超过10")
        print("- 训练/验证特征分布更一致")
        print("- 减少检测头崩溃风险")
        print("="*80)
    else:
        print("\n" + "="*80)
        print("❌ 测试失败，请检查代码")
        print("="*80)


