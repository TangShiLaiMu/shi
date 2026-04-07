"""
详细检查主检测路径
找出为什么Layer 8输出全0
"""
import torch
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("=" * 80)
print("🔍 主检测路径详细检查")
print("=" * 80)

# 加载模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-FIXED.yaml')
model.model.train()  # 使用训练模式，避免BatchNorm的running stats问题

# 创建测试输入
x = torch.randn(2, 3, 640, 640)

print("\n【1】逐层前向传播 - 训练模式")
print("=" * 80)

with torch.no_grad():
    current = x
    print(f"\n输入: shape={tuple(current.shape)}, "
          f"range=[{current.min():.3f}, {current.max():.3f}], "
          f"mean={current.mean():.3f}, std={current.std():.3f}")
    
    for i in range(9):  # Layer 0-8
        layer = model.model.model[i]
        layer_name = layer.__class__.__name__
        
        try:
            current = layer(current)
            
            if isinstance(current, torch.Tensor):
                print(f"\nLayer {i} ({layer_name}):")
                print(f"  输出shape: {tuple(current.shape)}")
                print(f"  数值范围: [{current.min():.3f}, {current.max():.3f}]")
                print(f"  均值/标准差: {current.mean():.3f} / {current.std():.3f}")
                
                # 检查异常
                if current.max() == 0 and current.min() == 0:
                    print(f"  ❌ 全是0！检查：")
                    # 检查BatchNorm
                    if hasattr(layer, 'bn'):
                        bn = layer.bn if hasattr(layer, 'bn') else None
                        if bn is not None and isinstance(bn, torch.nn.BatchNorm2d):
                            print(f"     - BatchNorm running_mean: {bn.running_mean[:5]}")
                            print(f"     - BatchNorm running_var: {bn.running_var[:5]}")
                            print(f"     - BatchNorm weight: {bn.weight[:5] if bn.weight is not None else 'None'}")
                            print(f"     - BatchNorm bias: {bn.bias[:5] if bn.bias is not None else 'None'}")
                
                if torch.isnan(current).any():
                    print(f"  ❌ 包含NaN！")
                if torch.isinf(current).any():
                    print(f"  ❌ 包含Inf！")
                    
        except Exception as e:
            print(f"\n❌ Layer {i} ({layer_name}) 失败: {e}")
            import traceback
            traceback.print_exc()
            break

print("\n" + "=" * 80)
print("【2】使用eval模式重新测试")
print("=" * 80)

model.model.eval()  # 切换到eval模式

with torch.no_grad():
    current = x
    print(f"\n输入: range=[{current.min():.3f}, {current.max():.3f}]")
    
    for i in range(9):
        layer = model.model.model[i]
        layer_name = layer.__class__.__name__
        
        try:
            current = layer(current)
            
            if isinstance(current, torch.Tensor):
                print(f"Layer {i} ({layer_name}): range=[{current.min():.3f}, {current.max():.3f}], "
                      f"mean={current.mean():.3f}")
                
                if current.max() == 0 and current.min() == 0:
                    print(f"  ❌ 全是0！")
                    
        except Exception as e:
            print(f"❌ Layer {i} 失败: {e}")
            break

print("\n" + "=" * 80)
print("【3】检查Layer 0 (OptimizedGSCNN_edge) 的self.conv")
print("=" * 80)

layer0 = model.model.model[0]
print(f"\nOptimizedGSCNN_edge.conv 结构:")
print(layer0.conv)

# 单独测试Layer 0的self.conv
print(f"\n直接测试Layer 0的self.conv:")
with torch.no_grad():
    test_input = torch.randn(2, 3, 640, 640)
    try:
        conv_output = layer0.conv(test_input)
        print(f"  输入: shape={tuple(test_input.shape)}, range=[{test_input.min():.3f}, {test_input.max():.3f}]")
        print(f"  输出: shape={tuple(conv_output.shape)}, range=[{conv_output.min():.3f}, {conv_output.max():.3f}]")
        print(f"  均值/标准差: {conv_output.mean():.3f} / {conv_output.std():.3f}")
    except Exception as e:
        print(f"  ❌ 失败: {e}")

print("\n" + "=" * 80)
print("【4】检查边缘特征是否包含有意义的信息")
print("=" * 80)

from ultralytics.nn.modules.network.global_state import global_state

global_state.clear_edge_features()

with torch.no_grad():
    # 运行Layer 0生成边缘特征
    test_input = torch.randn(2, 3, 640, 640)
    layer0_output = layer0(test_input)
    
    edge_feat = global_state.get_edge_features()
    
    if edge_feat is not None:
        print(f"\n边缘特征统计:")
        print(f"  形状: {tuple(edge_feat.shape)}")
        print(f"  数值范围: [{edge_feat.min():.3f}, {edge_feat.max():.3f}]")
        print(f"  均值/标准差: {edge_feat.mean():.3f} / {edge_feat.std():.3f}")
        print(f"  中位数: {edge_feat.median():.3f}")
        print(f"  分位数 [25%, 50%, 75%]: [{torch.quantile(edge_feat, 0.25):.3f}, "
              f"{torch.quantile(edge_feat, 0.5):.3f}, {torch.quantile(edge_feat, 0.75):.3f}]")
        
        # 检查是否大部分值都很大
        large_values = (edge_feat.abs() > 100).float().mean().item() * 100
        print(f"  超过±100的值占比: {large_values:.2f}%")
        
        very_large_values = (edge_feat.abs() > 1000).float().mean().item() * 100
        print(f"  超过±1000的值占比: {very_large_values:.2f}%")
        
        # 如果max很大但大部分值正常，说明是outliers
        if edge_feat.max() > 100 and large_values < 1:
            print(f"  ✅ 可能是正常特征 + 少量outliers")
        elif edge_feat.max() > 1000 and very_large_values > 10:
            print(f"  ❌ 大量异常值，可能是未收敛的权重")
    else:
        print("❌ 没有边缘特征")

print("\n" + "=" * 80)
print("检查完成")
print("=" * 80)

