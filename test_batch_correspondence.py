"""
详细测试脚本：检查batch对应关系
重点检查：
1. 每层的batch size变化
2. EdgeFusion收到的边缘特征batch size
3. 边缘特征与输入x的对应关系
4. 训练模式 vs eval模式的差异
"""
import torch
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO
from ultralytics.nn.modules.network.global_state import global_state

print("=" * 80)
print("🔍 详细测试：Batch对应关系")
print("=" * 80)

# 加载模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-FIXED.yaml')

# ============================================================================
# 测试1：不同batch size的行为
# ============================================================================
print("\n【测试1】不同batch size下的边缘特征传递")
print("=" * 80)

for test_batch_size in [1, 2, 4, 8, 16]:
    print(f"\n▶ 测试batch_size={test_batch_size}")
    print("-" * 80)
    
    global_state.clear_edge_features()
    
    # 创建测试输入
    x = torch.randn(test_batch_size, 3, 640, 640)
    
    model.model.eval()
    
    # Hook记录每层的batch size
    batch_sizes = {}
    edge_features_info = {}
    
    def make_hook(layer_name):
        def hook(module, input, output):
            if isinstance(input, tuple) and len(input) > 0:
                input_tensor = input[0]
                if isinstance(input_tensor, torch.Tensor):
                    batch_sizes[layer_name + '_input'] = input_tensor.shape[0]
            
            if isinstance(output, torch.Tensor):
                batch_sizes[layer_name + '_output'] = output.shape[0]
                
                # 特别记录EdgeFusion
                if 'EdgeFusion' in layer_name:
                    edge_feat = global_state.get_edge_features()
                    if edge_feat is not None:
                        edge_features_info[layer_name] = {
                            'edge_feat_batch': edge_feat.shape[0],
                            'input_batch': input_tensor.shape[0] if isinstance(input_tensor, torch.Tensor) else None,
                            'output_batch': output.shape[0],
                            'match': edge_feat.shape[0] == input_tensor.shape[0] if isinstance(input_tensor, torch.Tensor) else False
                        }
        return hook
    
    # 注册hooks
    hooks = []
    for i, layer in enumerate(model.model.model):
        layer_name = f"Layer_{i}_{layer.__class__.__name__}"
        hook = layer.register_forward_hook(make_hook(layer_name))
        hooks.append(hook)
    
    # 前向传播
    with torch.no_grad():
        try:
            output = model.model(x)
        except Exception as e:
            print(f"  ❌ 前向传播失败: {e}")
            continue
    
    # 移除hooks
    for hook in hooks:
        hook.remove()
    
    # 分析结果
    print(f"  Layer 0 (OptimizedGSCNN_edge) 输出batch: {batch_sizes.get('Layer_0_OptimizedGSCNN_edge_output', 'N/A')}")
    
    # 检查EdgeFusion
    for layer_name, info in edge_features_info.items():
        print(f"  {layer_name}:")
        print(f"    - 边缘特征batch: {info['edge_feat_batch']}")
        print(f"    - 输入x batch: {info['input_batch']}")
        print(f"    - 输出batch: {info['output_batch']}")
        print(f"    - {'✅ Batch匹配' if info['match'] else '❌ Batch不匹配！'}")

# ============================================================================
# 测试2：模拟训练中的batch size变化
# ============================================================================
print("\n\n【测试2】模拟训练中batch size变化")
print("=" * 80)

print("\n模拟场景：最后一个batch size不同")
print("-" * 80)

global_state.clear_edge_features()
model.model.train()

# 第一个batch (16个样本)
print("\n▶ Batch 1: size=16")
x1 = torch.randn(16, 3, 640, 640)

with torch.no_grad():
    layer0_output = model.model.model[0](x1)  # OptimizedGSCNN_edge
    
edge_feat_1 = global_state.get_edge_features()
if edge_feat_1 is not None:
    print(f"  存储的边缘特征: {tuple(edge_feat_1.shape)}")
    print(f"  Layer 0输出: {tuple(layer0_output.shape)}")

# 模拟几层forward (使用Layer 0的输出)
y = layer0_output
for i in range(1, 9):
    y = model.model.model[i](y)

print(f"  Layer 8输出: {tuple(y.shape)}")

# EdgeFusion (Layer 9)
print("\n▶ EdgeFusion处理")
edge_feat_before = global_state.get_edge_features()
print(f"  EdgeFusion收到的边缘特征batch: {edge_feat_before.shape[0] if edge_feat_before is not None else 'None'}")
print(f"  Layer 8输出batch: {y.shape[0]}")

if edge_feat_before is not None and edge_feat_before.shape[0] == y.shape[0]:
    print(f"  ✅ Batch匹配")
else:
    print(f"  ❌ Batch不匹配！")

# 实际运行EdgeFusion
try:
    y_after_fusion = model.model.model[9](y)  # EdgeFusion
    print(f"  EdgeFusion输出: {tuple(y_after_fusion.shape)}")
except Exception as e:
    print(f"  ❌ EdgeFusion失败: {e}")

# 第二个batch (最后一个，可能size不同，比如13)
print("\n▶ Batch 2: size=13 (模拟最后一个batch)")
x2 = torch.randn(13, 3, 640, 640)

global_state.clear_edge_features()  # 重要：是否清除了？

with torch.no_grad():
    layer0_output_2 = model.model.model[0](x2)
    
edge_feat_2 = global_state.get_edge_features()
if edge_feat_2 is not None:
    print(f"  存储的边缘特征: {tuple(edge_feat_2.shape)}")
    print(f"  Layer 0输出: {tuple(layer0_output_2.shape)}")

y2 = layer0_output_2
for i in range(1, 9):
    y2 = model.model.model[i](y2)

print(f"  Layer 8输出: {tuple(y2.shape)}")

print("\n▶ EdgeFusion处理")
edge_feat_before_2 = global_state.get_edge_features()
print(f"  EdgeFusion收到的边缘特征batch: {edge_feat_before_2.shape[0] if edge_feat_before_2 is not None else 'None'}")
print(f"  Layer 8输出batch: {y2.shape[0]}")

if edge_feat_before_2 is not None and edge_feat_before_2.shape[0] == y2.shape[0]:
    print(f"  ✅ Batch匹配")
else:
    print(f"  ❌ Batch不匹配！")

# 实际运行EdgeFusion
try:
    y2_after_fusion = model.model.model[9](y2)
    print(f"  EdgeFusion输出: {tuple(y2_after_fusion.shape)}")
except Exception as e:
    print(f"  ❌ EdgeFusion失败: {e}")

# ============================================================================
# 测试3：检查EdgeFusion的batch匹配检查逻辑
# ============================================================================
print("\n\n【测试3】EdgeFusion的batch匹配检查")
print("=" * 80)

from ultralytics.nn.modules.network.edge_fusion import EdgeFusion

# 创建EdgeFusion实例
edge_fusion = EdgeFusion(c1=256, edge_ch=128, use_gru=False).eval()

# 测试场景1：batch匹配
print("\n▶ 场景1：batch匹配 (x: batch=16, edge: batch=16)")
x_test = torch.randn(16, 256, 20, 20)
edge_test = torch.randn(16, 128, 80, 80)

global_state.clear_edge_features()
global_state.set_edge_features(edge_test)

with torch.no_grad():
    try:
        output = edge_fusion(x_test)
        print(f"  ✅ 成功：输出shape={tuple(output.shape)}")
    except Exception as e:
        print(f"  ❌ 失败：{e}")

# 测试场景2：batch不匹配
print("\n▶ 场景2：batch不匹配 (x: batch=13, edge: batch=16)")
x_test2 = torch.randn(13, 256, 20, 20)
# edge_test还是16个样本

with torch.no_grad():
    try:
        output2 = edge_fusion(x_test2)
        print(f"  输出shape={tuple(output2.shape)}")
        if output2.shape[0] == 13:
            print(f"  ⚠️ EdgeFusion返回了13个样本，但边缘特征是16个")
            print(f"  说明EdgeFusion内部做了处理，但可能对应关系错误")
    except Exception as e:
        print(f"  ❌ EdgeFusion检测到不匹配并报错：{e}")

# 测试场景3：边缘特征为None
print("\n▶ 场景3：无边缘特征 (edge=None)")
global_state.clear_edge_features()

with torch.no_grad():
    try:
        output3 = edge_fusion(x_test)
        print(f"  输出shape={tuple(output3.shape)}")
        if torch.equal(output3, x_test):
            print(f"  ✅ EdgeFusion正确返回了输入x（跳过融合）")
        else:
            print(f"  ⚠️ EdgeFusion返回了不同的输出")
    except Exception as e:
        print(f"  ❌ 失败：{e}")

# ============================================================================
# 测试4：检查训练时的实际batch size序列
# ============================================================================
print("\n\n【测试4】检查训练时的实际batch size序列")
print("=" * 80)

print("\n模拟一个epoch的batch size序列：")
print("假设：dataset有100个样本，batch_size=16")

dataset_size = 100
batch_size = 16

batch_sizes_in_epoch = []
for i in range(0, dataset_size, batch_size):
    current_batch_size = min(batch_size, dataset_size - i)
    batch_sizes_in_epoch.append(current_batch_size)

print(f"  总batch数: {len(batch_sizes_in_epoch)}")
print(f"  Batch sizes: {batch_sizes_in_epoch}")
print(f"  最后一个batch size: {batch_sizes_in_epoch[-1]}")

if batch_sizes_in_epoch[-1] != batch_size:
    print(f"  ⚠️ 最后一个batch size不同！这可能导致batch不匹配")
else:
    print(f"  ✅ 所有batch size相同")

# ============================================================================
# 测试5：检查EdgeFusion.forward中的batch匹配检查代码
# ============================================================================
print("\n\n【测试5】检查EdgeFusion中的batch匹配检查代码")
print("=" * 80)

import inspect
source = inspect.getsource(EdgeFusion.forward)

# 查找batch匹配检查的代码
if 'batch' in source.lower() and 'shape[0]' in source:
    print("✅ EdgeFusion.forward中有batch匹配检查代码")
    
    # 提取相关行
    lines = source.split('\n')
    for i, line in enumerate(lines):
        if 'batch' in line.lower() or 'shape[0]' in line:
            print(f"  Line {i}: {line.strip()}")
else:
    print("❌ EdgeFusion.forward中可能缺少batch匹配检查")

print("\n" + "=" * 80)
print("测试完成")
print("=" * 80)

print("\n【关键问题总结】")
print("1. 不同batch size下边缘特征是否正确传递？")
print("2. 最后一个batch size不同时是否会导致不匹配？")
print("3. EdgeFusion是否正确检查并处理batch不匹配？")
print("4. global_state在每个batch之间是否正确清除？")

