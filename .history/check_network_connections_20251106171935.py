"""
全面检查YOLOv8-EdgeAware网络的对接问题
重点检查：
1. OptimizedGSCNN_edge的输出
2. global_state的边缘特征传递
3. EdgeFusion的输入来源
4. 各层的输入输出形状匹配
"""
import torch
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO
from ultralytics.nn.modules.network.global_state import global_state

print("=" * 80)
print("🔍 网络对接全面检查")
print("=" * 80)

# 加载模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-FIXED.yaml')
model.model.eval()

# 创建测试输入
batch_size = 2
x = torch.randn(batch_size, 3, 640, 640)

print("\n【1】模型架构概览")
print("=" * 80)
for i, layer in enumerate(model.model.model):
    print(f"Layer {i:2d}: {layer.__class__.__name__:30s} {str(layer)[:60]}")

print("\n【2】逐层前向传播检查")
print("=" * 80)

# Hook记录
layer_outputs = {}
def make_hook(name):
    def hook(module, input, output):
        if isinstance(output, (list, tuple)):
            output_info = f"tuple/list of {len(output)} items"
            if len(output) > 0 and isinstance(output[0], torch.Tensor):
                output_info += f", first: {tuple(output[0].shape)}"
        elif isinstance(output, torch.Tensor):
            output_info = tuple(output.shape)
        else:
            output_info = type(output).__name__
        layer_outputs[name] = {
            'output': output,
            'info': output_info
        }
    return hook

# 注册hooks
hooks = []
for i, layer in enumerate(model.model.model):
    hook = layer.register_forward_hook(make_hook(f"Layer_{i}_{layer.__class__.__name__}"))
    hooks.append(hook)

# 前向传播
print("\n执行前向传播...")
with torch.no_grad():
    try:
        output = model.model(x)
        print("✅ 前向传播成功完成")
    except Exception as e:
        print(f"❌ 前向传播失败: {e}")
        import traceback
        traceback.print_exc()

# 移除hooks
for hook in hooks:
    hook.remove()

print("\n【3】关键层输出检查")
print("=" * 80)

# 检查Layer 0 (OptimizedGSCNN_edge)
print("\n🔹 Layer 0: OptimizedGSCNN_edge")
if 'Layer_0_OptimizedGSCNN_edge' in layer_outputs:
    info = layer_outputs['Layer_0_OptimizedGSCNN_edge']
    print(f"  输出形状: {info['info']}")
    if isinstance(info['output'], torch.Tensor):
        print(f"  数值范围: [{info['output'].min():.3f}, {info['output'].max():.3f}]")
        print(f"  均值/标准差: {info['output'].mean():.3f} / {info['output'].std():.3f}")

# 检查global_state
print("\n🔹 global_state 边缘特征")
edge_features = global_state.get_edge_features()
if edge_features is not None:
    print(f"  ✅ global_state有边缘特征")
    print(f"  形状: {tuple(edge_features.shape)}")
    print(f"  数值范围: [{edge_features.min():.3f}, {edge_features.max():.3f}]")
    print(f"  均值/标准差: {edge_features.mean():.3f} / {edge_features.std():.3f}")
else:
    print(f"  ❌ global_state没有边缘特征！")

# 检查Layer 9 (EdgeFusion)
print("\n🔹 Layer 9: EdgeFusion")
if 'Layer_9_EdgeFusion' in layer_outputs:
    info = layer_outputs['Layer_9_EdgeFusion']
    print(f"  输出形状: {info['info']}")
    if isinstance(info['output'], torch.Tensor):
        print(f"  数值范围: [{info['output'].min():.3f}, {info['output'].max():.3f}]")
        print(f"  均值/标准差: {info['output'].mean():.3f} / {info['output'].std():.3f}")

# 检查Layer 8输入到EdgeFusion
print("\n🔹 Layer 8 → EdgeFusion 对接")
if 'Layer_8_C2f' in layer_outputs and 'Layer_9_EdgeFusion' in layer_outputs:
    layer8_out = layer_outputs['Layer_8_C2f']['output']
    layer9_out = layer_outputs['Layer_9_EdgeFusion']['output']
    
    if isinstance(layer8_out, torch.Tensor) and isinstance(layer9_out, torch.Tensor):
        print(f"  Layer 8输出: {tuple(layer8_out.shape)}, range=[{layer8_out.min():.3f}, {layer8_out.max():.3f}]")
        print(f"  Layer 9输出: {tuple(layer9_out.shape)}, range=[{layer9_out.min():.3f}, {layer9_out.max():.3f}]")
        
        # 检查形状是否匹配
        if layer8_out.shape == layer9_out.shape:
            print(f"  ✅ 形状匹配")
        else:
            print(f"  ❌ 形状不匹配！")

print("\n【4】检查EdgeFusion是否真的融合了边缘特征")
print("=" * 80)

# 方法：对比有无边缘特征的输出差异
print("\n测试1: 正常前向传播（有边缘特征）")
global_state.clear_edge_features()
with torch.no_grad():
    # 确保生成边缘特征
    _ = model.model.model[0](x)  # OptimizedGSCNN_edge
    edge_feat_1 = global_state.get_edge_features()
    print(f"  边缘特征: {edge_feat_1.shape if edge_feat_1 is not None else 'None'}")
    
    # Layer 8
    y = model.model.model[1](x)
    for i in range(2, 9):
        y = model.model.model[i](y)
    
    # EdgeFusion
    output_with_edge = model.model.model[9](y)
    print(f"  EdgeFusion输出: {tuple(output_with_edge.shape)}, max={output_with_edge.max():.3f}")

print("\n测试2: 清空边缘特征后前向传播")
global_state.clear_edge_features()
with torch.no_grad():
    # 不生成边缘特征，直接从Layer 1开始
    y = model.model.model[1](x)
    for i in range(2, 9):
        y = model.model.model[i](y)
    
    edge_feat_2 = global_state.get_edge_features()
    print(f"  边缘特征: {edge_feat_2}")
    
    # EdgeFusion会看到None
    output_without_edge = model.model.model[9](y)
    print(f"  EdgeFusion输出: {tuple(output_without_edge.shape)}, max={output_without_edge.max():.3f}")

# 对比差异
diff = (output_with_edge - output_without_edge).abs().mean().item()
print(f"\n  输出差异: {diff:.6f}")
if diff < 1e-5:
    print(f"  ❌ 几乎无差异！EdgeFusion可能没有真正使用边缘特征")
else:
    print(f"  ✅ 有明显差异，EdgeFusion正在使用边缘特征")

print("\n【5】检查模型配置文件")
print("=" * 80)

# 读取配置
with open('ultralytics/cfg/models/v8/yolov8-EdgeAware-FIXED.yaml', 'r') as f:
    config_lines = f.readlines()

print("\n关键行：")
for i, line in enumerate(config_lines):
    if 'OptimizedGSCNN_edge' in line or 'EdgeFusion' in line:
        print(f"  Line {i+1:3d}: {line.rstrip()}")

# 检查EdgeFusion的输入来源
print("\n🔹 EdgeFusion输入来源检查")
edgefusion_line = None
for i, line in enumerate(config_lines):
    if 'EdgeFusion' in line and not line.strip().startswith('#'):
        edgefusion_line = i
        break

if edgefusion_line is not None:
    line = config_lines[edgefusion_line].strip()
    print(f"  配置: {line}")
    
    # 解析输入来源
    if line.startswith('- ['):
        input_source = line.split('[')[1].split(']')[0].split(',')[0].strip()
        print(f"  输入来源: Layer {input_source}")
        
        if input_source == '8':
            print(f"  ✅ 正确：EdgeFusion从Layer 8接收输入")
        else:
            print(f"  ⚠️  意外：EdgeFusion从Layer {input_source}接收输入")

print("\n【6】检查OptimizedGSCNN_edge的边缘特征生成")
print("=" * 80)

from ultralytics.nn.modules.network.model3 import OptimizedGSCNN_edge

# 创建独立的OptimizedGSCNN_edge测试
print("\n创建独立的OptimizedGSCNN_edge进行测试...")
gscnn = OptimizedGSCNN_edge(c1=3, c2=64, k=3, s=2)
gscnn.eval()

global_state.clear_edge_features()
with torch.no_grad():
    x_test = torch.randn(2, 3, 640, 640)
    out = gscnn(x_test)
    
    print(f"  输出形状: {tuple(out.shape)}")
    print(f"  输出范围: [{out.min():.3f}, {out.max():.3f}]")
    
    edge_feat = global_state.get_edge_features()
    if edge_feat is not None:
        print(f"  ✅ 生成了边缘特征")
        print(f"     形状: {tuple(edge_feat.shape)}")
        print(f"     范围: [{edge_feat.min():.3f}, {edge_feat.max():.3f}]")
    else:
        print(f"  ❌ 没有生成边缘特征！")

print("\n" + "=" * 80)
print("检查完成！")
print("=" * 80)

print("\n【总结】需要检查的关键点：")
print("1. global_state是否有边缘特征？")
print("2. EdgeFusion有无边缘特征时输出差异大吗？")
print("3. EdgeFusion的输入来源配置正确吗（应该是Layer 8）？")
print("4. OptimizedGSCNN_edge是否正确生成并存储边缘特征到global_state？")

