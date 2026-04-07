"""
诊断网络每一层的输出范围，找出未归一化的层
"""
import torch
from ultralytics import YOLO

# 加载模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-FIXED.yaml')

# 创建测试输入
x = torch.randn(2, 3, 640, 640)

# Hook函数记录每层输出
outputs = {}
def hook_fn(name):
    def hook(module, input, output):
        if isinstance(output, (list, tuple)):
            output = output[0] if len(output) > 0 else None
        if isinstance(output, torch.Tensor):
            outputs[name] = {
                'shape': tuple(output.shape),
                'min': output.min().item(),
                'max': output.max().item(),
                'mean': output.mean().item(),
                'std': output.std().item()
            }
    return hook

# 注册hooks
hooks = []
for i, layer in enumerate(model.model.model):
    if hasattr(layer, 'forward'):
        hook = layer.register_forward_hook(hook_fn(f"Layer_{i}_{layer.__class__.__name__}"))
        hooks.append(hook)

# 前向传播
print("=" * 80)
print("🔍 诊断网络每层输出范围")
print("=" * 80)
with torch.no_grad():
    try:
        _ = model.model(x)
    except Exception as e:
        print(f"前向传播在某处停止: {e}")

# 打印结果
print("\n逐层输出统计：\n")
for name, stats in outputs.items():
    max_val = stats['max']
    status = "✅" if abs(max_val) < 5.0 else "⚠️" if abs(max_val) < 10.0 else "❌"
    
    print(f"{status} {name:30s}  "
          f"min={stats['min']:7.3f}  "
          f"max={stats['max']:7.3f}  "
          f"mean={stats['mean']:7.3f}  "
          f"std={stats['std']:6.3f}")
    
    if abs(max_val) > 10.0:
        print(f"   ⚠️  异常大值！这一层可能缺少BatchNorm或权重初始化有问题")

# 移除hooks
for hook in hooks:
    hook.remove()

print("\n" + "=" * 80)
print("诊断完成！")
print("=" * 80)
print("\n关键观察：")
print("- ✅ 正常：max < 5.0")
print("- ⚠️  偏大：5.0 < max < 10.0")
print("- ❌ 异常：max > 10.0（可能缺少BatchNorm）")
