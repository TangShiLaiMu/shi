"""
测试模型参数是否正确
"""
import torch
from ultralytics import YOLO

print("="*80)
print("🧪 测试模型参数修复")
print("="*80)

# 加载模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml')

print("\n✅ 模型加载成功！")
print("\n📊 检查第一层(OptimizedGSCNN_edge)参数...")

# 获取第一层
first_layer = model.model.model[0]
print(f"层类型: {type(first_layer).__name__}")

# 检查conv层的参数
if hasattr(first_layer, 'conv'):
    conv = first_layer.conv[0]  # 获取第一个conv
    print(f"\nConv层参数:")
    print(f"  输入通道: {conv.in_channels}")
    print(f"  输出通道: {conv.out_channels}")
    print(f"  Kernel size: {conv.kernel_size}")
    print(f"  Stride: {conv.stride}")
    print(f"  Padding: {conv.padding}")
    
    # 验证输出尺寸
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        out = first_layer(x)
    
    print(f"\n输入尺寸: {x.shape}")
    print(f"输出尺寸: {out.shape}")
    
    if out.shape[2] == 320 and out.shape[3] == 320:
        print("\n✅ 输出尺寸正确！(320x320)")
    else:
        print(f"\n❌ 输出尺寸错误！应该是320x320，实际是{out.shape[2]}x{out.shape[3]}")
else:
    print("❌ 没有找到conv层")

print("\n" + "="*80)

