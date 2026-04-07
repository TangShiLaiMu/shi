"""
检查EdgeAware模型的实际配置
"""
import torch
from ultralytics import YOLO

def check_model_config():
    print("="*80)
    print("🔍 检查EdgeAware模型实际配置")
    print("="*80)
    
    # 加载模型
    print("\n【步骤1】加载模型...")
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
    
    # 检查模型参数
    print("\n【步骤2】检查模型基本参数...")
    print(f"  模型类名: {model.model.__class__.__name__}")
    print(f"  任务类型: {model.task}")
    
    # 检查 Detect 头
    print("\n【步骤3】检查检测头配置...")
    for i, m in enumerate(model.model.model):
        if hasattr(m, '__class__') and 'Detect' in m.__class__.__name__:
            print(f"\n  检测头 #{i}: {m.__class__.__name__}")
            print(f"    nc (类别数): {m.nc}")
            print(f"    reg_max: {m.reg_max}")
            print(f"    no (输出通道): {m.no}")
            print(f"    nl (检测层数): {m.nl}")
            print(f"    stride: {m.stride}")
            
            # 计算预期输出通道数
            expected_no = m.nc + m.reg_max * 4
            print(f"    预期输出通道: {m.nc} + {m.reg_max}*4 = {expected_no}")
            
            if m.no != expected_no:
                print(f"    ❌ 错误：实际输出通道({m.no}) != 预期({expected_no})")
            else:
                print(f"    ✓ 输出通道数正确")
            
            # 检查每个检测层的卷积
            print(f"\n    检测层卷积配置:")
            for j, conv in enumerate(m.cv3):
                print(f"      层{j}: {conv}")
                # 获取最后一层卷积的输出通道数
                if hasattr(conv, 'out_channels'):
                    print(f"        输出通道: {conv.out_channels}")
                elif hasattr(conv, 'cv'):
                    # 对于包含子模块的情况
                    last_conv = conv.cv if hasattr(conv, 'cv') else conv
                    print(f"        子模块: {last_conv}")
        
        elif hasattr(m, '__class__') and 'FTInfer' in m.__class__.__name__:
            print(f"\n  FT推理头 #{i}: {m.__class__.__name__}")
            print(f"    nc (类别数): {m.nc}")
            print(f"    ft_length: {m.ft_length}")
            print(f"    nl (检测层数): {m.nl}")
    
    # 测试前向传播
    print("\n【步骤4】测试前向传播...")
    dummy_input = torch.randn(1, 3, 640, 640)
    model.model.eval()
    
    with torch.no_grad():
        output = model.model(dummy_input)
        
        if isinstance(output, tuple):
            output = output[0]
        
        print(f"  输出形状: {output.shape}")
        print(f"  预期形状: [1, {model.model.model[-1].no if hasattr(model.model.model[-1], 'no') else '?'}, 8400]")
        
        # 解析输出
        if len(output.shape) == 3:
            batch, channels, anchors = output.shape
            print(f"\n  输出解析:")
            print(f"    Batch: {batch}")
            print(f"    Channels: {channels}")
            print(f"    Anchors: {anchors}")
            
            # 对于标准YOLOv8, channels = nc + reg_max*4
            # 检查是否匹配
            if channels < 20:  # 至少应该有8类+16DFL=24
                print(f"    ❌ 通道数({channels})过少！")
                print(f"    可能原因：")
                print(f"      1. 模型scale不对（应该明确指定scale）")
                print(f"      2. Detect头配置错误")
                print(f"      3. nc参数未正确传递")
    
    print("\n" + "="*80)
    print("📊 诊断结果")
    print("="*80)
    print("如果输出通道数不对，请检查：")
    print("  1. yolov8-EdgeAware.yaml 中的 nc 参数")
    print("  2. Detect头是否正确接收了 nc 参数")
    print("  3. 模型构建时是否有错误日志")
    print("="*80)

if __name__ == '__main__':
    try:
        check_model_config()
    except Exception as e:
        print(f"\n❌ 检查失败：{e}")
        import traceback
        traceback.print_exc()

