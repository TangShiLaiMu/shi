# 简单的特征可视化脚本
import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2
from pathlib import Path

def visualize_features_direct():
    """直接可视化双检测头模型特征"""
    print("🚀 开始特征可视化...")
    
    try:
        from ultralytics import YOLO
        
        # 加载模型
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
        model.model.eval()
        
        print("✅ 模型加载成功")
        print(f"模型层数: {len(list(model.model.named_modules()))}")
        
        # 查找关键模块
        print("\n🔍 查找关键模块:")
        key_modules = {}
        for name, module in model.model.named_modules():
            module_type = type(module).__name__
            if any(keyword in module_type for keyword in [
                'FourierFitting', 'FourierDetect', 
                'EdgeFusion', 'EdgeAware', 'OptimizedGSCNN'
            ]):
                key_modules[name] = module_type
                print(f"  ✓ {name}: {module_type}")
        
        if not key_modules:
            print("⚠️ 未找到关键特征模块，显示所有模块类型:")
            module_types = set()
            for name, module in model.model.named_modules():
                module_types.add(type(module).__name__)
            
            for i, mod_type in enumerate(sorted(module_types)):
                print(f"  {i+1:2d}. {mod_type}")
        
        # 创建虚拟输入
        print("\n📸 创建测试输入...")
        dummy_input = torch.randn(1, 3, 640, 640)
        
        # 特征存储
        captured_features = {}
        
        def capture_hook(name):
            def hook(module, input, output):
                captured_features[name] = output
                print(f"  📊 捕获 {name}: {type(output)} {getattr(output, 'shape', 'no_shape')}")
            return hook
        
        # 注册钩子
        hooks = []
        for name in key_modules:
            module = dict(model.model.named_modules())[name]
            hook = module.register_forward_hook(capture_hook(name))
            hooks.append(hook)
        
        print("\n⚡ 执行前向传播...")
        with torch.no_grad():
            try:
                output = model.model(dummy_input)
                print(f"✅ 前向传播成功，输出类型: {type(output)}")
                if isinstance(output, (list, tuple)):
                    print(f"   输出长度: {len(output)}")
                    for i, out in enumerate(output):
                        print(f"     输出[{i}]: {type(out)} {getattr(out, 'shape', 'no_shape')}")
            except Exception as e:
                print(f"❌ 前向传播失败: {e}")
        
        # 清理钩子
        for hook in hooks:
            hook.remove()
        
        # 可视化捕获的特征
        print(f"\n🎨 可视化 {len(captured_features)} 个特征...")
        save_dir = Path('feature_visualization')
        save_dir.mkdir(exist_ok=True)
        
        for name, feature in captured_features.items():
            try:
                visualize_single_feature(feature, name, save_dir)
            except Exception as e:
                print(f"  ⚠️ 跳过 {name}: {e}")
        
        print("✅ 特征可视化完成!")
        
    except Exception as e:
        print(f"❌ 可视化失败: {e}")
        import traceback
        traceback.print_exc()

def visualize_single_feature(feature, name, save_dir):
    """可视化单个特征"""
    if isinstance(feature, (list, tuple)):
        # 如果是列表，取第一个元素
        feature = feature[0] if len(feature) > 0 else None
        if feature is None:
            return
    
    if not hasattr(feature, 'shape'):
        print(f"  ⚠️ {name} 没有 shape 属性")
        return
    
    # 转到CPU并转换为numpy
    if hasattr(feature, 'cpu'):
        feature = feature.cpu()
    if hasattr(feature, 'detach'):
        feature = feature.detach()
    
    feat_np = feature.numpy()
    
    print(f"  📊 {name}: {feat_np.shape}")
    
    # 处理不同维度
    if feat_np.ndim == 4:  # [B, C, H, W]
        feat_np = feat_np[0]  # 取第一个batch
    
    if feat_np.ndim == 3:  # [C, H, W]
        C, H, W = feat_np.shape
        
        # 显示前6个通道
        num_channels = min(6, C)
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        fig.suptitle(f'{name}\nShape: {feat_np.shape}', fontsize=14)
        
        for i in range(6):
            row, col = i // 3, i % 3
            ax = axes[row, col]
            
            if i < num_channels:
                channel = feat_np[i]
                
                # 归一化
                if channel.max() > channel.min():
                    channel = (channel - channel.min()) / (channel.max() - channel.min())
                
                im = ax.imshow(channel, cmap='viridis')
                ax.set_title(f'Channel {i}')
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            else:
                ax.axis('off')
        
        plt.tight_layout()
        
        # 保存
        safe_name = name.replace('.', '_').replace('/', '_')
        save_path = save_dir / f'{safe_name}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"    💾 保存到: {save_path}")
    
    elif feat_np.ndim == 2:  # [H, W]
        plt.figure(figsize=(8, 6))
        
        # 归一化
        if feat_np.max() > feat_np.min():
            feat_np = (feat_np - feat_np.min()) / (feat_np.max() - feat_np.min())
        
        plt.imshow(feat_np, cmap='viridis')
        plt.title(f'{name}\nShape: {feat_np.shape}')
        plt.colorbar()
        plt.axis('off')
        
        safe_name = name.replace('.', '_').replace('/', '_')
        save_path = save_dir / f'{safe_name}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"    💾 保存到: {save_path}")

def create_feature_summary():
    """创建特征总结"""
    print("\n📋 创建模型特征总结...")
    
    try:
        from ultralytics import YOLO
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
        
        print("🏗️ 模型架构分析:")
        print(f"   总层数: {len(list(model.model.model))}")
        
        # 分析各层类型
        layer_types = {}
        for i, layer in enumerate(model.model.model):
            layer_type = type(layer).__name__
            if layer_type not in layer_types:
                layer_types[layer_type] = []
            layer_types[layer_type].append(i)
        
        print("\n📊 层类型分布:")
        for layer_type, indices in sorted(layer_types.items()):
            print(f"   {layer_type}: {len(indices)} 层 {indices}")
        
        # 查找检测头
        print("\n🎯 检测头分析:")
        for i, layer in enumerate(model.model.model):
            if 'Detect' in type(layer).__name__:
                print(f"   层 {i}: {type(layer).__name__}")
                if hasattr(layer, 'nc'):
                    print(f"      类别数: {layer.nc}")
                if hasattr(layer, 'stride'):
                    print(f"      步长: {layer.stride}")
        
    except Exception as e:
        print(f"❌ 分析失败: {e}")

if __name__ == '__main__':
    print("="*60)
    print("🎨 YOLOv8-EdgeAware 简单特征可视化")
    print("="*60)
    
    # 创建特征总结
    create_feature_summary()
    
    # 可视化特征
    visualize_features_direct()
    
    print("\n" + "="*60)
    print("✨ 可视化完成! 检查 feature_visualization/ 目录")
    print("="*60)
