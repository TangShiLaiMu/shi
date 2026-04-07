# 测试傅里叶和边缘特征可视化
"""
Quick test script for feature visualization

Usage:
    python test_visualization.py
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2
from pathlib import Path
import os

def test_simple_visualization():
    """简单测试可视化功能"""
    print("🔄 测试双检测头模型特征提取...")
    
    try:
        from ultralytics import YOLO
        
        # 创建模型
        model_path = 'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml'
        print(f"📁 加载模型: {model_path}")
        
        model = YOLO(model_path)
        model.model.eval()
        
        # 创建测试图像
        print("🖼️ 创建测试图像...")
        test_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        test_path = 'test_image.jpg'
        cv2.imwrite(test_path, test_img)
        
        # 记录特征
        features = {}
        
        def feature_hook(name):
            def hook(module, input, output):
                print(f"  🔗 捕获特征: {name}, 输出类型: {type(output)}")
                if isinstance(output, (list, tuple)):
                    print(f"    列表长度: {len(output)}")
                    features[name] = [f.detach().cpu() if hasattr(f, 'detach') else f for f in output]
                    for i, f in enumerate(output):
                        if hasattr(f, 'shape'):
                            print(f"      列表[{i}] 形状: {f.shape}")
                else:
                    features[name] = output.detach().cpu() if hasattr(output, 'detach') else output
                    if hasattr(output, 'shape'):
                        print(f"    张量形状: {output.shape}")
            return hook
        
        # 注册钩子
        print("🪝 注册特征提取钩子...")
        hooks = []
        for name, module in model.model.named_modules():
            if any(keyword in name for keyword in [
                'FourierFitting', 'FourierDetect', 
                'EdgeFusion', 'EdgeAware', 'OptimizedGSCNN_edge',
                'model.4', 'model.6', 'model.8', 'model.9', 'model.10', 'model.11'
            ]):
                print(f"  注册: {name} ({type(module).__name__})")
                hook = module.register_forward_hook(feature_hook(name))
                hooks.append(hook)
        
        # 运行推理
        print("⚡ 执行前向传播...")
        with torch.no_grad():
            results = model(test_path, verbose=False)
        
        # 移除钩子
        for hook in hooks:
            hook.remove()
        
        print(f"\n📊 特征提取结果:")
        print(f"  捕获到 {len(features)} 个特征")
        
        # 分类特征
        fourier_features = {}
        edge_features = {}
        backbone_features = {}
        
        for name, feature in features.items():
            if any(keyword in name for keyword in ['FourierFitting', 'FourierDetect']):
                fourier_features[name] = feature
                print(f"  🌊 傅里叶: {name}")
            elif any(keyword in name for keyword in ['EdgeFusion', 'EdgeAware', 'OptimizedGSCNN_edge']):
                edge_features[name] = feature
                print(f"  🎯 边缘: {name}")
            else:
                backbone_features[name] = feature
                print(f"  🔧 骨干: {name}")
        
        # 创建可视化
        print("\n🎨 开始可视化...")
        save_dir = Path('visualization_results')
        save_dir.mkdir(exist_ok=True)
        
        # 可视化示例特征
        if features:
            visualize_sample_features(features, save_dir)
        else:
            print("⚠️ 未捕获到任何特征")
        
        # 清理
        if os.path.exists(test_path):
            os.remove(test_path)
        
        print("✅ 测试完成!")
        return len(features) > 0
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def visualize_sample_features(features, save_dir):
    """可视化示例特征"""
    print("🖼️ 生成特征图...")
    
    # 选择几个代表性特征进行可视化
    sample_features = list(features.items())[:3]  # 只取前3个特征
    
    for name, feature in sample_features:
        try:
            # 处理不同类型的特征
            if isinstance(feature, list) and len(feature) > 0:
                feature = feature[0]  # 取第一个
            
            if not hasattr(feature, 'shape'):
                continue
                
            # 转换为numpy数组
            if hasattr(feature, 'numpy'):
                feature_np = feature.numpy()
            elif hasattr(feature, 'detach'):
                feature_np = feature.detach().cpu().numpy()
            else:
                feature_np = np.array(feature)
            
            # 处理不同维度
            if feature_np.ndim == 4:  # [B, C, H, W]
                feature_np = feature_np[0]  # 取第一个batch
            
            if feature_np.ndim == 3:  # [C, H, W]
                # 创建子图显示前几个通道
                C, H, W = feature_np.shape
                num_show = min(6, C)
                
                fig, axes = plt.subplots(2, 3, figsize=(12, 8))
                fig.suptitle(f'特征: {name}\n形状: {feature_np.shape}', fontsize=14)
                
                for i in range(6):
                    row, col = i // 3, i % 3
                    ax = axes[row, col]
                    
                    if i < num_show:
                        channel_data = feature_np[i]
                        
                        # 归一化
                        if channel_data.max() > channel_data.min():
                            channel_data = (channel_data - channel_data.min()) / (channel_data.max() - channel_data.min())
                        
                        im = ax.imshow(channel_data, cmap='viridis')
                        ax.set_title(f'通道 {i}')
                        ax.axis('off')
                        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    else:
                        ax.axis('off')
                
                plt.tight_layout()
                
                # 保存
                safe_name = name.replace('.', '_').replace('/', '_')
                save_path = save_dir / f"feature_{safe_name}.png"
                plt.savefig(save_path, dpi=100, bbox_inches='tight')
                plt.close()
                
                print(f"  💾 保存: {save_path}")
            
            elif feature_np.ndim == 2:  # [H, W]
                plt.figure(figsize=(8, 6))
                plt.imshow(feature_np, cmap='viridis')
                plt.title(f'特征: {name}\n形状: {feature_np.shape}')
                plt.colorbar()
                
                safe_name = name.replace('.', '_').replace('/', '_')
                save_path = save_dir / f"feature_{safe_name}.png"
                plt.savefig(save_path, dpi=100, bbox_inches='tight')
                plt.close()
                
                print(f"  💾 保存: {save_path}")
        
        except Exception as e:
            print(f"  ⚠️ 跳过特征 {name}: {e}")

def main():
    """主函数"""
    print("="*50)
    print("🎯 YOLOv8-EdgeAware 特征可视化测试")
    print("="*50)
    
    success = test_simple_visualization()
    
    if success:
        print("\n🎉 可视化测试成功!")
        print("💡 使用完整版本:")
        print("   python visualize_features.py --source path/to/image.jpg")
    else:
        print("\n❌ 可视化测试失败")
        print("💡 检查模型配置和依赖项")

if __name__ == '__main__':
    main()
