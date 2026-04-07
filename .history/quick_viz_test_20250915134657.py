# 快速可视化测试
import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2
from pathlib import Path

def quick_feature_visualization():
    """快速测试特征可视化"""
    print("🚀 快速特征可视化测试...")
    
    try:
        from ultralytics import YOLO
        
        # 加载模型
        print("📁 加载YOLOv8-EdgeAware模型...")
        model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
        
        # 特征捕获
        features_captured = {}
        
        def capture_hook(layer_name):
            def hook(module, input, output):
                try:
                    if isinstance(output, (list, tuple)):
                        features_captured[layer_name] = [x.detach().cpu() for x in output]
                        print(f"  📊 捕获 {layer_name}: 列表长度 {len(output)}")
                    else:
                        features_captured[layer_name] = output.detach().cpu()
                        print(f"  📊 捕获 {layer_name}: {output.shape}")
                except Exception as e:
                    print(f"  ⚠️ {layer_name} 捕获失败: {e}")
            return hook
        
        # 注册关键层的钩子
        hooks = []
        key_layers = [
            ('model.9', '傅里叶拟合层'),
            ('model.10', '边缘融合层'),
            ('model.36', '标准检测头'),
            ('model.37', '傅里叶检测头'),
        ]
        
        print("\n🪝 注册特征提取钩子:")
        model_dict = dict(model.model.named_modules())
        for layer_name, description in key_layers:
            if layer_name in model_dict:
                module = model_dict[layer_name]
                hook = module.register_forward_hook(capture_hook(f"{layer_name}_{description}"))
                hooks.append(hook)
                print(f"  ✓ {layer_name}: {description} ({type(module).__name__})")
            else:
                print(f"  ❌ {layer_name}: 未找到")
        
        # 测试图像
        if Path('test_edge_image.jpg').exists():
            test_image = 'test_edge_image.jpg'
        else:
            print("📸 创建虚拟测试图像...")
            img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            cv2.rectangle(img, (100, 100), (500, 300), (0, 255, 0), 3)
            cv2.circle(img, (400, 400), 80, (255, 0, 0), 3)
            test_image = 'temp_test.jpg'
            cv2.imwrite(test_image, img)
        
        print(f"\n⚡ 运行推理: {test_image}")
        with torch.no_grad():
            results = model(test_image, verbose=False)
        
        # 移除钩子
        for hook in hooks:
            hook.remove()
        
        print(f"\n🎨 捕获到 {len(features_captured)} 个特征层")
        
        # 创建可视化
        if features_captured:
            create_quick_visualization(features_captured, test_image)
        else:
            print("⚠️ 没有捕获到特征，检查模型架构...")
            print("模型层列表:")
            for i, (name, module) in enumerate(model.model.named_modules()):
                if i < 20:  # 只显示前20层
                    print(f"  {name}: {type(module).__name__}")
        
        return len(features_captured) > 0
        
    except Exception as e:
        print(f"❌ 可视化失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def create_quick_visualization(features_dict, image_path):
    """创建快速可视化"""
    print("🖼️ 创建可视化图...")
    
    # 读取原图
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 创建保存目录
    save_dir = Path('feature_viz_output')
    save_dir.mkdir(exist_ok=True)
    
    # 可视化每个特征
    for i, (name, feature) in enumerate(features_dict.items()):
        try:
            print(f"  🎨 处理特征: {name}")
            
            # 处理不同格式的特征
            if isinstance(feature, list):
                if len(feature) > 0:
                    feature = feature[0]  # 取第一个
                else:
                    continue
            
            if not hasattr(feature, 'shape'):
                continue
            
            # 转换为numpy
            if hasattr(feature, 'numpy'):
                feat_np = feature.numpy()
            else:
                feat_np = feature.detach().cpu().numpy() if hasattr(feature, 'detach') else np.array(feature)
            
            # 处理维度
            if feat_np.ndim == 4:  # [B, C, H, W]
                feat_np = feat_np[0]
            
            if feat_np.ndim == 3:  # [C, H, W]
                C, H, W = feat_np.shape
                
                # 创建多子图显示
                num_show = min(8, C)
                fig, axes = plt.subplots(2, 4, figsize=(16, 8))
                fig.suptitle(f'{name}\nShape: {feat_np.shape}', fontsize=14)
                
                for j in range(8):
                    row, col = j // 4, j % 4
                    ax = axes[row, col]
                    
                    if j < num_show:
                        channel = feat_np[j]
                        
                        # 归一化
                        if channel.max() > channel.min():
                            channel_norm = (channel - channel.min()) / (channel.max() - channel.min())
                        else:
                            channel_norm = channel
                        
                        im = ax.imshow(channel_norm, cmap='viridis')
                        ax.set_title(f'通道 {j}')
                        ax.axis('off')
                        
                        # 添加颜色条
                        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    else:
                        ax.axis('off')
                
                plt.tight_layout()
                
                # 保存
                safe_name = name.replace('.', '_').replace(' ', '_').replace('/', '_')
                save_path = save_dir / f'{safe_name}.png'
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close()
                
                print(f"    💾 保存: {save_path}")
            
            elif feat_np.ndim == 2:  # [H, W]
                plt.figure(figsize=(10, 8))
                
                # 归一化
                if feat_np.max() > feat_np.min():
                    feat_norm = (feat_np - feat_np.min()) / (feat_np.max() - feat_np.min())
                else:
                    feat_norm = feat_np
                
                plt.imshow(feat_norm, cmap='viridis')
                plt.title(f'{name}\nShape: {feat_np.shape}')
                plt.colorbar()
                plt.axis('off')
                
                safe_name = name.replace('.', '_').replace(' ', '_').replace('/', '_')
                save_path = save_dir / f'{safe_name}.png'
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close()
                
                print(f"    💾 保存: {save_path}")
            
            else:
                print(f"    ⚠️ 跳过维度 {feat_np.ndim}: {feat_np.shape}")
                
        except Exception as e:
            print(f"    ❌ 处理 {name} 失败: {e}")
    
    # 创建总结图
    create_summary_plot(img_rgb, save_dir)

def create_summary_plot(original_image, save_dir):
    """创建总结对比图"""
    print("📊 创建总结图...")
    
    try:
        # 读取生成的特征图
        feature_files = list(save_dir.glob('*.png'))
        
        if len(feature_files) == 0:
            print("⚠️ 没有找到特征图")
            return
        
        # 创建对比图
        n_features = min(3, len(feature_files))
        fig, axes = plt.subplots(1, n_features + 1, figsize=(4 * (n_features + 1), 4))
        
        if n_features == 0:
            axes = [axes]
        
        # 显示原图
        axes[0].imshow(original_image)
        axes[0].set_title('原始图像')
        axes[0].axis('off')
        
        # 显示特征图
        for i, feature_file in enumerate(feature_files[:n_features]):
            try:
                feat_img = plt.imread(feature_file)
                axes[i + 1].imshow(feat_img)
                axes[i + 1].set_title(f'特征 {i+1}')
                axes[i + 1].axis('off')
            except Exception as e:
                print(f"  ⚠️ 读取 {feature_file} 失败: {e}")
        
        plt.suptitle('YOLOv8-EdgeAware 特征可视化总结', fontsize=16)
        plt.tight_layout()
        
        summary_path = save_dir / 'feature_summary.png'
        plt.savefig(summary_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"📊 总结图保存: {summary_path}")
        
    except Exception as e:
        print(f"❌ 创建总结图失败: {e}")

if __name__ == '__main__':
    print("="*60)
    print("🎨 YOLOv8-EdgeAware 快速特征可视化")
    print("="*60)
    
    success = quick_feature_visualization()
    
    if success:
        print("\n✅ 特征可视化成功!")
        print("📁 查看结果: feature_viz_output/")
    else:
        print("\n❌ 特征可视化失败")
    
    print("="*60)
