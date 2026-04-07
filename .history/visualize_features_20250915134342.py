# 傅里叶特征图和边缘图可视化工具
"""
Visualize Fourier features and Edge features from YOLOv8-EdgeAware model

Usage:
    python visualize_features.py --source path/to/image.jpg --model path/to/model.yaml
"""

import argparse
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import cv2
from pathlib import Path
import os

from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, colors

class FeatureVisualizer:
    """傅里叶和边缘特征可视化器"""
    
    def __init__(self, model_path, device='cpu'):
        """
        初始化可视化器
        
        Args:
            model_path: 模型配置文件或权重文件路径
            device: 设备类型
        """
        self.device = device
        self.model = YOLO(model_path)
        self.model.model.eval()
        
        # 特征存储
        self.fourier_features = {}
        self.edge_features = {}
        self.backbone_features = {}
        
        # 注册钩子
        self._register_hooks()
        
    def _register_hooks(self):
        """注册前向钩子以提取特征"""
        
        def fourier_hook(name):
            def hook(module, input, output):
                if isinstance(output, (list, tuple)):
                    self.fourier_features[name] = [f.detach().cpu() for f in output]
                else:
                    self.fourier_features[name] = output.detach().cpu()
            return hook
            
        def edge_hook(name):
            def hook(module, input, output):
                if isinstance(output, (list, tuple)):
                    self.edge_features[name] = [f.detach().cpu() for f in output]
                else:
                    self.edge_features[name] = output.detach().cpu()
            return hook
            
        def backbone_hook(name):
            def hook(module, input, output):
                self.backbone_features[name] = output.detach().cpu()
            return hook
        
        # 遍历模型找到关键模块
        for name, module in self.model.model.named_modules():
            if 'FourierFitting' in name or 'FourierDetect' in name:
                print(f"注册傅里叶钩子: {name}")
                module.register_forward_hook(fourier_hook(name))
            elif 'EdgeFusion' in name or 'EdgeAware' in name or 'OptimizedGSCNN_edge' in name:
                print(f"注册边缘钩子: {name}")
                module.register_forward_hook(edge_hook(name))
            elif any(x in name for x in ['model.4', 'model.6', 'model.8', 'model.10', 'model.11']):
                # P3, P4, P5特征和融合后的特征
                module.register_forward_hook(backbone_hook(name))
    
    def extract_features(self, image_path):
        """
        提取图像的傅里叶和边缘特征
        
        Args:
            image_path: 图像路径
            
        Returns:
            dict: 包含各种特征的字典
        """
        # 清空之前的特征
        self.fourier_features.clear()
        self.edge_features.clear()
        self.backbone_features.clear()
        
        # 读取图像
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        # 预处理
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 模型预测（触发钩子）
        with torch.no_grad():
            results = self.model(image_path, verbose=False)
        
        return {
            'original_image': img_rgb,
            'fourier_features': self.fourier_features,
            'edge_features': self.edge_features,
            'backbone_features': self.backbone_features,
            'results': results
        }
    
    def visualize_fourier_features(self, features, save_dir=None):
        """可视化傅里叶特征"""
        if not features:
            print("⚠️ 没有找到傅里叶特征")
            return
            
        print(f"🌊 可视化 {len(features)} 个傅里叶特征...")
        
        for name, feature in features.items():
            if isinstance(feature, list):
                for i, feat in enumerate(feature):
                    self._plot_feature_maps(feat, f"傅里叶特征 - {name} - 层{i}", 
                                          save_path=f"{save_dir}/fourier_{name}_layer{i}.png" if save_dir else None)
            else:
                self._plot_feature_maps(feature, f"傅里叶特征 - {name}",
                                      save_path=f"{save_dir}/fourier_{name}.png" if save_dir else None)
    
    def visualize_edge_features(self, features, save_dir=None):
        """可视化边缘特征"""
        if not features:
            print("⚠️ 没有找到边缘特征")
            return
            
        print(f"🎯 可视化 {len(features)} 个边缘特征...")
        
        for name, feature in features.items():
            if isinstance(feature, list):
                for i, feat in enumerate(feature):
                    self._plot_feature_maps(feat, f"边缘特征 - {name} - 层{i}",
                                          save_path=f"{save_dir}/edge_{name}_layer{i}.png" if save_dir else None)
            else:
                self._plot_feature_maps(feature, f"边缘特征 - {name}",
                                      save_path=f"{save_dir}/edge_{name}.png" if save_dir else None)
    
    def visualize_backbone_features(self, features, save_dir=None):
        """可视化骨干网络特征"""
        if not features:
            print("⚠️ 没有找到骨干网络特征")
            return
            
        print(f"🔧 可视化 {len(features)} 个骨干网络特征...")
        
        # 选择关键层进行可视化
        key_layers = ['model.4', 'model.6', 'model.8', 'model.10', 'model.11']  # P3, P4, P5, EdgeFusion, SPPF
        
        for name, feature in features.items():
            if any(key in name for key in key_layers):
                self._plot_feature_maps(feature, f"骨干特征 - {name}",
                                      save_path=f"{save_dir}/backbone_{name.replace('.', '_')}.png" if save_dir else None)
    
    def _plot_feature_maps(self, feature_tensor, title, max_channels=16, save_path=None):
        """绘制特征图"""
        if feature_tensor.dim() == 4:  # [B, C, H, W]
            feature_tensor = feature_tensor[0]  # 取第一个batch
        
        if feature_tensor.dim() != 3:  # [C, H, W]
            print(f"⚠️ 跳过维度不匹配的特征: {title}, shape: {feature_tensor.shape}")
            return
        
        C, H, W = feature_tensor.shape
        num_channels = min(C, max_channels)
        
        # 创建子图
        cols = 4
        rows = (num_channels + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
        if rows == 1:
            axes = axes.reshape(1, -1)
        
        fig.suptitle(f'{title}\n形状: {feature_tensor.shape}', fontsize=14, fontweight='bold')
        
        for i in range(rows * cols):
            row, col = i // cols, i % cols
            ax = axes[row, col]
            
            if i < num_channels:
                # 显示特征图
                feature_map = feature_tensor[i].numpy()
                
                # 归一化到0-1
                fmin, fmax = feature_map.min(), feature_map.max()
                if fmax > fmin:
                    feature_map = (feature_map - fmin) / (fmax - fmin)
                
                im = ax.imshow(feature_map, cmap='viridis', aspect='auto')
                ax.set_title(f'通道 {i}', fontsize=10)
                ax.axis('off')
                
                # 添加颜色条
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            else:
                ax.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"💾 保存: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def create_comparison_plot(self, original_image, features, save_dir=None):
        """创建对比图"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 原图
        axes[0, 0].imshow(original_image)
        axes[0, 0].set_title('原始图像', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        
        # 选择代表性特征进行对比
        feature_types = [
            ('backbone_features', '骨干特征'),
            ('edge_features', '边缘特征'),
            ('fourier_features', '傅里叶特征')
        ]
        
        for idx, (feat_type, title) in enumerate(feature_types):
            if feat_type in features and features[feat_type]:
                # 上排：第一个特征
                first_key = list(features[feat_type].keys())[0]
                first_feat = features[feat_type][first_key]
                
                if isinstance(first_feat, list):
                    first_feat = first_feat[0]
                
                if first_feat.dim() == 4:
                    first_feat = first_feat[0]
                
                if first_feat.dim() == 3:
                    # 取前3个通道，模拟RGB
                    if first_feat.shape[0] >= 3:
                        rgb_feat = first_feat[:3].permute(1, 2, 0).numpy()
                        rgb_feat = (rgb_feat - rgb_feat.min()) / (rgb_feat.max() - rgb_feat.min())
                        axes[0, idx + 1].imshow(rgb_feat)
                    else:
                        axes[0, idx + 1].imshow(first_feat[0].numpy(), cmap='viridis')
                
                axes[0, idx + 1].set_title(f'{title} (上层)', fontsize=12, fontweight='bold')
                axes[0, idx + 1].axis('off')
                
                # 下排：第二个特征（如果有）
                if len(features[feat_type]) > 1:
                    second_key = list(features[feat_type].keys())[1]
                    second_feat = features[feat_type][second_key]
                    
                    if isinstance(second_feat, list):
                        second_feat = second_feat[0]
                    
                    if second_feat.dim() == 4:
                        second_feat = second_feat[0]
                    
                    if second_feat.dim() == 3:
                        if second_feat.shape[0] >= 3:
                            rgb_feat = second_feat[:3].permute(1, 2, 0).numpy()
                            rgb_feat = (rgb_feat - rgb_feat.min()) / (rgb_feat.max() - rgb_feat.min())
                            axes[1, idx + 1].imshow(rgb_feat)
                        else:
                            axes[1, idx + 1].imshow(second_feat[0].numpy(), cmap='viridis')
                    
                    axes[1, idx + 1].set_title(f'{title} (下层)', fontsize=12, fontweight='bold')
                    axes[1, idx + 1].axis('off')
                else:
                    axes[1, idx + 1].axis('off')
            else:
                axes[0, idx + 1].text(0.5, 0.5, f'无{title}', ha='center', va='center')
                axes[0, idx + 1].axis('off')
                axes[1, idx + 1].axis('off')
        
        # 下排第一个显示检测结果
        if 'results' in features and features['results']:
            result_img = features['results'][0].plot()
            axes[1, 0].imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
            axes[1, 0].set_title('检测结果', fontsize=12, fontweight='bold')
            axes[1, 0].axis('off')
        else:
            axes[1, 0].axis('off')
        
        plt.suptitle('YOLOv8-EdgeAware 特征可视化对比', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_dir:
            save_path = f"{save_dir}/feature_comparison.png"
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"💾 保存对比图: {save_path}")
        else:
            plt.show()
        
        plt.close()

def main():
    parser = argparse.ArgumentParser(description='可视化傅里叶特征图和边缘图')
    parser.add_argument('--source', type=str, required=True, help='输入图像路径')
    parser.add_argument('--model', type=str, 
                       default='ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml',
                       help='模型配置文件路径')
    parser.add_argument('--device', type=str, default='cpu', help='设备类型')
    parser.add_argument('--save-dir', type=str, default='visualization_results', 
                       help='保存目录')
    parser.add_argument('--show-fourier', action='store_true', help='显示傅里叶特征')
    parser.add_argument('--show-edge', action='store_true', help='显示边缘特征')
    parser.add_argument('--show-backbone', action='store_true', help='显示骨干网络特征')
    parser.add_argument('--show-comparison', action='store_true', help='显示对比图')
    
    args = parser.parse_args()
    
    # 如果没有指定显示选项，默认显示所有
    if not any([args.show_fourier, args.show_edge, args.show_backbone, args.show_comparison]):
        args.show_fourier = args.show_edge = args.show_backbone = args.show_comparison = True
    
    print("🚀 初始化特征可视化器...")
    visualizer = FeatureVisualizer(args.model, args.device)
    
    print(f"📸 处理图像: {args.source}")
    features = visualizer.extract_features(args.source)
    
    # 创建保存目录
    save_dir = Path(args.save_dir)
    save_dir.mkdir(exist_ok=True)
    
    print(f"💾 结果将保存到: {save_dir}")
    
    # 可视化不同类型的特征
    if args.show_fourier:
        visualizer.visualize_fourier_features(features['fourier_features'], save_dir)
    
    if args.show_edge:
        visualizer.visualize_edge_features(features['edge_features'], save_dir)
    
    if args.show_backbone:
        visualizer.visualize_backbone_features(features['backbone_features'], save_dir)
    
    if args.show_comparison:
        visualizer.create_comparison_plot(features['original_image'], features, save_dir)
    
    print("✅ 特征可视化完成!")
    
    # 打印总结信息
    print(f"\n📊 特征提取总结:")
    print(f"   傅里叶特征: {len(features['fourier_features'])} 个")
    print(f"   边缘特征: {len(features['edge_features'])} 个")
    print(f"   骨干特征: {len(features['backbone_features'])} 个")

if __name__ == '__main__':
    main()
