# Ultralytics YOLO 🚀, AGPL-3.0 license
"""实时特征可视化模块 - 集成到模型架构中"""

import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import cv2
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import threading
import time
from collections import defaultdict

class FeatureVisualizationConfig:
    """特征可视化配置类"""
    
    def __init__(self):
        self.enabled = False  # 是否启用可视化
        self.save_dir = "feature_viz_output"  # 保存目录
        self.save_every_n_steps = 10  # 每N步保存一次
        self.max_channels = 16  # 最大显示通道数
        self.batch_idx = 0  # 可视化的batch索引
        self.async_save = True  # 异步保存
        self.modules_to_viz = {  # 要可视化的模块
            'fourier_fitting': True,
            'edge_fusion': True,
            'sobel_attention': True,
            'backbone_features': True
        }
        self.current_step = 0
        
    def should_visualize(self) -> bool:
        """判断是否应该进行可视化"""
        if not self.enabled:
            return False
        self.current_step += 1
        return self.current_step % self.save_every_n_steps == 0


# 全局配置实例
viz_config = FeatureVisualizationConfig()


class AsyncFeatureVisualizer:
    """异步特征可视化器"""
    
    def __init__(self):
        self.save_queue = []
        self.lock = threading.Lock()
        self.worker_thread = None
        self.running = False
        
    def start_worker(self):
        """启动工作线程"""
        if self.worker_thread is None or not self.worker_thread.is_alive():
            self.running = True
            self.worker_thread = threading.Thread(target=self._worker, daemon=True)
            self.worker_thread.start()
    
    def stop_worker(self):
        """停止工作线程"""
        self.running = False
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=5.0)
    
    def _worker(self):
        """工作线程主循环"""
        while self.running:
            with self.lock:
                if self.save_queue:
                    task = self.save_queue.pop(0)
                else:
                    task = None
            
            if task:
                try:
                    self._save_feature_map(*task)
                except Exception as e:
                    print(f"可视化保存错误: {e}")
            else:
                time.sleep(0.1)
    
    def queue_save(self, feature_tensor: torch.Tensor, name: str, save_path: str):
        """将保存任务加入队列"""
        if viz_config.async_save:
            with self.lock:
                self.save_queue.append((feature_tensor.detach().cpu(), name, save_path))
                if not self.running:
                    self.start_worker()
        else:
            self._save_feature_map(feature_tensor.detach().cpu(), name, save_path)
    
    def _save_feature_map(self, feature_tensor: torch.Tensor, name: str, save_path: str):
        """保存特征图"""
        try:
            if feature_tensor.dim() == 4:  # [B, C, H, W]
                feature_tensor = feature_tensor[viz_config.batch_idx]
            
            if feature_tensor.dim() != 3:  # [C, H, W]
                return
                
            C, H, W = feature_tensor.shape
            num_channels = min(C, viz_config.max_channels)
            
            # 创建子图
            cols = 4
            rows = (num_channels + cols - 1) // cols
            
            fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
            if rows == 1:
                axes = axes.reshape(1, -1)
            
            fig.suptitle(f'{name}\n形状: {feature_tensor.shape}\n步骤: {viz_config.current_step}', 
                        fontsize=12, fontweight='bold')
            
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
                    ax.set_title(f'通道 {i}', fontsize=8)
                    ax.axis('off')
                    
                    # 添加颜色条
                    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                else:
                    ax.axis('off')
            
            plt.tight_layout()
            
            # 确保目录存在
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            # 保存图片
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            print(f"保存特征图失败 {name}: {e}")


# 全局可视化器实例
async_visualizer = AsyncFeatureVisualizer()


def visualize_feature_map(feature_tensor: torch.Tensor, 
                         module_name: str, 
                         layer_name: str = "",
                         step_suffix: str = ""):
    """
    可视化特征图的主函数
    
    Args:
        feature_tensor: 特征张量
        module_name: 模块名称
        layer_name: 层名称
        step_suffix: 步骤后缀
    """
    if not viz_config.should_visualize():
        return
        
    if module_name not in viz_config.modules_to_viz or not viz_config.modules_to_viz[module_name]:
        return
    
    # 生成保存路径
    timestamp = int(time.time())
    filename = f"{module_name}_{layer_name}_{step_suffix}_step{viz_config.current_step}_{timestamp}.png"
    save_path = os.path.join(viz_config.save_dir, module_name, filename)
    
    # 添加到保存队列
    display_name = f"{module_name} - {layer_name}" if layer_name else module_name
    async_visualizer.queue_save(feature_tensor, display_name, save_path)


def enable_feature_visualization(save_dir: str = "feature_viz_output",
                                save_every_n_steps: int = 10,
                                modules: Optional[Dict[str, bool]] = None,
                                max_channels: int = 16,
                                batch_idx: int = 0,
                                async_save: bool = True):
    """
    启用特征可视化
    
    Args:
        save_dir: 保存目录
        save_every_n_steps: 每N步保存一次
        modules: 要可视化的模块字典
        max_channels: 最大显示通道数
        batch_idx: 要可视化的batch索引
        async_save: 是否异步保存
    """
    viz_config.enabled = True
    viz_config.save_dir = save_dir
    viz_config.save_every_n_steps = save_every_n_steps
    viz_config.max_channels = max_channels
    viz_config.batch_idx = batch_idx
    viz_config.async_save = async_save
    viz_config.current_step = 0
    
    if modules:
        viz_config.modules_to_viz.update(modules)
    
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"✅ 特征可视化已启用")
    print(f"   保存目录: {save_dir}")
    print(f"   保存频率: 每 {save_every_n_steps} 步")
    print(f"   可视化模块: {[k for k, v in viz_config.modules_to_viz.items() if v]}")


def disable_feature_visualization():
    """禁用特征可视化"""
    viz_config.enabled = False
    async_visualizer.stop_worker()
    print("❌ 特征可视化已禁用")


def get_visualization_status():
    """获取可视化状态"""
    return {
        'enabled': viz_config.enabled,
        'save_dir': viz_config.save_dir,
        'current_step': viz_config.current_step,
        'modules': viz_config.modules_to_viz,
        'queue_size': len(async_visualizer.save_queue) if viz_config.async_save else 0
    }


class FeatureVisualizationMixin:
    """特征可视化混入类，可以被其他模块继承"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._viz_module_name = self.__class__.__name__
    
    def _visualize_features(self, features: torch.Tensor, layer_name: str = "", step_suffix: str = ""):
        """可视化特征的便捷方法"""
        if viz_config.enabled:
            visualize_feature_map(features, self._viz_module_name, layer_name, step_suffix)
    
    def _set_viz_module_name(self, name: str):
        """设置可视化模块名称"""
        self._viz_module_name = name


# 装饰器：为现有模块添加可视化功能
def add_feature_visualization(module_name: str):
    """装饰器：为模块添加特征可视化功能"""
    def decorator(cls):
        original_forward = cls.forward
        
        def new_forward(self, *args, **kwargs):
            # 执行原始forward
            result = original_forward(self, *args, **kwargs)
            
            # 可视化输出特征
            if viz_config.enabled and viz_config.modules_to_viz.get(module_name, False):
                if isinstance(result, torch.Tensor):
                    visualize_feature_map(result, module_name, "output")
                elif isinstance(result, (list, tuple)) and len(result) > 0:
                    for i, res in enumerate(result):
                        if isinstance(res, torch.Tensor):
                            visualize_feature_map(res, module_name, f"output_{i}")
            
            return result
        
        cls.forward = new_forward
        return cls
    
    return decorator


def create_feature_comparison_plot(features_dict: Dict[str, torch.Tensor], 
                                 save_path: str,
                                 title: str = "特征对比"):
    """
    创建特征对比图
    
    Args:
        features_dict: 特征字典 {name: tensor}
        save_path: 保存路径
        title: 图片标题
    """
    num_features = len(features_dict)
    if num_features == 0:
        return
        
    fig, axes = plt.subplots(2, num_features, figsize=(num_features * 4, 8))
    if num_features == 1:
        axes = axes.reshape(2, 1)
    
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    for idx, (name, feature) in enumerate(features_dict.items()):
        if feature.dim() == 4:
            feature = feature[0]  # 取第一个batch
        
        if feature.dim() == 3:
            # 上排：第一个通道
            axes[0, idx].imshow(feature[0].detach().cpu().numpy(), cmap='viridis')
            axes[0, idx].set_title(f'{name} - 通道0')
            axes[0, idx].axis('off')
            
            # 下排：平均所有通道
            avg_feature = feature.mean(dim=0).detach().cpu().numpy()
            axes[1, idx].imshow(avg_feature, cmap='viridis')
            axes[1, idx].set_title(f'{name} - 平均')
            axes[1, idx].axis('off')
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# 导出主要接口
__all__ = [
    'enable_feature_visualization',
    'disable_feature_visualization', 
    'get_visualization_status',
    'visualize_feature_map',
    'FeatureVisualizationMixin',
    'add_feature_visualization',
    'create_feature_comparison_plot',
    'viz_config'
]
