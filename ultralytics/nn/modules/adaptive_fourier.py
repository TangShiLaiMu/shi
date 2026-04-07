#!/usr/bin/env python3
"""
自适应傅里叶级数模块
根据物体大小自动选择合适的傅里叶级数阶数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import math


class AdaptiveFourierSelector:
    """
    自适应傅里叶级数选择器
    根据物体尺寸动态选择合适的傅里叶级数阶数
    """
    
    def __init__(self, 
                 min_ft_coef: int = 2, 
                 max_ft_coef: int = 6,
                 size_thresholds: List[float] = [32, 64, 128, 256],
                 area_based: bool = True):
        """
        初始化自适应选择器
        
        Args:
            min_ft_coef: 最小傅里叶级数项数（用于大物体）
            max_ft_coef: 最大傅里叶级数项数（用于小物体）
            size_thresholds: 尺寸阈值列表，用于分级
            area_based: 是否基于面积判断（否则基于最大边长）
        """
        self.min_ft_coef = min_ft_coef
        self.max_ft_coef = max_ft_coef
        self.size_thresholds = sorted(size_thresholds)
        self.area_based = area_based
        
        # 计算每个阶段的傅里叶级数项数
        self.ft_coef_levels = self._compute_ft_levels()
        
    def _compute_ft_levels(self) -> List[int]:
        """计算不同尺寸级别对应的傅里叶级数项数"""
        num_levels = len(self.size_thresholds) + 1
        ft_levels = []
        
        for i in range(num_levels):
            # 大物体用低阶，小物体用高阶
            ratio = 1 - (i / (num_levels - 1))  # 从1递减到0
            ft_coef = int(self.min_ft_coef + ratio * (self.max_ft_coef - self.min_ft_coef))
            ft_levels.append(max(self.min_ft_coef, ft_coef))
            
        return ft_levels
    
    def get_object_size(self, bboxes: torch.Tensor) -> torch.Tensor:
        """
        计算物体尺寸
        
        Args:
            bboxes: 边界框 [N, 4] (x1, y1, x2, y2)
            
        Returns:
            sizes: 物体尺寸 [N]
        """
        if len(bboxes.shape) != 2 or bboxes.shape[1] != 4:
            raise ValueError(f"期望bboxes形状为[N, 4]，实际为{bboxes.shape}")
            
        widths = bboxes[:, 2] - bboxes[:, 0]
        heights = bboxes[:, 3] - bboxes[:, 1]
        
        if self.area_based:
            sizes = widths * heights  # 面积
        else:
            sizes = torch.maximum(widths, heights)  # 最大边长
            
        return sizes
    
    def select_ft_coef(self, bboxes: torch.Tensor) -> torch.Tensor:
        """
        根据边界框选择合适的傅里叶级数项数
        
        Args:
            bboxes: 边界框 [N, 4]
            
        Returns:
            ft_coefs: 每个物体的傅里叶级数项数 [N]
        """
        sizes = self.get_object_size(bboxes)
        ft_coefs = torch.zeros(len(sizes), dtype=torch.long, device=bboxes.device)
        
        for i, size in enumerate(sizes):
            # 找到合适的级别
            level = 0
            for threshold in self.size_thresholds:
                if size > threshold:
                    level += 1
                else:
                    break
            
            ft_coefs[i] = self.ft_coef_levels[level]
            
        return ft_coefs
    
    def get_statistics(self, bboxes: torch.Tensor) -> Dict:
        """获取选择统计信息"""
        sizes = self.get_object_size(bboxes)
        ft_coefs = self.select_ft_coef(bboxes)
        
        stats = {
            'size_mean': sizes.mean().item(),
            'size_std': sizes.std().item(),
            'size_min': sizes.min().item(),
            'size_max': sizes.max().item(),
            'ft_coef_distribution': {},
        }
        
        # 统计每个傅里叶级数的使用频率
        for ft_coef in range(self.min_ft_coef, self.max_ft_coef + 1):
            count = (ft_coefs == ft_coef).sum().item()
            stats['ft_coef_distribution'][ft_coef] = count
            
        return stats


class AdaptiveFourierProcessor(nn.Module):
    """
    自适应傅里叶处理器
    可以处理不同阶数的傅里叶级数
    """
    
    def __init__(self, 
                 max_ft_coef: int = 6, 
                 feature_dim: int = 256,
                 selector_config: Optional[Dict] = None):
        super().__init__()
        self.max_ft_coef = max_ft_coef
        self.feature_dim = feature_dim
        
        # 初始化自适应选择器
        selector_config = selector_config or {}
        self.selector = AdaptiveFourierSelector(
            max_ft_coef=max_ft_coef,
            **selector_config
        )
        
        # 为不同阶数创建专门的处理器
        self.processors = nn.ModuleDict()
        for ft_coef in range(self.selector.min_ft_coef, max_ft_coef + 1):
            coef_dim = 2 + 4 * ft_coef
            self.processors[str(ft_coef)] = nn.Sequential(
                nn.Linear(coef_dim, feature_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
                nn.Linear(feature_dim, feature_dim),
            )
    
    def forward(self, fourier_coeffs_dict: Dict[int, torch.Tensor]) -> torch.Tensor:
        """
        前向传播，处理不同阶数的傅里叶系数
        
        Args:
            fourier_coeffs_dict: {ft_coef: coeffs_tensor} 字典
            
        Returns:
            processed_features: 处理后的特征 [total_objects, feature_dim]
        """
        all_features = []
        
        for ft_coef_str, coeffs in fourier_coeffs_dict.items():
            if ft_coef_str in self.processors:
                features = self.processors[ft_coef_str](coeffs)
                all_features.append(features)
        
        if all_features:
            return torch.cat(all_features, dim=0)
        else:
            # 返回空tensor
            return torch.empty(0, self.feature_dim, device=next(self.parameters()).device)


class AdaptiveFourierLoss(nn.Module):
    """
    自适应傅里叶损失函数
    根据不同的傅里叶级数阶数应用不同的损失权重
    """
    
    def __init__(self, selector_config: Optional[Dict] = None):
        super().__init__()
        selector_config = selector_config or {}
        self.selector = AdaptiveFourierSelector(**selector_config)
        
        # 不同阶数的损失权重（低阶权重更大，因为更重要）
        self.loss_weights = {}
        for ft_coef in range(self.selector.min_ft_coef, self.selector.max_ft_coef + 1):
            # 低阶项权重更高
            weight = 1.0 + 0.2 * (self.selector.max_ft_coef - ft_coef)
            self.loss_weights[ft_coef] = weight
            
        self.smooth_l1 = nn.SmoothL1Loss(reduction='none')
    
    def forward(self, 
                pred_coeffs: torch.Tensor, 
                gt_coeffs: torch.Tensor,
                bboxes: torch.Tensor) -> torch.Tensor:
        """
        计算自适应傅里叶损失
        
        Args:
            pred_coeffs: 预测的傅里叶系数 [N, max_coef_dim]
            gt_coeffs: 真实的傅里叶系数 [N, max_coef_dim] 
            bboxes: 边界框 [N, 4]
            
        Returns:
            loss: 加权后的损失
        """
        # 选择合适的傅里叶级数阶数
        ft_coefs = self.selector.select_ft_coef(bboxes)
        
        total_loss = 0.0
        valid_samples = 0
        
        for i, ft_coef in enumerate(ft_coefs):
            ft_coef_val = ft_coef.item()
            coef_dim = 2 + 4 * ft_coef_val
            
            # 只对前coef_dim个系数计算损失
            pred_i = pred_coeffs[i, :coef_dim]
            gt_i = gt_coeffs[i, :coef_dim]
            
            # 计算损失
            loss_i = self.smooth_l1(pred_i, gt_i).mean()
            
            # 应用权重
            weight = self.loss_weights.get(ft_coef_val, 1.0)
            weighted_loss = weight * loss_i
            
            total_loss += weighted_loss
            valid_samples += 1
        
        return total_loss / max(valid_samples, 1)


class AdaptiveFourierConfig:
    """自适应傅里叶配置管理器"""
    
    @staticmethod
    def get_ppe_config() -> Dict:
        """获取PPE检测的自适应配置"""
        return {
            'min_ft_coef': 2,      # 大物体（如防护服）用2项
            'max_ft_coef': 5,      # 小物体（如手套）用5项
            'size_thresholds': [50, 100, 200],  # 基于像素面积
            'area_based': True,    # 使用面积判断
        }
    
    @staticmethod  
    def get_general_config() -> Dict:
        """获取通用目标检测的自适应配置"""
        return {
            'min_ft_coef': 3,
            'max_ft_coef': 8, 
            'size_thresholds': AdaptiveFourierConfig._compute_default_thresholds(),
            'area_based': True,
        }
    
    @staticmethod
    def _compute_default_thresholds() -> List[int]:
        """
        动态计算默认尺寸阈值
        
        Returns:
            计算得出的默认阈值列表
        """
        # 基于常见目标检测尺寸动态计算
        base_size = 32  # 最小检测尺寸
        growth_factor = 2.5  # 增长因子
        
        thresholds = []
        current_size = base_size
        
        # 生成4个阈值级别
        for i in range(4):
            thresholds.append(int(current_size))
            current_size *= growth_factor
        
        return thresholds
    
    @staticmethod
    def visualize_selection_strategy(config: Dict, max_size: float = 1000):
        """可视化选择策略"""
        import matplotlib.pyplot as plt
        
        selector = AdaptiveFourierSelector(**config)
        sizes = torch.linspace(1, max_size, 1000)
        
        # 创建虚拟边界框（正方形）
        sqrt_sizes = torch.sqrt(sizes)
        bboxes = torch.stack([
            torch.zeros_like(sqrt_sizes),
            torch.zeros_like(sqrt_sizes),
            sqrt_sizes,
            sqrt_sizes
        ], dim=1)
        
        ft_coefs = selector.select_ft_coef(bboxes)
        
        plt.figure(figsize=(10, 6))
        plt.plot(sizes.numpy(), ft_coefs.numpy(), 'b-', linewidth=2)
        plt.xlabel('物体尺寸 (面积)')
        plt.ylabel('傅里叶级数项数')
        plt.title('自适应傅里叶级数选择策略')
        plt.grid(True, alpha=0.3)
        
        # 添加阈值线
        for i, threshold in enumerate(selector.size_thresholds):
            plt.axvline(x=threshold, color='red', linestyle='--', alpha=0.7, 
                       label=f'阈值 {i+1}: {threshold}')
        
        plt.legend()
        plt.tight_layout()
        plt.savefig('adaptive_fourier_strategy.png', dpi=300, bbox_inches='tight')
        plt.show()


def demo_adaptive_fourier():
    """演示自适应傅里叶级数选择"""
    print("🎯 自适应傅里叶级数选择演示")
    print("=" * 50)
    
    # 创建测试数据
    bboxes = torch.tensor([
        [10, 10, 40, 40],      # 小物体 (面积=900)
        [0, 0, 60, 80],        # 中等物体 (面积=4800) 
        [50, 50, 200, 300],    # 大物体 (面积=37500)
        [100, 100, 120, 140],  # 小物体 (面积=800)
    ], dtype=torch.float32)
    
    # PPE配置
    ppe_config = AdaptiveFourierConfig.get_ppe_config()
    selector = AdaptiveFourierSelector(**ppe_config)
    
    # 选择傅里叶级数
    ft_coefs = selector.select_ft_coef(bboxes)
    sizes = selector.get_object_size(bboxes)
    
    print("📊 选择结果：")
    print("-" * 30)
    for i, (bbox, size, ft_coef) in enumerate(zip(bboxes, sizes, ft_coefs)):
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        print(f"物体 {i+1}: 尺寸({w:.0f}x{h:.0f}) 面积({size:.0f}) → 傅里叶级数{ft_coef}项")
    
    # 统计信息
    stats = selector.get_statistics(bboxes)
    print(f"\n📈 统计信息：")
    print(f"  平均尺寸: {stats['size_mean']:.1f}")
    print(f"  尺寸范围: {stats['size_min']:.0f} - {stats['size_max']:.0f}")
    print(f"  级数分布: {stats['ft_coef_distribution']}")
    
    # 可视化选择策略
    print("\n📊 生成选择策略可视化...")
    AdaptiveFourierConfig.visualize_selection_strategy(ppe_config)
    
    return selector, ft_coefs


if __name__ == "__main__":
    demo_adaptive_fourier()
