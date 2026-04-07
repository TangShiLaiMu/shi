# Ultralytics YOLO 🚀, AGPL-3.0 license
"""增强损失函数模块 - 支持边缘特征和傅里叶系数的综合损失计算"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, Optional, List

from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils import LOGGER
from ultralytics.nn.modules.network.global_state import global_state


class EdgeAwareDetectionLoss(v8DetectionLoss):
    """
    边缘感知检测损失函数
    
    在标准YOLOv8损失基础上增加边缘特征损失和傅里叶系数损失
    """
    
    def __init__(self, model, tal_topk=10, edge_weight=0.5, fourier_weight=0.3):
        """
        初始化边缘感知损失函数
        
        Args:
            model: YOLO模型
            tal_topk: TAL算法的topk参数
            edge_weight: 边缘损失权重
            fourier_weight: 傅里叶损失权重
        """
        super().__init__(model, tal_topk)
        
        self.edge_weight = edge_weight
        self.fourier_weight = fourier_weight
        
        # 边缘特征损失
        self.edge_loss_fn = EdgeFeatureLoss()
        
        # 傅里叶系数损失
        self.fourier_loss_fn = FourierCoefficientsLoss()
        
        LOGGER.info(f"EdgeAwareDetectionLoss 初始化: edge_weight={edge_weight}, fourier_weight={fourier_weight}")
    
    def __call__(self, preds, batch):
        """
        计算总损失
        
        Args:
            preds: 模型预测结果
            batch: 批次数据
            
        Returns:
            loss: 总损失
            loss_items: 损失项详情
        """
        # 1. 计算标准检测损失
        standard_loss, standard_loss_items = super().__call__(preds, batch)
        
        # 2. 计算边缘特征损失
        edge_loss = self._compute_edge_loss()
        
        # 3. 计算傅里叶系数损失
        fourier_loss = self._compute_fourier_loss()
        
        # 4. 组合损失
        total_loss = standard_loss + self.edge_weight * edge_loss + self.fourier_weight * fourier_loss
        
        # 5. 更新损失项
        enhanced_loss_items = torch.cat([
            standard_loss_items,
            edge_loss.unsqueeze(0),
            fourier_loss.unsqueeze(0)
        ])
        
        return total_loss, enhanced_loss_items
    
    def _compute_edge_loss(self):
        """计算边缘特征损失"""
        try:
            edge_features = global_state.get_edge_features()
            device = getattr(self, 'device', 'cuda' if torch.cuda.is_available() else 'cpu')
            
            if edge_features is None:
                return torch.tensor(0.0, device=device)
            
            # 计算边缘特征的一致性损失
            edge_loss = self.edge_loss_fn(edge_features)
            return edge_loss.to(device)
            
        except Exception as e:
            LOGGER.warning(f"EdgeAwareDetectionLoss 边缘损失计算失败: {e}")
            device = getattr(self, 'device', 'cuda' if torch.cuda.is_available() else 'cpu')
            return torch.tensor(0.0, device=device)
    
    def _compute_fourier_loss(self):
        """计算傅里叶系数损失"""
        try:
            fourier_coeffs = global_state.get_feature('fourier_coeffs')
            device = getattr(self, 'device', 'cuda' if torch.cuda.is_available() else 'cpu')
            
            if fourier_coeffs is None or len(fourier_coeffs) == 0:
                return torch.tensor(0.0, device=device)
            
            # 计算傅里叶系数的正则化损失
            fourier_loss = self.fourier_loss_fn(fourier_coeffs)
            return fourier_loss.to(device)
            
        except Exception as e:
            LOGGER.warning(f"EdgeAwareDetectionLoss 傅里叶损失计算失败: {e}")
            device = getattr(self, 'device', 'cuda' if torch.cuda.is_available() else 'cpu')
            return torch.tensor(0.0, device=device)


class EdgeFeatureLoss(nn.Module):
    """边缘特征损失函数"""
    
    def __init__(self, consistency_weight=1.0, sparsity_weight=0.1):
        super().__init__()
        self.consistency_weight = consistency_weight
        self.sparsity_weight = sparsity_weight
    
    def forward(self, edge_features):
        """
        计算边缘特征损失
        
        Args:
            edge_features: 边缘特征张量 [B, C, H, W]
            
        Returns:
            loss: 边缘特征损失
        """
        if edge_features is None:
            return torch.tensor(0.0, device='cuda' if torch.cuda.is_available() else 'cpu')
        
        # 1. 一致性损失：确保边缘特征在空间上连续
        consistency_loss = self._compute_consistency_loss(edge_features)
        
        # 2. 稀疏性损失：鼓励边缘特征稀疏化
        sparsity_loss = self._compute_sparsity_loss(edge_features)
        
        total_loss = (self.consistency_weight * consistency_loss + 
                     self.sparsity_weight * sparsity_loss)
        
        return total_loss
    
    def _compute_consistency_loss(self, edge_features):
        """计算空间一致性损失"""
        # 计算梯度变化
        grad_x = torch.abs(edge_features[:, :, :, 1:] - edge_features[:, :, :, :-1])
        grad_y = torch.abs(edge_features[:, :, 1:, :] - edge_features[:, :, :-1, :])
        
        # 总变差损失
        tv_loss = grad_x.mean() + grad_y.mean()
        return tv_loss
    
    def _compute_sparsity_loss(self, edge_features):
        """计算稀疏性损失"""
        # L1正则化鼓励稀疏性
        l1_loss = torch.abs(edge_features).mean()
        return l1_loss


class FourierCoefficientsLoss(nn.Module):
    """傅里叶系数损失函数"""
    
    def __init__(self, regularization_weight=0.01, smoothness_weight=0.1):
        super().__init__()
        self.regularization_weight = regularization_weight
        self.smoothness_weight = smoothness_weight
    
    def forward(self, fourier_coeffs_list):
        """
        计算傅里叶系数损失
        
        Args:
            fourier_coeffs_list: 傅里叶系数列表
            
        Returns:
            loss: 傅里叶系数损失
        """
        if not fourier_coeffs_list or len(fourier_coeffs_list) == 0:
            return torch.tensor(0.0, device='cuda' if torch.cuda.is_available() else 'cpu')
        
        total_loss = torch.tensor(0.0, device=fourier_coeffs_list[0].device)
        
        for coeffs in fourier_coeffs_list:
            if coeffs is None or coeffs.numel() == 0:
                continue
            
            # 1. 正则化损失：防止系数过大
            reg_loss = self._compute_regularization_loss(coeffs)
            
            # 2. 平滑性损失：鼓励系数平滑变化
            smooth_loss = self._compute_smoothness_loss(coeffs)
            
            total_loss += (self.regularization_weight * reg_loss + 
                          self.smoothness_weight * smooth_loss)
        
        return total_loss / max(len(fourier_coeffs_list), 1)
    
    def _compute_regularization_loss(self, coeffs):
        """计算正则化损失"""
        # L2正则化防止系数过大
        l2_loss = torch.norm(coeffs, p=2)
        return l2_loss
    
    def _compute_smoothness_loss(self, coeffs):
        """计算平滑性损失"""
        if coeffs.numel() <= 2:  # 常数项不计算平滑性
            return torch.tensor(0.0, device=coeffs.device)
        
        # 高阶系数应该逐渐衰减
        high_order_coeffs = coeffs[2:]  # 跳过常数项 a0, c0
        
        # 重构为 [a1, b1, c1, d1, a2, b2, c2, d2, ...]
        num_terms = len(high_order_coeffs) // 4
        if num_terms <= 1:
            return torch.tensor(0.0, device=coeffs.device)
        
        smoothness_loss = torch.tensor(0.0, device=coeffs.device)
        
        for k in range(1, num_terms):
            # 计算第k项和第k-1项的系数差异
            prev_coeffs = high_order_coeffs[(k-1)*4:k*4]
            curr_coeffs = high_order_coeffs[k*4:(k+1)*4]
            
            if len(curr_coeffs) == 4 and len(prev_coeffs) == 4:
                # 期望高阶系数逐渐衰减
                expected_decay = 1.0 / (k + 1)
                actual_magnitude = torch.norm(curr_coeffs)
                prev_magnitude = torch.norm(prev_coeffs)
                
                if prev_magnitude > 1e-6:
                    decay_ratio = actual_magnitude / prev_magnitude
                    smoothness_loss += torch.abs(decay_ratio - expected_decay)
        
        return smoothness_loss


class AdaptiveLossScheduler:
    """自适应损失权重调度器"""
    
    def __init__(self, initial_edge_weight=0.5, initial_fourier_weight=0.3):
        self.initial_edge_weight = initial_edge_weight
        self.initial_fourier_weight = initial_fourier_weight
        self.current_epoch = 0
        
    def update_weights(self, epoch, edge_loss_history, fourier_loss_history):
        """
        根据训练进度和损失历史自适应调整权重
        
        Args:
            epoch: 当前训练轮次
            edge_loss_history: 边缘损失历史
            fourier_loss_history: 傅里叶损失历史
            
        Returns:
            tuple: (edge_weight, fourier_weight)
        """
        self.current_epoch = epoch
        
        # 早期训练阶段减少边缘损失权重，让模型先学会基本检测
        if epoch < 10:
            edge_weight = self.initial_edge_weight * 0.3
            fourier_weight = self.initial_fourier_weight * 0.5
        elif epoch < 50:
            edge_weight = self.initial_edge_weight * 0.7
            fourier_weight = self.initial_fourier_weight * 0.8
        else:
            edge_weight = self.initial_edge_weight
            fourier_weight = self.initial_fourier_weight
        
        # 根据损失历史动态调整
        if len(edge_loss_history) > 5:
            recent_edge_trend = np.mean(edge_loss_history[-5:]) - np.mean(edge_loss_history[-10:-5])
            if recent_edge_trend > 0:  # 损失在增加，减少权重
                edge_weight *= 0.9
            elif recent_edge_trend < -0.01:  # 损失在快速减少，可以增加权重
                edge_weight *= 1.05
        
        if len(fourier_loss_history) > 5:
            recent_fourier_trend = np.mean(fourier_loss_history[-5:]) - np.mean(fourier_loss_history[-10:-5])
            if recent_fourier_trend > 0:
                fourier_weight *= 0.9
            elif recent_fourier_trend < -0.01:
                fourier_weight *= 1.05
        
        return edge_weight, fourier_weight


def create_enhanced_loss_function(model, **kwargs):
    """
    创建增强损失函数的工厂函数
    
    Args:
        model: YOLO模型
        **kwargs: 额外参数
        
    Returns:
        EdgeAwareDetectionLoss: 增强损失函数实例
    """
    return EdgeAwareDetectionLoss(model, **kwargs)
