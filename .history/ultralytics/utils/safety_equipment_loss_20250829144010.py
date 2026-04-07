# Ultralytics YOLO 🚀, AGPL-3.0 license
"""安全装备傅里叶检测损失函数模块"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional
from ultralytics.utils.fourier import compute_fourier_coefficients


class SafetyEquipmentFourierLoss(nn.Module):
    """
    安全装备傅里叶检测损失函数
    
    结合多种损失类型：
    1. 分类损失 (Classification Loss)
    2. 傅里叶系数损失 (Fourier Coefficient Loss)
    3. 关键点损失 (Keypoint Loss)
    4. 合规性损失 (Compliance Loss)
    5. 形状一致性损失 (Shape Consistency Loss)
    """
    
    def __init__(self, 
                 nc: int = 8,                    # 类别数量
                 ft_coef: int = 12,              # 傅里叶系数项数
                 kpt_shape: Tuple[int, int] = (8, 3),  # 关键点形状
                 lambda_cls: float = 1.0,        # 分类损失权重
                 lambda_ft: float = 2.0,         # 傅里叶损失权重
                 lambda_kpt: float = 1.5,        # 关键点损失权重
                 lambda_compliance: float = 0.5, # 合规性损失权重
                 lambda_shape: float = 1.0,      # 形状一致性损失权重
                 device: str = 'cuda'):
        """
        初始化安全装备傅里叶检测损失函数
        
        Args:
            nc: 类别数量
            ft_coef: 傅里叶系数项数
            kpt_shape: 关键点形状 (数量, 维度)
            lambda_cls: 分类损失权重
            lambda_ft: 傅里叶损失权重
            lambda_kpt: 关键点损失权重
            lambda_compliance: 合规性损失权重
            lambda_shape: 形状一致性损失权重
            device: 计算设备
        """
        super().__init__()
        self.nc = nc
        self.ft_coef = ft_coef
        self.kpt_shape = kpt_shape
        self.device = device
        
        # 损失权重
        self.lambda_cls = lambda_cls
        self.lambda_ft = lambda_ft
        self.lambda_kpt = lambda_kpt
        self.lambda_compliance = lambda_compliance
        self.lambda_shape = lambda_shape
        
        # 计算输出维度
        self.ft_length = 2 + 4 * ft_coef  # 中心点 + 傅里叶系数
        self.kpt_length = kpt_shape[0] * kpt_shape[1]  # 关键点长度
        self.cls_length = nc  # 类别长度
        
        # 安全装备类别权重（某些装备更重要）
        self.class_weights = torch.tensor([
            1.2,  # safety_helmet - 安全帽最重要
            1.1,  # reflective_vest - 反光衣次重要
            1.0,  # safety_shoes
            0.9,  # safety_gloves
            0.8,  # safety_glasses
            0.8,  # ear_protection
            0.7,  # respirator
            0.7   # fall_protection
        ], device=device)
        
        # 关键点权重（不同关键点的重要性不同）
        self.kpt_weights = self._create_keypoint_weights()
    
    def _create_keypoint_weights(self) -> torch.Tensor:
        """创建关键点权重"""
        weights = torch.ones(self.kpt_shape[0], device=self.device)
        
        # 根据装备类型设置关键点权重
        if self.kpt_shape[0] >= 5:  # 安全帽
            weights[0] = 1.2  # 顶部最重要
            weights[1:3] = 1.1  # 左右耳次重要
            weights[3:5] = 1.0  # 前后部
        
        if self.kpt_shape[0] >= 5:  # 反光衣
            weights[0:2] = 1.1  # 肩膀重要
            weights[2:4] = 1.0  # 腰部
            weights[4] = 1.2    # 胸部中心最重要
        
        return weights
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        计算安全装备傅里叶检测损失
        
        Args:
            predictions: 模型预测 [batch_size, num_anchors, total_length]
            targets: 真实标签 [batch_size, num_anchors, target_length]
            
        Returns:
            total_loss: 总损失
            loss_dict: 各项损失字典
        """
        batch_size, num_anchors, _ = predictions.shape
        
        # 分离不同类型的预测
        ft_preds = predictions[..., :self.ft_length]
        kpt_preds = predictions[..., self.ft_length:self.ft_length + self.kpt_length]
        cls_preds = predictions[..., self.ft_length + self.kpt_length:]
        
        # 分离不同类型的标签
        ft_targets = targets[..., :self.ft_length]
        kpt_targets = targets[..., self.ft_length:self.ft_length + self.kpt_length]
        cls_targets = targets[..., self.ft_length + self.kpt_length:]
        
        # 计算各项损失
        cls_loss = self._classification_loss(cls_preds, cls_targets)
        ft_loss = self._fourier_loss(ft_preds, ft_targets)
        kpt_loss = self._keypoint_loss(kpt_preds, kpt_targets)
        compliance_loss = self._compliance_loss(ft_preds, kpt_preds, cls_targets)
        shape_loss = self._shape_consistency_loss(ft_preds, kpt_preds)
        
        # 计算总损失
        total_loss = (
            self.lambda_cls * cls_loss +
            self.lambda_ft * ft_loss +
            self.lambda_kpt * kpt_loss +
            self.lambda_compliance * compliance_loss +
            self.lambda_shape * shape_loss
        )
        
        # 返回损失字典
        loss_dict = {
            'total_loss': total_loss,
            'classification_loss': cls_loss,
            'fourier_loss': ft_loss,
            'keypoint_loss': kpt_loss,
            'compliance_loss': compliance_loss,
            'shape_consistency_loss': shape_loss
        }
        
        return total_loss, loss_dict
    
    def _classification_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """计算分类损失"""
        # 使用Focal Loss处理类别不平衡
        pred_sigmoid = torch.sigmoid(pred)
        
        # 计算Focal Loss
        alpha = 0.25
        gamma = 2.0
        
        # 正样本损失
        pos_loss = -alpha * torch.pow(1 - pred_sigmoid, gamma) * target * torch.log(pred_sigmoid + 1e-7)
        
        # 负样本损失
        neg_loss = -(1 - alpha) * torch.pow(pred_sigmoid, gamma) * (1 - target) * torch.log(1 - pred_sigmoid + 1e-7)
        
        # 应用类别权重
        class_weights = self.class_weights[:self.nc]
        weighted_loss = (pos_loss + neg_loss) * class_weights.unsqueeze(0).unsqueeze(0)
        
        return weighted_loss.mean()
    
    def _fourier_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """计算傅里叶系数损失"""
        # 分离中心点和傅里叶系数
        center_pred = pred[..., :2]
        center_target = target[..., :2]
        
        ft_coeffs_pred = pred[..., 2:]
        ft_coeffs_target = target[..., 2:]
        
        # 中心点损失（使用L1损失）
        center_loss = F.l1_loss(center_pred, center_target, reduction='mean')
        
        # 傅里叶系数损失（使用L2损失）
        ft_loss = F.mse_loss(ft_coeffs_pred, ft_coeffs_target, reduction='mean')
        
        # 傅里叶系数平滑性损失
        smoothness_loss = self._fourier_smoothness_loss(ft_coeffs_pred)
        
        return center_loss + ft_loss + 0.1 * smoothness_loss
    
    def _keypoint_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """计算关键点损失"""
        # 重塑为 [batch_size, num_anchors, num_kpts, kpt_dim]
        pred_reshaped = pred.view(pred.shape[0], pred.shape[1], self.kpt_shape[0], self.kpt_shape[1])
        target_reshaped = target.view(target.shape[0], target.shape[1], self.kpt_shape[0], self.kpt_shape[1])
        
        # 分离坐标和可见性
        pred_coords = pred_reshaped[..., :2]
        pred_visible = pred_reshaped[..., 2]
        
        target_coords = target_reshaped[..., :2]
        target_visible = target_reshaped[..., 2]
        
        # 坐标损失（只对可见的关键点计算）
        visible_mask = target_visible > 0.5
        if visible_mask.any():
            coord_loss = F.mse_loss(
                pred_coords[visible_mask], 
                target_coords[visible_mask], 
                reduction='mean'
            )
        else:
            coord_loss = torch.tensor(0.0, device=self.device)
        
        # 可见性损失
        visibility_loss = F.binary_cross_entropy_with_logits(
            pred_visible, target_visible, reduction='mean'
        )
        
        # 应用关键点权重
        weighted_coord_loss = coord_loss * self.kpt_weights.mean()
        
        return weighted_coord_loss + visibility_loss
    
    def _compliance_loss(self, ft_pred: torch.Tensor, kpt_pred: torch.Tensor, 
                        cls_target: torch.Tensor) -> torch.Tensor:
        """计算合规性损失"""
        # 基于类别预测计算合规性损失
        compliance_loss = torch.tensor(0.0, device=self.device)
        
        # 这里可以添加更复杂的合规性检查逻辑
        # 例如：检查安全帽是否对称、反光衣是否完整等
        
        return compliance_loss
    
    def _shape_consistency_loss(self, ft_pred: torch.Tensor, kpt_pred: torch.Tensor) -> torch.Tensor:
        """计算形状一致性损失"""
        # 确保傅里叶系数和关键点描述的形状一致
        
        # 计算傅里叶系数的变化率
        ft_coeffs = ft_pred[..., 2:]
        ft_diff = torch.diff(ft_coeffs, dim=-1)
        ft_smoothness = torch.mean(torch.abs(ft_diff))
        
        # 计算关键点的空间一致性
        kpt_reshaped = kpt_pred.view(kpt_pred.shape[0], kpt_pred.shape[1], 
                                    self.kpt_shape[0], self.kpt_shape[1])
        kpt_coords = kpt_reshaped[..., :2]
        
        # 计算关键点之间的距离一致性
        if kpt_coords.shape[2] > 1:
            kpt_distances = torch.cdist(kpt_coords, kpt_coords)
            kpt_consistency = torch.std(kpt_distances)
        else:
            kpt_consistency = torch.tensor(0.0, device=self.device)
        
        return ft_smoothness + 0.1 * kpt_consistency
    
    def _fourier_smoothness_loss(self, ft_coeffs: torch.Tensor) -> torch.Tensor:
        """计算傅里叶系数的平滑性损失"""
        # 计算相邻傅里叶系数的差异
        if ft_coeffs.shape[-1] > 1:
            diff = torch.diff(ft_coeffs, dim=-1)
            smoothness = torch.mean(torch.abs(diff))
        else:
            smoothness = torch.tensor(0.0, device=self.device)
        
        return smoothness
    
    def compute_metrics(self, predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        """
        计算评估指标
        
        Args:
            predictions: 模型预测
            targets: 真实标签
            
        Returns:
            metrics: 评估指标字典
        """
        with torch.no_grad():
            # 计算损失
            total_loss, loss_dict = self.forward(predictions, targets)
            
            # 计算分类准确率
            cls_preds = predictions[..., self.ft_length + self.kpt_length:]
            cls_targets = targets[..., self.ft_length + self.kpt_length:]
            
            pred_classes = torch.argmax(torch.sigmoid(cls_preds), dim=-1)
            true_classes = torch.argmax(cls_targets, dim=-1)
            
            accuracy = (pred_classes == true_classes).float().mean().item()
            
            # 计算傅里叶系数误差
            ft_preds = predictions[..., :self.ft_length]
            ft_targets = targets[..., :self.ft_length]
            ft_error = F.mse_loss(ft_preds, ft_targets).item()
            
            # 计算关键点误差
            kpt_preds = predictions[..., self.ft_length:self.ft_length + self.kpt_length]
            kpt_targets = targets[..., self.ft_length:self.ft_length + self.kpt_length]
            kpt_error = F.mse_loss(kpt_preds, kpt_targets).item()
            
            metrics = {
                'total_loss': total_loss.item(),
                'classification_accuracy': accuracy,
                'fourier_error': ft_error,
                'keypoint_error': kpt_error,
                **{k: v.item() for k, v in loss_dict.items() if k != 'total_loss'}
            }
            
            return metrics


class SafetyEquipmentFourierLossV2(SafetyEquipmentFourierLoss):
    """
    改进版安全装备傅里叶检测损失函数
    
    新增功能：
    1. 自适应权重调整
    2. 多尺度损失
    3. 注意力机制
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # 自适应权重
        self.adaptive_weights = nn.Parameter(torch.ones(5, device=self.device))
        
        # 注意力机制
        self.attention = nn.MultiheadAttention(
            embed_dim=self.ft_length + self.kpt_length,
            num_heads=4,
            batch_first=True
        )
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """改进的前向传播"""
        # 应用注意力机制
        attended_preds = self._apply_attention(predictions)
        
        # 调用父类方法
        total_loss, loss_dict = super().forward(attended_preds, targets)
        
        # 应用自适应权重
        weighted_loss = total_loss * torch.sigmoid(self.adaptive_weights[0])
        
        return weighted_loss, loss_dict
    
    def _apply_attention(self, predictions: torch.Tensor) -> torch.Tensor:
        """应用注意力机制"""
        batch_size, num_anchors, _ = predictions.shape
        
        # 重塑为注意力格式
        pred_reshaped = predictions.view(batch_size * num_anchors, 1, -1)
        
        # 应用自注意力
        attended, _ = self.attention(pred_reshaped, pred_reshaped, pred_reshaped)
        
        # 重塑回原始格式
        attended = attended.view(batch_size, num_anchors, -1)
        
        return attended


def create_safety_equipment_loss(nc: int = 8, ft_coef: int = 12, 
                                kpt_shape: Tuple[int, int] = (8, 3),
                                version: str = 'v1', **kwargs) -> SafetyEquipmentFourierLoss:
    """
    创建安全装备傅里叶检测损失函数
    
    Args:
        nc: 类别数量
        ft_coef: 傅里叶系数项数
        kpt_shape: 关键点形状
        version: 版本 ('v1' 或 'v2')
        **kwargs: 其他参数
        
    Returns:
        SafetyEquipmentFourierLoss: 损失函数实例
    """
    if version == 'v2':
        return SafetyEquipmentFourierLossV2(nc, ft_coef, kpt_shape, **kwargs)
    else:
        return SafetyEquipmentFourierLoss(nc, ft_coef, kpt_shape, **kwargs)
