#!/usr/bin/env python3
"""
遮挡鲁棒性模块
利用低阶傅里叶级数实现抗遮挡的PPE检测
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import math


class OcclusionRobustLoss(nn.Module):
    """
    遮挡鲁棒性损失函数
    利用低阶傅里叶级数的全局形状特征来处理遮挡情况
    """
    
    def __init__(self, ft_coef: int = 2, shape_prior_weight: float = 0.6, 
                 completion_weight: float = 0.4, rotation_loops: int = 6):
        """
        初始化遮挡鲁棒性损失
        
        Args:
            ft_coef: 傅里叶级数项数（推荐2-3项）
            shape_prior_weight: 形状先验权重
            completion_weight: 形状补全权重  
            rotation_loops: 旋转不变性循环数
        """
        super().__init__()
        self.ft_coef = ft_coef
        self.shape_prior_weight = shape_prior_weight
        self.completion_weight = completion_weight
        self.rotation_loops = rotation_loops
        
        # 形状先验存储 - 每个类别的标准形状
        self.shape_priors = nn.ParameterDict()
        self._initialize_shape_priors()
        
        # 损失函数
        self.mse_loss = nn.MSELoss(reduction='none')
        self.smooth_l1 = nn.SmoothL1Loss(reduction='none')
        
    def _initialize_shape_priors(self):
        """初始化PPE形状先验"""
        # PPE类别: [safety_helmet, safety_vest, gloves, goggles, protective_clothing]
        
        # 安全帽：近似圆形
        helmet_prior = torch.tensor([
            0.0, 0.0,  # 质心偏移 (a0, c0)
            1.0, 0.0, 1.0, 0.0,  # 基本圆形 (a1, b1, c1, d1)
        ], dtype=torch.float32)
        
        # 安全背心：矩形
        vest_prior = torch.tensor([
            0.0, 0.0,  # 质心偏移
            1.2, 0.0, 0.8, 0.0,  # 矩形形状 (宽>高)
        ], dtype=torch.float32)
        
        # 手套：椭圆形+变形
        gloves_prior = torch.tensor([
            0.0, 0.0,  # 质心偏移
            0.8, 0.0, 1.2, 0.0,  # 椭圆形状
        ], dtype=torch.float32)
        
        # 护目镜：椭圆形
        goggles_prior = torch.tensor([
            0.0, 0.0,  # 质心偏移
            1.5, 0.0, 0.6, 0.0,  # 横向椭圆
        ], dtype=torch.float32)
        
        # 防护服：人体轮廓近似
        clothing_prior = torch.tensor([
            0.0, 0.0,  # 质心偏移
            0.9, 0.0, 1.4, 0.0,  # 纵向椭圆
        ], dtype=torch.float32)
        
        # 注册为可学习参数
        self.shape_priors['helmet'] = nn.Parameter(helmet_prior)
        self.shape_priors['vest'] = nn.Parameter(vest_prior) 
        self.shape_priors['gloves'] = nn.Parameter(gloves_prior)
        self.shape_priors['goggles'] = nn.Parameter(goggles_prior)
        self.shape_priors['clothing'] = nn.Parameter(clothing_prior)
    
    def compute_shape_prior_loss(self, pred_coeffs: torch.Tensor, 
                                class_labels: torch.Tensor) -> torch.Tensor:
        """
        计算形状先验损失
        
        Args:
            pred_coeffs: 预测的傅里叶系数 [N, 2+4*ft_coef]
            class_labels: 类别标签 [N]
        
        Returns:
            shape_prior_loss: 形状先验损失
        """
        device = pred_coeffs.device
        class_names = ['helmet', 'vest', 'gloves', 'goggles', 'clothing']
        
        total_loss = 0.0
        valid_samples = 0
        
        for i, class_label in enumerate(class_labels):
            if class_label < len(class_names):
                class_name = class_names[int(class_label)]
                if class_name in self.shape_priors:
                    prior_shape = self.shape_priors[class_name].to(device)
                    pred_shape = pred_coeffs[i]
                    
                    # 只对低阶项计算先验损失（全局形状）
                    n_low_order = 2 + 4 * min(self.ft_coef, 2)  # 最多用前2项
                    loss = self.smooth_l1(
                        pred_shape[:n_low_order], 
                        prior_shape[:n_low_order]
                    ).mean()
                    
                    total_loss += loss
                    valid_samples += 1
        
        return total_loss / max(valid_samples, 1)
    
    def compute_shape_completion_loss(self, pred_coeffs: torch.Tensor,
                                    gt_coeffs: torch.Tensor,
                                    occlusion_mask: torch.Tensor) -> torch.Tensor:
        """
        计算形状补全损失 - 专门针对遮挡区域
        
        Args:
            pred_coeffs: 预测的傅里叶系数 [N, 2+4*ft_coef]
            gt_coeffs: 真实的傅里叶系数 [N, 2+4*ft_coef]  
            occlusion_mask: 遮挡掩码 [N] (1=有遮挡, 0=无遮挡)
        
        Returns:
            completion_loss: 形状补全损失
        """
        if occlusion_mask.sum() == 0:
            return torch.tensor(0.0, device=pred_coeffs.device)
        
        # 只对有遮挡的样本计算补全损失
        occluded_pred = pred_coeffs[occlusion_mask.bool()]
        occluded_gt = gt_coeffs[occlusion_mask.bool()]
        
        # 重点关注低阶项的准确性（全局形状）
        low_order_weight = torch.ones_like(occluded_pred)
        
        # 质心权重最高
        low_order_weight[:, :2] = 2.0
        # 第1项傅里叶系数权重较高  
        low_order_weight[:, 2:6] = 1.5
        # 高阶项权重较低
        if occluded_pred.shape[1] > 6:
            low_order_weight[:, 6:] = 0.5
        
        # 加权L1损失
        completion_loss = (low_order_weight * self.smooth_l1(
            occluded_pred, occluded_gt
        )).mean()
        
        return completion_loss
    
    def rotation_invariant_loss(self, pred_coeffs: torch.Tensor,
                               gt_coeffs: torch.Tensor) -> torch.Tensor:
        """
        旋转不变损失 - 专门用于低阶傅里叶系数
        
        Args:
            pred_coeffs: 预测系数 [N, 2+4*ft_coef]
            gt_coeffs: 真实系数 [N, 2+4*ft_coef]
        
        Returns:
            rotation_loss: 旋转不变损失
        """
        N = pred_coeffs.shape[0]
        device = pred_coeffs.device
        
        if self.rotation_loops == 0:
            return self.smooth_l1(pred_coeffs, gt_coeffs).mean()
        
        # 提取傅里叶系数（去除质心）
        pred_ft = pred_coeffs[:, 2:]  # [N, 4*ft_coef]
        gt_ft = gt_coeffs[:, 2:]
        
        # 分离a,b,c,d系数
        pred_ft_reshaped = pred_ft.view(N, self.ft_coef, 4)  # [N, ft_coef, 4]
        gt_ft_reshaped = gt_ft.view(N, self.ft_coef, 4)
        
        min_losses = []
        
        for i in range(N):
            sample_losses = []
            
            for t in range(self.rotation_loops):
                angle = 2 * math.pi * t / self.rotation_loops
                
                # 旋转变换
                rotated_coeffs = torch.zeros_like(pred_ft_reshaped[i])
                
                for k in range(self.ft_coef):
                    k_angle = (k + 1) * angle
                    cos_ka = math.cos(k_angle)
                    sin_ka = math.sin(k_angle)
                    
                    # 旋转公式
                    a_k, b_k, c_k, d_k = gt_ft_reshaped[i, k]
                    
                    rotated_coeffs[k, 0] = cos_ka * a_k + sin_ka * b_k
                    rotated_coeffs[k, 1] = -sin_ka * a_k + cos_ka * b_k
                    rotated_coeffs[k, 2] = cos_ka * c_k + sin_ka * d_k  
                    rotated_coeffs[k, 3] = -sin_ka * c_k + cos_ka * d_k
                
                # 计算损失
                loss = self.smooth_l1(
                    pred_ft_reshaped[i].flatten(),
                    rotated_coeffs.flatten()
                ).mean()
                
                sample_losses.append(loss)
            
            min_losses.append(min(sample_losses))
        
        return torch.stack(min_losses).mean()
    
    def forward(self, pred_coeffs: torch.Tensor, gt_coeffs: torch.Tensor,
                class_labels: torch.Tensor, occlusion_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        前向传播计算遮挡鲁棒性损失
        
        Args:
            pred_coeffs: 预测的傅里叶系数 [N, 2+4*ft_coef]
            gt_coeffs: 真实的傅里叶系数 [N, 2+4*ft_coef]
            class_labels: 类别标签 [N]
            occlusion_mask: 遮挡掩码 [N] (可选)
        
        Returns:
            losses: 包含各项损失的字典
        """
        # 1. 形状先验损失
        shape_prior_loss = self.compute_shape_prior_loss(pred_coeffs, class_labels)
        
        # 2. 旋转不变损失
        rotation_loss = self.rotation_invariant_loss(pred_coeffs, gt_coeffs)
        
        # 3. 形状补全损失（如果提供遮挡掩码）
        completion_loss = torch.tensor(0.0, device=pred_coeffs.device)
        if occlusion_mask is not None:
            completion_loss = self.compute_shape_completion_loss(
                pred_coeffs, gt_coeffs, occlusion_mask
            )
        
        # 总损失
        total_loss = (
            self.shape_prior_weight * shape_prior_loss +
            rotation_loss +
            self.completion_weight * completion_loss
        )
        
        return {
            'total_loss': total_loss,
            'shape_prior_loss': shape_prior_loss,
            'rotation_loss': rotation_loss, 
            'completion_loss': completion_loss
        }


class ShapeCompletor(nn.Module):
    """
    形状补全模块
    利用低阶傅里叶级数进行被遮挡部分的形状推断
    """
    
    def __init__(self, ft_coef: int = 2, hidden_dim: int = 256):
        super().__init__()
        self.ft_coef = ft_coef
        self.coef_dim = 2 + 4 * ft_coef
        
        # 形状补全网络
        self.completion_net = nn.Sequential(
            nn.Linear(self.coef_dim + 5, hidden_dim),  # +5 for class embedding
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True), 
            nn.Linear(hidden_dim // 2, self.coef_dim),
            nn.Tanh()  # 限制输出范围
        )
        
    def forward(self, partial_coeffs: torch.Tensor, class_labels: torch.Tensor,
                confidence_mask: torch.Tensor) -> torch.Tensor:
        """
        形状补全前向传播
        
        Args:
            partial_coeffs: 部分观测的傅里叶系数 [N, coef_dim]
            class_labels: 类别标签 [N]
            confidence_mask: 置信度掩码 [N, coef_dim] (1=可信, 0=需要补全)
        
        Returns:
            completed_coeffs: 补全后的傅里叶系数 [N, coef_dim]
        """
        N = partial_coeffs.shape[0]
        device = partial_coeffs.device
        
        # 类别嵌入
        class_embedding = F.one_hot(class_labels.long(), 5).float()  # 5个PPE类别
        
        # 拼接输入
        input_features = torch.cat([partial_coeffs, class_embedding], dim=1)
        
        # 形状补全
        completion_delta = self.completion_net(input_features)
        
        # 加权融合：可信部分保持不变，不可信部分使用补全结果
        completed_coeffs = (confidence_mask * partial_coeffs + 
                           (1 - confidence_mask) * (partial_coeffs + completion_delta))
        
        return completed_coeffs


def create_occlusion_masks(bboxes: torch.Tensor, occlusion_ratio: float = 0.3) -> torch.Tensor:
    """
    【已废弃】创建模拟遮挡掩码用于训练
    
    注意：此函数会人工创建遮挡，不建议在实际训练中使用。
    建议只使用真实的遮挡标注数据。
    
    Args:
        bboxes: 边界框 [N, 4] (x1, y1, x2, y2)
        occlusion_ratio: 遮挡比例
    
    Returns:
        occlusion_mask: 遮挡掩码 [N] (1=有遮挡, 0=无遮挡)
    """
    import warnings
    warnings.warn(
        "create_occlusion_masks() 已废弃：人工创建遮挡掩码可能干扰正常训练。"
        "建议使用真实的遮挡标注数据。", 
        DeprecationWarning, 
        stacklevel=2
    )
    
    N = bboxes.shape[0]
    
    # 返回全零掩码（无遮挡），避免人工创建遮挡
    occlusion_mask = torch.zeros(N)
    
    return occlusion_mask.float()


if __name__ == "__main__":
    # 测试代码
    print("🧪 测试遮挡鲁棒性模块...")
    
    # 创建测试数据
    batch_size = 4
    ft_coef = 2
    coef_dim = 2 + 4 * ft_coef
    
    pred_coeffs = torch.randn(batch_size, coef_dim)
    gt_coeffs = torch.randn(batch_size, coef_dim)
    class_labels = torch.randint(0, 5, (batch_size,))
    occlusion_mask = torch.rand(batch_size) > 0.5
    
    # 测试遮挡鲁棒性损失
    occlusion_loss = OcclusionRobustLoss(ft_coef=ft_coef)
    losses = occlusion_loss(pred_coeffs, gt_coeffs, class_labels, occlusion_mask)
    
    print("✅ 遮挡鲁棒性损失测试通过!")
    print(f"   总损失: {losses['total_loss']:.4f}")
    print(f"   形状先验损失: {losses['shape_prior_loss']:.4f}")
    print(f"   旋转不变损失: {losses['rotation_loss']:.4f}")
    print(f"   形状补全损失: {losses['completion_loss']:.4f}")
    
    # 测试形状补全
    shape_completor = ShapeCompletor(ft_coef=ft_coef)
    confidence_mask = torch.rand(batch_size, coef_dim) > 0.3
    completed = shape_completor(pred_coeffs, class_labels, confidence_mask)
    
    print("✅ 形状补全模块测试通过!")
    print(f"   补全前形状: {pred_coeffs.shape}")
    print(f"   补全后形状: {completed.shape}")
