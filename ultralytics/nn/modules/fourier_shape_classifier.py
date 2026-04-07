# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
基于傅里叶级数的形状感知分类模块
学习每个类别的傅里叶形状特征，实现形状+外观的联合识别
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import Dict, List, Tuple, Optional

from ultralytics.nn.modules.network.global_state import global_state


class FourierShapePrototype(nn.Module):
    """
    傅里叶形状原型学习模块
    为每个物体类别学习典型的傅里叶系数模式（形状基因）
    """
    
    def __init__(self, nc: int, ft_coef: int = 8, embedding_dim: int = 128):
        """
        Args:
            nc: 类别数量
            ft_coef: 傅里叶系数项数
            embedding_dim: 形状嵌入维度
        """
        super().__init__()
        self.nc = nc
        self.ft_coef = ft_coef
        self.ft_length = 2 + 4 * ft_coef  # a0,c0 + 4*ft_coef
        self.embedding_dim = embedding_dim
        
        # 每个类别的傅里叶形状原型 - 可学习参数
        self.class_prototypes = nn.Parameter(
            torch.randn(nc, self.ft_length) * 0.01,  # [nc, ft_length]
            requires_grad=True
        )
        
        # 傅里叶系数编码器：将傅里叶系数编码为形状特征
        self.fourier_encoder = nn.Sequential(
            nn.Linear(self.ft_length, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, embedding_dim),
            nn.Tanh()  # 归一化到[-1,1]
        )
        
        # 形状相似度计算
        self.similarity_temperature = nn.Parameter(torch.tensor(10.0))  # 可学习温度参数
        
        # 类别原型编码器
        self.prototype_encoder = nn.Sequential(
            nn.Linear(self.ft_length, 256),
            nn.ReLU(),
            nn.Linear(256, embedding_dim),
            nn.Tanh()
        )
        
    def forward(self, fourier_coeffs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            fourier_coeffs: [B, N, ft_length] 批次中每个检测框的傅里叶系数
            
        Returns:
            shape_features: [B, N, embedding_dim] 形状特征向量
            class_similarities: [B, N, nc] 与每个类别原型的相似度
        """
        B, N = fourier_coeffs.shape[:2]
        
        # 1. 编码傅里叶系数为形状特征
        shape_features = self.fourier_encoder(fourier_coeffs)  # [B, N, embedding_dim]
        
        # 2. 编码类别原型
        class_embeddings = self.prototype_encoder(self.class_prototypes)  # [nc, embedding_dim]
        
        # 3. 计算与每个类别原型的相似度
        # shape_features: [B, N, embedding_dim]
        # class_embeddings: [nc, embedding_dim]
        shape_features_norm = F.normalize(shape_features, dim=-1)  # L2归一化
        class_embeddings_norm = F.normalize(class_embeddings, dim=-1)  # L2归一化
        
        # 余弦相似度计算
        similarities = torch.einsum('bne,ce->bnc', shape_features_norm, class_embeddings_norm)  # [B, N, nc]
        class_similarities = similarities * self.similarity_temperature  # 温度缩放
        
        return shape_features, class_similarities
    
    def get_class_prototype(self, class_id: int) -> torch.Tensor:
        """获取指定类别的形状原型"""
        return self.class_prototypes[class_id]
        
    def update_prototype(self, class_id: int, new_coeffs: torch.Tensor, momentum: float = 0.1):
        """使用指数移动平均更新类别原型"""
        with torch.no_grad():
            current_proto = self.class_prototypes[class_id]
            updated_proto = (1 - momentum) * current_proto + momentum * new_coeffs.mean(0)
            self.class_prototypes[class_id] = updated_proto


class RotationInvariantLoss(nn.Module):
    """
    旋转不变性损失 - 基于YOLOv5-ft的loop_loss思想
    通过多角度旋转寻找最佳匹配，实现旋转不变的形状学习
    """
    
    def __init__(self, n_loop: int = 8, ec: float = 0.3):
        super().__init__()
        self.n_loop = n_loop
        self.ec = ec
        
    def forward(self, pred_coeffs: torch.Tensor, target_coeffs: torch.Tensor, 
                cm: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算旋转不变的傅里叶系数损失
        
        Args:
            pred_coeffs: [N, ft_length] 预测的傅里叶系数
            target_coeffs: [N, ft_length] 目标傅里叶系数
            cm: [ft_coef] 每个系数项的权重
            
        Returns:
            loss: 旋转不变损失
        """
        if self.n_loop == 0:
            return F.smooth_l1_loss(pred_coeffs, target_coeffs)
            
        N = target_coeffs.shape[0]
        ft_length = target_coeffs.shape[1]
        ft_coef = (ft_length - 2) // 4
        device = target_coeffs.device
        
        # 分离系数 [a0, c0, a1,b1,c1,d1, a2,b2,c2,d2, ...]
        a0_gt, c0_gt = target_coeffs[:, 0], target_coeffs[:, 1]  # [N], [N]
        coeffs_gt = target_coeffs[:, 2:].view(N, ft_coef, 4)  # [N, ft_coef, 4] - [ak,bk,ck,dk]
        a_gt, b_gt, c_gt, d_gt = coeffs_gt.split(1, dim=2)  # 每个都是 [N, ft_coef, 1]
        a_gt, b_gt, c_gt, d_gt = [x.squeeze(2) for x in [a_gt, b_gt, c_gt, d_gt]]  # [N, ft_coef]
        
        # 生成旋转后的目标系数
        rotated_coeffs = torch.zeros(self.n_loop, N, ft_length, device=device)
        
        for t in range(self.n_loop):
            angle = 2 * math.pi * t / self.n_loop
            
            # 复制a0, c0
            rotated_coeffs[t, :, 0] = a0_gt
            rotated_coeffs[t, :, 1] = c0_gt
            
            # 旋转其他系数
            for k in range(ft_coef):
                k_angle = (k + 1) * angle
                cos_ka = math.cos(k_angle)
                sin_ka = math.sin(k_angle)
                
                # 旋转公式（来自YOLOv5-ft的loop_loss）
                rotated_coeffs[t, :, 2 + 4*k + 0] = cos_ka * a_gt[:, k] + sin_ka * b_gt[:, k]  # ak'
                rotated_coeffs[t, :, 2 + 4*k + 1] = -sin_ka * a_gt[:, k] + cos_ka * b_gt[:, k]  # bk'
                rotated_coeffs[t, :, 2 + 4*k + 2] = cos_ka * c_gt[:, k] + sin_ka * d_gt[:, k]  # ck'
                rotated_coeffs[t, :, 2 + 4*k + 3] = -sin_ka * c_gt[:, k] + cos_ka * d_gt[:, k]  # dk'
        
        # 计算与预测值的距离
        pred_expanded = pred_coeffs.unsqueeze(0).expand(self.n_loop, -1, -1)  # [n_loop, N, ft_length]
        loss_matrix = torch.abs(rotated_coeffs - pred_expanded)  # [n_loop, N, ft_length]
        
        # 应用权重（如果提供）
        if cm is not None:
            # 权重应用：a0,c0用权重1，其他系数用对应权重
            weights = torch.ones(ft_length, device=device)
            for k in range(ft_coef):
                weights[2 + 4*k:2 + 4*k + 4] = cm[k]
            loss_matrix = loss_matrix / (self.ec + weights.unsqueeze(0).unsqueeze(0))
        
        # 找到最小损失的旋转角度
        loss_per_rotation = loss_matrix.mean(dim=2)  # [n_loop, N]
        best_rotations = torch.argmin(loss_per_rotation, dim=0)  # [N]
        
        # 选择最佳旋转的损失
        best_losses = loss_matrix[best_rotations, torch.arange(N)].mean(dim=1)  # [N]
        
        return best_losses.mean()


class ShapeAwareClassifier(nn.Module):
    """
    形状感知分类器
    结合传统CNN特征和傅里叶形状特征进行分类
    """
    
    def __init__(self, nc: int, ft_coef: int = 8, feature_dim: int = 256, 
                 shape_weight: float = 0.3):
        """
        Args:
            nc: 类别数量
            ft_coef: 傅里叶系数项数
            feature_dim: CNN特征维度
            shape_weight: 形状特征的权重
        """
        super().__init__()
        self.nc = nc
        self.shape_weight = shape_weight
        
        # 傅里叶形状原型学习器
        self.shape_prototype = FourierShapePrototype(nc, ft_coef, embedding_dim=128)
        
        # CNN特征分类器
        self.cnn_classifier = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, nc)
        )
        
        # 融合分类器
        self.fusion_classifier = nn.Sequential(
            nn.Linear(128 + feature_dim, 512),  # 形状特征128 + CNN特征
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, nc)
        )
        
    def forward(self, cnn_features: torch.Tensor, fourier_coeffs: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            cnn_features: [B, N, feature_dim] CNN提取的特征
            fourier_coeffs: [B, N, ft_length] 傅里叶系数
            
        Returns:
            Dict包含:
                - 'cnn_logits': [B, N, nc] 纯CNN分类结果
                - 'shape_logits': [B, N, nc] 纯形状分类结果  
                - 'fused_logits': [B, N, nc] 融合分类结果
                - 'shape_features': [B, N, 128] 形状特征
        """
        B, N = cnn_features.shape[:2]
        
        # 1. CNN分类
        cnn_logits = self.cnn_classifier(cnn_features)  # [B, N, nc]
        
        # 2. 形状分类
        shape_features, shape_logits = self.shape_prototype(fourier_coeffs)  # [B, N, 128], [B, N, nc]
        
        # 3. 特征融合分类
        fused_features = torch.cat([cnn_features, shape_features], dim=-1)  # [B, N, feature_dim+128]
        fused_logits = self.fusion_classifier(fused_features)  # [B, N, nc]
        
        return {
            'cnn_logits': cnn_logits,
            'shape_logits': shape_logits,
            'fused_logits': fused_logits,
            'shape_features': shape_features
        }


# 工具函数：从全局状态获取傅里叶系数
def get_fourier_coeffs_from_global_state() -> Optional[torch.Tensor]:
    """从全局状态获取傅里叶系数"""
    return global_state.get_feature('fourier_coeffs')

def set_fourier_coeffs_to_global_state(coeffs: torch.Tensor):
    """将傅里叶系数存储到全局状态"""
    global_state.store_feature('fourier_coeffs', coeffs)
