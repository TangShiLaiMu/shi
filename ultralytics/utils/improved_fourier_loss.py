# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
改进的傅里叶检测损失函数
集成YOLOv5-FT的旋转不变性和频率自适应权重
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, List, Tuple, Optional

from ultralytics.utils.loss import v8DetectionLoss


class ImprovedFourierDetectionLoss(v8DetectionLoss):
    """
    改进的端到端傅里叶检测损失
    集成YOLOv5-FT的最佳实践：
    1. 旋转不变性损失 (loop_loss)
    2. 频率自适应权重 (cm权重)
    3. 优化的损失权重
    """
    
    def __init__(self, model, tal_topk=10, 
                 ft_coef_weight=0.01, ft_xy_weight=0.25,
                 rotation_loops=8, use_cm_weights=True,
                 ppe_optimization=False):
        """
        Args:
            model: 检测模型
            tal_topk: TAL算法topk
            ft_coef_weight: 傅里叶系数损失权重 (YOLOv5-FT推荐: 0.01)
            ft_xy_weight: 中心点损失权重 (YOLOv5-FT推荐: 0.25)
            rotation_loops: 旋转不变性循环次数 (0=禁用, 8=推荐)
            use_cm_weights: 是否使用频率自适应权重
            ppe_optimization: PPE检测优化
        """
        super().__init__(model, tal_topk)
        
        # 损失权重
        self.ft_coef_weight = ft_coef_weight
        self.ft_xy_weight = ft_xy_weight
        self.rotation_loops = rotation_loops
        self.use_cm_weights = use_cm_weights
        self.ppe_optimization = ppe_optimization
        
        # 从模型获取傅里叶参数
        self._init_fourier_params(model)
        
        # 初始化cm权重（频率自适应）
        if self.use_cm_weights and self.ft_coef > 0:
            # cm值从大到小：低频→高频
            # cm越小，权重越大（高频更重要）
            cm_values = {
                4: [1.0, 0.8, 0.6, 0.4],
                6: [1.0, 0.8, 0.6, 0.4, 0.3, 0.2],
                8: [1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1, 0.05],
                10: [1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01]
            }
            # 使用预定义的或生成的cm值
            if self.ft_coef in cm_values:
                self.cm = torch.tensor(cm_values[self.ft_coef])
            else:
                # 动态生成
                self.cm = torch.tensor([max(0.01, 1.0 - i*0.15) for i in range(self.ft_coef)])
            
            self.ec = 0.3  # 归一化偏置
            print(f"[ImprovedFourierLoss] 启用cm权重: {self.cm.tolist()}")
        else:
            self.cm = None
            self.ec = 0.01
        
        # 损失函数
        self.fourier_xy_loss = nn.SmoothL1Loss(reduction='mean')
        
        # PPE优化
        if self.ppe_optimization:
            self._init_ppe_config()
        
        print(f"[ImprovedFourierLoss] 配置:")
        print(f"  ft_coef: {self.ft_coef}")
        print(f"  ft_xy_weight: {self.ft_xy_weight}")
        print(f"  ft_coef_weight: {self.ft_coef_weight}")
        print(f"  rotation_loops: {self.rotation_loops}")
        print(f"  use_cm_weights: {self.use_cm_weights}")
    
    def _init_fourier_params(self, model):
        """从模型初始化傅里叶参数"""
        fourier_head = None
        if hasattr(model, 'model') and len(model.model) > 0:
            for module in model.model:
                if hasattr(module, 'ft_coef'):
                    fourier_head = module
                    break
        
        if fourier_head:
            self.ft_coef = getattr(fourier_head, 'ft_coef', 6)
            self.ft_length = getattr(fourier_head, 'ft_length', 2 + 4 * 6)
        else:
            self.ft_coef = 6
            self.ft_length = 2 + 4 * self.ft_coef
    
    def _init_ppe_config(self):
        """初始化PPE检测配置"""
        self.ppe_class_weights = {
            0: 1.2,  # helmet
            1: 1.0,  # vest
            2: 1.5,  # gloves
            3: 1.3,  # goggles
            4: 1.1,  # boots
        }
    
    def __call__(self, preds, batch):
        """计算损失"""
        device = batch['img'].device
        
        # 1. 标准检测损失
        detection_preds = preds[:3] if len(preds) > 3 else preds
        detection_loss, detection_items = super().__call__(detection_preds, batch)
        
        # 2. 傅里叶损失
        fourier_xy_loss = torch.tensor(0.0, device=device)
        fourier_coef_loss = torch.tensor(0.0, device=device)
        
        if len(preds) > 3 and 'fourier_targets' in batch:
            fourier_xy_loss, fourier_coef_loss = self._compute_fourier_loss(
                preds[3:], batch['fourier_targets'], batch
            )
        
        # 3. 合并损失
        total_loss = (detection_loss + 
                     self.ft_xy_weight * fourier_xy_loss + 
                     self.ft_coef_weight * fourier_coef_loss)
        
        # 4. 损失项
        fourier_items = torch.stack([fourier_xy_loss, fourier_coef_loss])
        loss_items = torch.cat([detection_items, fourier_items])
        
        return total_loss, loss_items
    
    def _compute_fourier_loss(self, fourier_preds, fourier_targets, batch):
        """
        计算傅里叶损失（带旋转不变性）
        """
        device = fourier_preds[0].device
        xy_loss = torch.tensor(0.0, device=device)
        coef_loss = torch.tensor(0.0, device=device)
        
        for i, ft_pred in enumerate(fourier_preds):
            if ft_pred is None:
                continue
            
            if i < len(fourier_targets):
                ft_target = fourier_targets[i]
                
                # 1. 中心点损失（不需要旋转不变性）
                xy_pred = ft_pred[..., :2]
                xy_target = ft_target[..., :2]
                xy_loss += self.fourier_xy_loss(xy_pred, xy_target)
                
                # 2. 傅里叶系数损失（使用旋转不变性 + cm权重）
                coef_pred = ft_pred[..., 2:]  # [bs, H, W, 4*ft_coef]
                coef_target = ft_target[..., 2:]
                
                # 展平
                shape = coef_pred.shape
                coef_pred_flat = coef_pred.reshape(-1, shape[-1])  # [N, 4*ft_coef]
                coef_target_flat = coef_target.reshape(-1, shape[-1])
                
                # 过滤无效目标（全零）
                valid_mask = (coef_target_flat.abs().sum(dim=-1) > 1e-6)
                if valid_mask.sum() > 0:
                    coef_pred_valid = coef_pred_flat[valid_mask]
                    coef_target_valid = coef_target_flat[valid_mask]
                    
                    # 应用旋转不变性
                    if self.rotation_loops > 0:
                        coef_target_rotated = self._loop_loss(
                            coef_target_valid,
                            coef_pred_valid,
                            self.rotation_loops
                        )
                    else:
                        coef_target_rotated = coef_target_valid
                    
                    # 计算损失（带cm权重）
                    if self.use_cm_weights and self.cm is not None:
                        coef_loss += self._weighted_coef_loss(
                            coef_pred_valid,
                            coef_target_rotated
                        )
                    else:
                        coef_loss += F.smooth_l1_loss(
                            coef_pred_valid,
                            coef_target_rotated,
                            reduction='mean'
                        )
        
        return xy_loss, coef_loss
    
    def _loop_loss(self, ft_target, ft_pred, n_loop):
        """
        旋转不变性损失（从YOLOv5-FT移植）
        
        Args:
            ft_target: GT系数 [N, 4*ft_coef]
            ft_pred: 预测系数 [N, 4*ft_coef]
            n_loop: 旋转次数（通常8次，每次45°）
        
        Returns:
            最优旋转的GT系数 [N, 4*ft_coef]
        """
        if n_loop == 0:
            return ft_target
        
        N = ft_target.shape[0]
        term = ft_target.shape[1] // 4
        
        # 解析为4组系数: [a, b, c, d] for each term
        coeffs = ft_target.view(N, term, 4)  # [N, term, 4]
        a_ft = coeffs[:, :, 0]  # [N, term]
        b_ft = coeffs[:, :, 1]
        c_ft = coeffs[:, :, 2]
        d_ft = coeffs[:, :, 3]
        
        # 存储所有旋转后的系数
        ft_coef_loop = torch.zeros(n_loop, N, 4*term, device=ft_target.device)
        
        # 对每个旋转角度
        for t in range(n_loop):
            angle = 2 * math.pi * t / n_loop  # 旋转角度
            
            for k in range(term):
                k_angle = (k + 1) * angle  # 第k项的旋转角度
                cos_k = math.cos(k_angle)
                sin_k = math.sin(k_angle)
                
                # 旋转变换公式
                # X(θ) = Σ[ak*cos(k(t+θ)) + bk*sin(k(t+θ))]
                # Y(θ) = Σ[ck*cos(k(t+θ)) + dk*sin(k(t+θ))]
                # 
                # 展开后:
                # ak' = cos(kθ)*ak + sin(kθ)*bk
                # bk' = -sin(kθ)*ak + cos(kθ)*bk
                # ck' = cos(kθ)*ck + sin(kθ)*dk
                # dk' = -sin(kθ)*ck + cos(kθ)*dk
                
                ft_coef_loop[t, :, 4*k + 0] = cos_k * a_ft[:, k] + sin_k * b_ft[:, k]
                ft_coef_loop[t, :, 4*k + 1] = -sin_k * a_ft[:, k] + cos_k * b_ft[:, k]
                ft_coef_loop[t, :, 4*k + 2] = cos_k * c_ft[:, k] + sin_k * d_ft[:, k]
                ft_coef_loop[t, :, 4*k + 3] = -sin_k * c_ft[:, k] + cos_k * d_ft[:, k]
        
        # 计算每个旋转的损失
        loss_nt = torch.abs(ft_coef_loop - ft_pred.unsqueeze(0))  # [n_loop, N, 4*term]
        
        # 应用cm权重归一化
        if self.cm is not None:
            cm_device = self.cm.to(ft_target.device)
            loss_nt = loss_nt.view(n_loop, N, term, 4)  # [n_loop, N, term, 4]
            # 除以(ec + cm[k])：cm越小，权重越大
            loss_nt = loss_nt / (self.ec + cm_device.view(1, 1, -1, 1))
            loss_nt = loss_nt.view(n_loop, N, 4*term)
        
        loss_nt = loss_nt.mean(-1)  # [n_loop, N]
        
        # 找到每个目标的最优旋转
        best_rotation = torch.argmin(loss_nt, dim=0)  # [N]
        
        # 提取最优旋转的GT系数
        ft_coef_min = ft_coef_loop[best_rotation, torch.arange(N)]  # [N, 4*term]
        
        return ft_coef_min
    
    def _weighted_coef_loss(self, coef_pred, coef_target):
        """
        带cm权重的系数损失
        
        对每个傅里叶项分别计算损失，并应用频率自适应权重
        """
        term = coef_pred.shape[1] // 4
        total_loss = 0
        
        cm_device = self.cm.to(coef_pred.device)
        
        for i in range(term):
            # 提取第i项的4个系数
            pred_segment = coef_pred[:, 4*i:4*(i+1)]  # [N, 4]
            target_segment = coef_target[:, 4*i:4*(i+1)]
            
            # 权重：1 / (ec + cm[i])
            # cm[i]越小，该频率越重要
            weight = 1.0 / (self.ec + cm_device[i])
            
            # 归一化后的损失
            segment_loss = F.smooth_l1_loss(
                pred_segment,
                target_segment * weight,
                reduction='mean'
            )
            
            total_loss += segment_loss
        
        return total_loss / term


# 快速创建函数
def create_improved_fourier_loss(model, **kwargs):
    """
    快速创建改进的傅里叶损失函数
    
    Args:
        model: 检测模型
        **kwargs: 其他参数
    
    Returns:
        ImprovedFourierDetectionLoss实例
    """
    default_config = {
        'ft_coef_weight': 0.01,
        'ft_xy_weight': 0.25,
        'rotation_loops': 8,
        'use_cm_weights': True,
        'ppe_optimization': False
    }
    default_config.update(kwargs)
    
    return ImprovedFourierDetectionLoss(model, **default_config)

