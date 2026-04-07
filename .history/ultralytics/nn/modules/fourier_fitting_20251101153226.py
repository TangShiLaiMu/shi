# Ultralytics YOLO 🚀, AGPL-3.0 license
"""傅里叶级数拟合层模块 - 独立的傅里叶系数预测层"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Tuple, Union, Optional

from .conv import Conv
from .adaptive_fourier import AdaptiveFourierSelector, AdaptiveFourierProcessor, AdaptiveFourierConfig
from ...utils.feature_visualizer import FeatureVisualizationMixin, visualize_feature_map

class FourierFittingLayer(nn.Module, FeatureVisualizationMixin):
    """
    独立的傅里叶级数拟合层
    专门处理傅里叶系数预测，与边缘感知特征分离
    """
    
    def __init__(self, ft_coef=8, lamda=1.2, d0=0.22, ec=0.3, ch=(), 
                 enable_adaptive_fourier=False, adaptive_config=None,
                 feature_dim=128):
        """
        初始化傅里叶级数拟合层
        
        Args:
            ft_coef (int): 傅里叶系数组数，每组包含4个值
            lamda (float): 形状/频域约束超参数
            d0 (float): 与lamda配套的超参数  
            ec (float): 系数缩放因子
            ch (tuple): 输入特征图通道列表
            enable_adaptive_fourier (bool): 是否启用自适应傅里叶级数
            adaptive_config (dict): 自适应傅里叶配置
            feature_dim (int): 特征维度
        """
        super().__init__()
        FeatureVisualizationMixin.__init__(self)
        self._set_viz_module_name("fourier_fitting")
        
        self.ft_coef = ft_coef
        self.lamda = lamda
        self.d0 = d0
        self.ec = ec
        self.nl = len(ch)
        self.ch = ch
        self.feature_dim = feature_dim
        self.enable_adaptive_fourier = enable_adaptive_fourier
        
        # 傅里叶系数长度：中心偏移2 + 系数4*ft_coef
        self.ft_length = 2 + 4 * ft_coef
        
        # 自适应傅里叶配置
        if enable_adaptive_fourier:
            if adaptive_config is None:
                self.adaptive_config = AdaptiveFourierConfig.get_general_config()
                self.adaptive_config['max_ft_coef'] = ft_coef
            else:
                self.adaptive_config = adaptive_config
                
            self.selector = AdaptiveFourierSelector(**self.adaptive_config)
            self.adaptive_processor = AdaptiveFourierProcessor(
                max_ft_coef=ft_coef,
                feature_dim=feature_dim
            )
        else:
            self.selector = None
            self.adaptive_processor = None
        
        # 构建傅里叶系数预测分支
        self.fourier_predictors = nn.ModuleList()
        
        for i in range(self.nl):
            # 每个尺度的傅里叶预测器
            hidden_dim = max(64, ch[i] // 4, feature_dim // 2)
            
            self.fourier_predictors.append(nn.Sequential(
                # 输入处理
                Conv(ch[i], hidden_dim, 3),
                Conv(hidden_dim, hidden_dim // 2, 3),
                
                # 傅里叶特征提取
                Conv(hidden_dim // 2, feature_dim, 1),
                nn.GroupNorm(8, feature_dim),
                nn.SiLU(inplace=True),
                
                # 系数预测
                Conv(feature_dim, feature_dim // 2, 3),
                nn.Conv2d(feature_dim // 2, self.ft_length, 1)
            ))
        
        # 系数缩放向量（用于后处理）
        self.cm = None
        
    def forward(self, x: List[torch.Tensor]) -> torch.Tensor:
        """
        前向传播 - 作为backbone的一部分，处理多尺度特征并产生傅里叶增强特征
        
        Args:
            x (List[torch.Tensor]): 多尺度特征图列表
            
        Returns:
            torch.Tensor: 融合后的傅里叶特征（返回最大尺度P5，供后续层使用）
        """
        fourier_outputs = []
        
        # 可视化输入特征
        for i, feat in enumerate(x):
            self._visualize_features(feat, f"input_scale_{i}", f"P{3+i}")
        
        for i in range(self.nl):
            # 获取特征图
            feat = x[i]
            
            # 傅里叶系数预测
            ft_pred = self.fourier_predictors[i](feat)
            
            # 可视化傅里叶系数预测
            self._visualize_features(ft_pred, f"fourier_pred_scale_{i}", f"P{3+i}")
            
            # 自适应傅里叶处理
            if self.enable_adaptive_fourier and self.training:
                # 训练时使用自适应选择
                batch_size, _, h, w = ft_pred.shape
                
                # 获取当前特征图的平均尺度信息
                avg_scale = (h + w) / 2
                
                # 自适应选择傅里叶阶数
                if self.selector is not None:
                    optimal_ft_coef = self.selector.select_ft_coef(
                        avg_scale, area_based=True
                    )
                    
                    # 调整预测结果
                    if self.adaptive_processor is not None:
                        ft_pred = self.adaptive_processor.process_features(
                            ft_pred, optimal_ft_coef
                        )
                        
                        # 可视化自适应处理后的特征
                        self._visualize_features(ft_pred, f"adaptive_fourier_scale_{i}", f"P{3+i}")
            
            fourier_outputs.append(ft_pred)
        
        # 将傅里叶系数列表存储到全局状态，供损失函数和可视化使用
        from .network.global_state import global_state
        global_state.store_feature('fourier_coeffs_multi_scale', fourier_outputs)
        
        # 🔧 关键修复：返回原始P5特征（256维），而不是傅里叶系数（18维）
        # 傅里叶系数已经存储到global_state，会被FT推理头使用
        # backbone后续层需要正常的特征图，而不是傅里叶系数
        return x[-1]  # 返回原始P5特征（256维）
    
    def postprocess_coefficients(self, fourier_preds: List[torch.Tensor], 
                                anchors: Optional[torch.Tensor] = None,
                                strides: Optional[torch.Tensor] = None) -> List[torch.Tensor]:
        """
        后处理傅里叶系数
        
        Args:
            fourier_preds: 原始傅里叶系数预测
            anchors: anchor信息（可选）
            strides: stride信息（可选）
            
        Returns:
            后处理后的傅里叶系数
        """
        processed_outputs = []
        
        for i, ft_pred in enumerate(fourier_preds):
            batch_size, channels, h, w = ft_pred.shape
            
            # 重排为 [batch, h, w, channels]
            ft_pred = ft_pred.permute(0, 2, 3, 1).contiguous()
            
            # 应用系数缩放
            if self.cm is not None:
                # 分离中心偏移和系数
                center_offset = ft_pred[..., :2]  # [batch, h, w, 2]
                coefficients = ft_pred[..., 2:]   # [batch, h, w, 4*ft_coef]
                
                # 将系数重排为 [batch, h, w, ft_coef, 4]
                coeffs_reshaped = coefficients.view(batch_size, h, w, -1, 4)
                
                # 应用缩放因子
                scale = (self.ec + self.cm.view(1, 1, 1, -1, 1))
                scaled_coeffs = coeffs_reshaped * scale
                
                # 重新组合
                scaled_coeffs = scaled_coeffs.view(batch_size, h, w, -1)
                ft_pred = torch.cat([center_offset, scaled_coeffs], dim=-1)
            
            # 恢复为 [batch, channels, h, w]
            ft_pred = ft_pred.permute(0, 3, 1, 2).contiguous()
            processed_outputs.append(ft_pred)
        
        return processed_outputs
    
    def get_fourier_curves(self, fourier_coeffs: torch.Tensor, 
                          num_points: int = 100) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        从傅里叶系数生成曲线点
        
        Args:
            fourier_coeffs: 傅里叶系数 [batch, ft_length, h, w]
            num_points: 生成的曲线点数
            
        Returns:
            (x_points, y_points): 曲线坐标点
        """
        batch_size, _, h, w = fourier_coeffs.shape
        device = fourier_coeffs.device
        
        # 参数t从0到2π
        t = torch.linspace(0, 2 * math.pi, num_points, device=device)
        t = t.view(1, 1, 1, 1, num_points)
        
        # 分离中心偏移和系数
        center = fourier_coeffs[:, :2, :, :].unsqueeze(-1)  # [batch, 2, h, w, 1]
        coeffs = fourier_coeffs[:, 2:, :, :].view(batch_size, -1, 4, h, w)  # [batch, ft_coef, 4, h, w]
        
        # 初始化坐标
        x_points = center[:, 0:1, :, :, :].expand(-1, -1, -1, -1, num_points)  # [batch, 1, h, w, num_points]
        y_points = center[:, 1:2, :, :, :].expand(-1, -1, -1, -1, num_points)  # [batch, 1, h, w, num_points]
        
        # 傅里叶级数求和
        for n in range(coeffs.shape[1]):  # 对每个傅里叶项
            a_n, b_n, c_n, d_n = coeffs[:, n, 0, :, :], coeffs[:, n, 1, :, :], \
                                coeffs[:, n, 2, :, :], coeffs[:, n, 3, :, :]
            
            # 扩展维度以匹配t
            a_n = a_n.unsqueeze(-1)  # [batch, h, w, 1]
            b_n = b_n.unsqueeze(-1)
            c_n = c_n.unsqueeze(-1)
            d_n = d_n.unsqueeze(-1)
            
            # 计算傅里叶项
            freq = n + 1
            cos_term = torch.cos(freq * t)
            sin_term = torch.sin(freq * t)
            
            # 添加到坐标
            x_points += (a_n * cos_term + b_n * sin_term).unsqueeze(1)
            y_points += (c_n * cos_term + d_n * sin_term).unsqueeze(1)
        
        return x_points.squeeze(1), y_points.squeeze(1)  # [batch, h, w, num_points]


class FourierPostProcessor(nn.Module):
    """
    傅里叶系数后处理模块
    用于在推理时对傅里叶系数进行进一步处理和优化
    """
    
    def __init__(self, ft_coef=8, smoothing_factor=0.1):
        super().__init__()
        self.ft_coef = ft_coef
        self.smoothing_factor = smoothing_factor
        
    def forward(self, fourier_coeffs: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        后处理傅里叶系数
        
        Args:
            fourier_coeffs: 原始傅里叶系数列表
            
        Returns:
            处理后的傅里叶系数列表
        """
        processed_coeffs = []
        
        for coeffs in fourier_coeffs:
            # 平滑处理
            if self.smoothing_factor > 0:
                coeffs = self._smooth_coefficients(coeffs)
            
            # 约束检查
            coeffs = self._apply_constraints(coeffs)
            
            processed_coeffs.append(coeffs)
        
        return processed_coeffs
    
    def _smooth_coefficients(self, coeffs: torch.Tensor) -> torch.Tensor:
        """平滑傅里叶系数"""
        # 简单的高斯平滑
        kernel_size = 3
        padding = kernel_size // 2
        
        # 创建高斯核
        kernel = torch.ones(1, 1, kernel_size, kernel_size, device=coeffs.device)
        kernel = kernel / kernel.sum()
        
        # 对每个通道应用平滑
        batch_size, channels, h, w = coeffs.shape
        smoothed = torch.zeros_like(coeffs)
        
        for c in range(channels):
            channel_data = coeffs[:, c:c+1, :, :]
            smoothed_channel = F.conv2d(channel_data, kernel, padding=padding)
            smoothed[:, c:c+1, :, :] = smoothed_channel
        
        # 混合原始和平滑的结果
        return (1 - self.smoothing_factor) * coeffs + self.smoothing_factor * smoothed
    
    def _apply_constraints(self, coeffs: torch.Tensor) -> torch.Tensor:
        """应用约束条件到傅里叶系数"""
        # 限制系数的幅度
        max_amplitude = 10.0
        coeffs = torch.clamp(coeffs, -max_amplitude, max_amplitude)
        
        return coeffs



