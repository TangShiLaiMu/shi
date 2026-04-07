"""
增强型边缘特征处理器
流程：Sobel全局边缘检测 → 注意力机制筛选 → 傅里叶级数拟合 → 特征融合
基于yolov5-ft-polyiou_simple中的傅里叶级数实现
"""

# 调试输出开关（设为False禁用，提升训练速度）
VERBOSE = False  # 训练时建议设为False
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import cv2
from typing import Optional, Tuple, List
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))
from ultralytics.utils.feature_visualizer import FeatureVisualizationMixin, visualize_feature_map


def compute_fourier_coefficients_torch(edge_points: torch.Tensor, ft_terms: int = 8) -> torch.Tensor:
    """
    基于yolov5-ft-polyiou_simple的傅里叶系数计算，PyTorch版本
    
    Args:
        edge_points: [N, 2] 边缘点坐标 (归一化)
        ft_terms: 傅里叶级数项数
    Returns:
        coeffs: [2 + 4*(ft_terms-1)] 傅里叶系数 [a0, c0, a1, b1, c1, d1, ...]
    """
    if edge_points.shape[0] == 0:
        return torch.zeros(2 + 4 * (ft_terms - 1), device=edge_points.device, dtype=edge_points.dtype)
    
    N = edge_points.shape[0]
    device, dtype = edge_points.device, edge_points.dtype
    
    # 参数化参数t
    t = torch.linspace(0, 2*math.pi, N, device=device, dtype=dtype, requires_grad=False)
    
    x, y = edge_points[:, 0], edge_points[:, 1]
    
    # 常数项 (a0, c0)
    a0 = torch.mean(x)
    c0 = torch.mean(y)
    
    # 初始化系数列表
    coeffs = [a0, c0]
    
    # 计算高阶傅里叶系数 - 动态调整项数
    if N <= 10:
        # 边缘点很少，使用较少的项数
        actual_terms = min(ft_terms, N)
    elif N <= 100:
        # 中等数量，使用中等项数
        actual_terms = min(ft_terms, max(int(0.6 * N), 3))
    else:
        # 大量边缘点，使用更多项数但不超过设定上限
        actual_terms = min(ft_terms, max(int(0.1 * N), 4))
    
    if VERBOSE:
        print(f"[compute_fourier_coefficients_torch] 边缘点数: {N}, 使用项数: {actual_terms}")
    
    for k in range(1, actual_terms):
        cos_kt = torch.cos(k * t)
        sin_kt = torch.sin(k * t)
        
        an_k = 2.0 * torch.mean(x * cos_kt)
        bn_k = 2.0 * torch.mean(x * sin_kt)
        cn_k = 2.0 * torch.mean(y * cos_kt)
        dn_k = 2.0 * torch.mean(y * sin_kt)
        
        coeffs.extend([an_k, bn_k, cn_k, dn_k])
    
    # 填充剩余项为0
    for k in range(actual_terms, ft_terms):
        coeffs.extend([torch.zeros(1, device=device, dtype=dtype).squeeze()] * 4)
    
    return torch.stack(coeffs)


def reconstruct_fourier_curve_torch(coeffs: torch.Tensor, n_points: int = 100) -> torch.Tensor:
    """
    从傅里叶系数重建曲线，基于yolov5-ft-polyiou_simple的gen_curve函数
    
    Args:
        coeffs: [2 + 4*(ft_terms-1)] 傅里叶系数
        n_points: 重建曲线的点数
    Returns:
        curve_points: [n_points, 2] 重建的曲线点
    """
    device, dtype = coeffs.device, coeffs.dtype
    
    # 解析系数
    a0, c0 = coeffs[0], coeffs[1]
    ft_terms = (len(coeffs) - 2) // 4 + 1
    
    # 参数化参数theta
    theta = torch.linspace(0, 2*math.pi, n_points, device=device, dtype=dtype)
    
    # 初始化为常数项
    x_curve = a0.expand_as(theta)
    y_curve = c0.expand_as(theta)
    
    # 添加高阶项
    for k in range(1, ft_terms):
        if 2 + 4*(k-1) + 3 < len(coeffs):
            an_k = coeffs[2 + 4*(k-1)]
            bn_k = coeffs[2 + 4*(k-1) + 1]
            cn_k = coeffs[2 + 4*(k-1) + 2]
            dn_k = coeffs[2 + 4*(k-1) + 3]
            
            cos_ktheta = torch.cos(k * theta)
            sin_ktheta = torch.sin(k * theta)
            
            x_curve = x_curve + an_k * cos_ktheta + bn_k * sin_ktheta
            y_curve = y_curve + cn_k * cos_ktheta + dn_k * sin_ktheta
    
    return torch.stack([x_curve, y_curve], dim=1)


class SobelAttentionFourierProcessor(nn.Module, FeatureVisualizationMixin):
    """
    Sobel边缘检测 + 注意力机制 + 傅里叶级数拟合的边缘特征处理器
    """
    def __init__(self, input_channels: int = 3, ft_terms: int = 8, feature_dim: int = 128):
        """
        Args:
            input_channels: 输入特征通道数
            ft_terms: 傅里叶级数项数
            feature_dim: 输出特征维度
        """
        super().__init__()
        FeatureVisualizationMixin.__init__(self)
        self._set_viz_module_name("sobel_attention")
        self.ft_terms = ft_terms
        self.feature_dim = feature_dim
        
        # Sobel边缘检测卷积核（固定权重，不训练）
        self.register_buffer('sobel_x', torch.tensor([
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
        ], dtype=torch.float32).view(1, 1, 3, 3))
        
        self.register_buffer('sobel_y', torch.tensor([
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
        ], dtype=torch.float32).view(1, 1, 3, 3))
        
        # 注意力机制：学习哪些区域的边缘是重要的
        # 处理小通道数，避免 // 运算导致 0 通道
        hidden1 = max(8, input_channels)
        hidden2 = max(4, hidden1 // 2)
        self.attention_network = nn.Sequential(
            nn.Conv2d(input_channels, hidden1, 3, padding=1),
            nn.BatchNorm2d(hidden1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden1, hidden2, 3, padding=1),
            nn.BatchNorm2d(hidden2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden2, 1, 1),  # 输出单通道注意力图
            nn.Sigmoid()
        )
        
        # 边缘强度阈值和采样参数
        self.edge_threshold = 0.1  # 边缘强度阈值
        self.max_edge_points = 10000  # 增加最大边缘点数（从1000提升到10000）
        self.min_edge_points = 100   # 最小边缘点数，避免过少
        self.adaptive_sampling = True  # 启用自适应采样
        self.target_sampling_ratio = 0.15  # 目标采样率：保留15%的边缘点
        
        # 傅里叶特征编码器：将拟合的系数转换为可学习的特征
        self.fourier_feature_encoder = nn.Sequential(
            nn.Linear(2 + 4 * (ft_terms - 1), 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, feature_dim),
        )
        
        # 特征图输出模块：将傅里叶特征转换为空间特征图
        self.feature_map_generator = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim // 2, 3, padding=1),
            nn.BatchNorm2d(feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_dim // 2, feature_dim, 3, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True)
        )
        
        print(f"[SobelAttentionFourierProcessor] 初始化：ft_terms={ft_terms}, feature_dim={feature_dim}")

    def extract_sobel_edges(self, x: torch.Tensor) -> torch.Tensor:
        """
        使用Sobel算子提取全局边缘特征
        Args:
            x: [B, C, H, W] 输入特征图
        Returns:
            edge_features: [B, 1, H, W] 边缘强度图
        """
        # 转换为灰度（多通道平均）
        if x.shape[1] > 1:
            gray = torch.mean(x, dim=1, keepdim=True)  # [B, 1, H, W]
        else:
            gray = x
        
        # Sobel边缘检测
        edge_x = F.conv2d(gray, self.sobel_x.expand(gray.shape[1], 1, 3, 3), 
                         padding=1, groups=gray.shape[1])
        edge_y = F.conv2d(gray, self.sobel_y.expand(gray.shape[1], 1, 3, 3), 
                         padding=1, groups=gray.shape[1])
        
        # 计算边缘强度
        edge_magnitude = torch.sqrt(edge_x**2 + edge_y**2 + 1e-6)
        
        # 归一化到[0,1]
        edge_magnitude = torch.sigmoid(edge_magnitude)
        
        return edge_magnitude

    def compute_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """
        计算注意力权重，确定哪些区域的边缘是重要的
        Args:
            x: [B, C, H, W] 输入特征图
        Returns:
            attention: [B, 1, H, W] 注意力权重图
        """
        return self.attention_network(x)

    def sample_attended_edges(self, edge_map: torch.Tensor, attention: torch.Tensor, 
                            batch_idx: int = 0) -> torch.Tensor:
        """
        根据注意力权重采样边缘点
        Args:
            edge_map: [B, 1, H, W] 边缘强度图
            attention: [B, 1, H, W] 注意力权重图
            batch_idx: batch中的索引
        Returns:
            edge_points: [N, 2] 采样的边缘点（归一化坐标）
        """
        B, _, H, W = edge_map.shape
        
        # 提取单个样本
        edge_single = edge_map[batch_idx, 0]  # [H, W]
        attention_single = attention[batch_idx, 0]  # [H, W]
        
        # 加权边缘强度
        weighted_edges = edge_single * attention_single
        
        # 动态计算自适应阈值
        if self.adaptive_sampling:
            edge_mean = weighted_edges.mean()
            edge_std = weighted_edges.std()
            # 基于统计特性的自适应阈值
            adaptive_threshold = max(self.edge_threshold, edge_mean + 0.5 * edge_std)
            # 避免阈值过高
            adaptive_threshold = min(adaptive_threshold, self.edge_threshold * 3.0)
            current_threshold = adaptive_threshold
            if VERBOSE:
                print(f"[SobelAttentionFourierProcessor] Batch {batch_idx} 自适应阈值: {current_threshold:.4f} (原始: {self.edge_threshold})")
        else:
            current_threshold = self.edge_threshold
        
        # 找到强边缘点
        strong_edges = weighted_edges > current_threshold
        edge_coords = torch.nonzero(strong_edges, as_tuple=False).float()  # [N, 2] (y, x)
        
        # 自适应边缘点采样策略
        num_edges = edge_coords.shape[0]
        if num_edges == 0:
            if VERBOSE:
                print(f"[SobelAttentionFourierProcessor] Batch {batch_idx} 未检测到边缘点")
            return torch.empty(0, 2, device=edge_map.device, dtype=edge_map.dtype)
        
        if self.adaptive_sampling:
            # 根据图像内容动态调整采样数量
            # 计算目标采样数量：保留一定比例的边缘点
            target_sample_count = min(
                int(num_edges * self.target_sampling_ratio),
                self.max_edge_points
            )
            target_sample_count = max(target_sample_count, self.min_edge_points)
            
            if num_edges > target_sample_count:
                # 优先选择注意力权重较高的边缘点
                edge_weights = weighted_edges[strong_edges]
                k = min(target_sample_count, num_edges)
                _, top_indices = torch.topk(edge_weights, k=k, largest=True)
                edge_coords = edge_coords[top_indices]
                sampling_ratio = k / num_edges * 100
                if VERBOSE:
                    print(f"[SobelAttentionFourierProcessor] Batch {batch_idx} 智能采样: {num_edges} → {k} (保留{sampling_ratio:.1f}%)")
            elif num_edges < self.min_edge_points:
                # 如果边缘点太少，降低阈值重新检测
                relaxed_threshold = current_threshold * 0.5
                relaxed_edges = weighted_edges > relaxed_threshold
                relaxed_coords = torch.nonzero(relaxed_edges, as_tuple=False).float()
                if relaxed_coords.shape[0] > num_edges:
                    edge_coords = relaxed_coords
                    num_edges = relaxed_coords.shape[0]
                if VERBOSE:
                    print(f"[SobelAttentionFourierProcessor] Batch {batch_idx} 放宽阈值({relaxed_threshold:.4f})后边缘点: {num_edges}")
            else:
                if VERBOSE:
                    print(f"[SobelAttentionFourierProcessor] Batch {batch_idx} 边缘点数量适中: {num_edges} (无需采样)")
        else:
            # 传统固定采样
            if num_edges > self.max_edge_points:
                indices = torch.randperm(num_edges, device=edge_map.device)[:self.max_edge_points]
                edge_coords = edge_coords[indices]
                if VERBOSE:
                    print(f"[SobelAttentionFourierProcessor] Batch {batch_idx} 固定采样: {num_edges} → {self.max_edge_points}")
        
        # 转换为归一化坐标 (x, y)，范围[0,1]
        normalized_coords = torch.stack([
            edge_coords[:, 1] / (W - 1),  # x坐标
            edge_coords[:, 0] / (H - 1)   # y坐标
        ], dim=1)
        
        return normalized_coords

    def fit_fourier_to_edges(self, edge_points: torch.Tensor) -> torch.Tensor:
        """
        对边缘点进行傅里叶级数拟合
        Args:
            edge_points: [N, 2] 边缘点坐标（归一化）
        Returns:
            fourier_coeffs: [2 + 4*(ft_terms-1)] 傅里叶系数
        """
        if edge_points.shape[0] == 0:
            # 返回零系数
            return torch.zeros(2 + 4 * (self.ft_terms - 1), device=edge_points.device, dtype=edge_points.dtype)
        
        return compute_fourier_coefficients_torch(edge_points, self.ft_terms)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        完整的边缘特征处理流水线
        Args:
            x: [B, C, H, W] 输入特征图
        Returns:
            feature_maps: [B, feature_dim, H, W] 增强的边缘特征图
            fourier_coeffs_list: List of [ft_length] 每个样本的傅里叶系数
        """
        B, C, H, W = x.shape
        device = x.device
        
        if VERBOSE:
            print(f"[SobelAttentionFourierProcessor] 处理特征图: {x.shape}")
        
        # 可视化输入特征
        self._visualize_features(x, "input", "raw")
        
        # 1. 提取全局边缘特征
        edge_map = self.extract_sobel_edges(x)
        if VERBOSE:
            print(f"[SobelAttentionFourierProcessor] 边缘强度图: {edge_map.shape}")
        self._visualize_features(edge_map, "edge_map", "sobel")
        
        # 2. 计算注意力权重
        attention = self.compute_attention_weights(x)
        if VERBOSE:
            print(f"[SobelAttentionFourierProcessor] 注意力权重: {attention.shape}")
        self._visualize_features(attention, "attention_weights", "attention")
        
        # 3. 对每个样本处理边缘点并拟合傅里叶级数
        fourier_coeffs_list = []
        fourier_features_list = []
        
        for b in range(B):
            # 采样感兴趣的边缘点
            edge_points = self.sample_attended_edges(edge_map, attention, b)
            if VERBOSE:
                print(f"[SobelAttentionFourierProcessor] Batch {b} 边缘点数: {edge_points.shape[0]}")
            
            # 傅里叶级数拟合
            fourier_coeffs = self.fit_fourier_to_edges(edge_points)
            fourier_coeffs_list.append(fourier_coeffs)
            
            # 编码为特征向量
            # 🔧 修复dtype不匹配：确保输入与模型权重dtype一致
            target_dtype = next(self.fourier_feature_encoder.parameters()).dtype
            fourier_coeffs_input = fourier_coeffs.unsqueeze(0).to(dtype=target_dtype)
            fourier_feature = self.fourier_feature_encoder(fourier_coeffs_input)  # [1, feature_dim]
            fourier_features_list.append(fourier_feature.squeeze(0))
        
        # 将傅里叶特征堆叠
        fourier_features = torch.stack(fourier_features_list, dim=0)  # [B, feature_dim]
        
        # 4. 生成空间特征图
        # 将傅里叶特征扩展到空间维度
        fourier_spatial = fourier_features.unsqueeze(-1).unsqueeze(-1).expand(B, self.feature_dim, H, W)
        self._visualize_features(fourier_spatial, "fourier_spatial", "spatial")
        
        # 结合边缘强度图和注意力图
        enhanced_spatial = fourier_spatial * edge_map.expand(-1, self.feature_dim, -1, -1) * attention.expand(-1, self.feature_dim, -1, -1)
        self._visualize_features(enhanced_spatial, "enhanced_spatial", "final")
        
        # 通过卷积进一步处理
        feature_maps = self.feature_map_generator(enhanced_spatial)
        
        # 🔧 上游修复：限制边缘特征输出范围，防止向FeatureFusion传播大值
        # 日志显示边缘特征可达max=9.99，需要控制在合理范围
        feature_maps = torch.clamp(feature_maps, min=-8.0, max=8.0)
        
        if VERBOSE:
            print(f"[SobelAttentionFourierProcessor] 输出特征图（裁剪后）: {feature_maps.shape}, range=[{feature_maps.min():.2f}, {feature_maps.max():.2f}]")
        
        return feature_maps, fourier_coeffs_list


# 为了保持向后兼容性，保留旧的类名作为别名
FourierEdgeFeatureExtractor = SobelAttentionFourierProcessor