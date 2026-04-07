#!/usr/bin/env python3
"""
测试新的Sobel+注意力+傅里叶级数边缘特征处理器
独立测试，不依赖完整的ultralytics环境
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 从实现中复制必要的函数和类
def compute_fourier_coefficients_torch(edge_points: torch.Tensor, ft_terms: int = 8) -> torch.Tensor:
    """
    基于yolov5-ft-polyiou_simple的傅里叶系数计算，PyTorch版本
    """
    if edge_points.shape[0] == 0:
        return torch.zeros(2 + 4 * (ft_terms - 1), device=edge_points.device, dtype=edge_points.dtype)
    
    N = edge_points.shape[0]
    device, dtype = edge_points.device, edge_points.dtype
    
    # 参数化参数t
    t = torch.linspace(0, 2*torch.pi, N, device=device, dtype=dtype, requires_grad=False)
    
    x, y = edge_points[:, 0], edge_points[:, 1]
    
    # 常数项 (a0, c0)
    a0 = torch.mean(x)
    c0 = torch.mean(y)
    
    # 初始化系数列表
    coeffs = [a0, c0]
    
    # 计算高阶傅里叶系数
    actual_terms = min(ft_terms, max(int(0.8 * N), 4)) if N > 4 else min(ft_terms, N)
    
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
    从傅里叶系数重建曲线
    """
    device, dtype = coeffs.device, coeffs.dtype
    
    # 解析系数
    a0, c0 = coeffs[0], coeffs[1]
    ft_terms = (len(coeffs) - 2) // 4 + 1
    
    # 参数化参数theta
    theta = torch.linspace(0, 2*torch.pi, n_points, device=device, dtype=dtype)
    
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


class SimpleSobelAttentionProcessor(nn.Module):
    """
    简化版的Sobel+注意力+傅里叶级数处理器
    """
    def __init__(self, input_channels: int = 3, ft_terms: int = 8, feature_dim: int = 128):
        super().__init__()
        self.ft_terms = ft_terms
        self.feature_dim = feature_dim
        
        # Sobel边缘检测卷积核（固定权重，不训练）
        self.register_buffer('sobel_x', torch.tensor([
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
        ], dtype=torch.float32).view(1, 1, 3, 3))
        
        self.register_buffer('sobel_y', torch.tensor([
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
        ], dtype=torch.float32).view(1, 1, 3, 3))
        
        # 简化的注意力机制
        self.attention_network = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
        
        # 参数
        self.edge_threshold = 0.1
        self.max_edge_points = 200
        
    def extract_sobel_edges(self, x: torch.Tensor) -> torch.Tensor:
        """使用Sobel算子提取全局边缘特征"""
        # 转换为灰度
        if x.shape[1] > 1:
            gray = torch.mean(x, dim=1, keepdim=True)
        else:
            gray = x
        
        # Sobel边缘检测
        edge_x = F.conv2d(gray, self.sobel_x.expand(gray.shape[1], 1, 3, 3), 
                         padding=1, groups=gray.shape[1])
        edge_y = F.conv2d(gray, self.sobel_y.expand(gray.shape[1], 1, 3, 3), 
                         padding=1, groups=gray.shape[1])
        
        # 计算边缘强度
        edge_magnitude = torch.sqrt(edge_x**2 + edge_y**2 + 1e-6)
        edge_magnitude = torch.sigmoid(edge_magnitude)
        
        return edge_magnitude

    def compute_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """计算注意力权重"""
        return self.attention_network(x)

    def sample_attended_edges(self, edge_map: torch.Tensor, attention: torch.Tensor, 
                            batch_idx: int = 0) -> torch.Tensor:
        """根据注意力权重采样边缘点"""
        B, _, H, W = edge_map.shape
        
        edge_single = edge_map[batch_idx, 0]
        attention_single = attention[batch_idx, 0]
        
        # 加权边缘强度
        weighted_edges = edge_single * attention_single
        
        # 找到强边缘点
        strong_edges = weighted_edges > self.edge_threshold
        edge_coords = torch.nonzero(strong_edges, as_tuple=False).float()
        
        if edge_coords.shape[0] == 0:
            return torch.empty(0, 2, device=edge_map.device, dtype=edge_map.dtype)
        
        # 随机采样
        if edge_coords.shape[0] > self.max_edge_points:
            indices = torch.randperm(edge_coords.shape[0], device=edge_map.device)[:self.max_edge_points]
            edge_coords = edge_coords[indices]
        
        # 转换为归一化坐标
        normalized_coords = torch.stack([
            edge_coords[:, 1] / (W - 1),  # x坐标
            edge_coords[:, 0] / (H - 1)   # y坐标
        ], dim=1)
        
        return normalized_coords

    def forward(self, x: torch.Tensor):
        """完整的处理流程"""
        B, C, H, W = x.shape
        print(f"输入特征图: {x.shape}")
        
        # 1. 提取边缘特征
        edge_map = self.extract_sobel_edges(x)
        print(f"边缘强度图: {edge_map.shape}")
        
        # 2. 计算注意力
        attention = self.compute_attention_weights(x)
        print(f"注意力权重: {attention.shape}")
        
        # 3. 处理每个样本
        fourier_coeffs_list = []
        for b in range(B):
            edge_points = self.sample_attended_edges(edge_map, attention, b)
            print(f"Batch {b} 边缘点数: {edge_points.shape[0]}")
            
            if edge_points.shape[0] > 0:
                fourier_coeffs = compute_fourier_coefficients_torch(edge_points, self.ft_terms)
                fourier_coeffs_list.append(fourier_coeffs)
            else:
                # 空系数
                empty_coeffs = torch.zeros(2 + 4 * (self.ft_terms - 1), device=x.device, dtype=x.dtype)
                fourier_coeffs_list.append(empty_coeffs)
        
        return edge_map, attention, fourier_coeffs_list


def create_test_image():
    """创建测试图像"""
    # 创建一个简单的测试图像
    img = torch.zeros(1, 3, 128, 128)
    
    # 添加一些几何形状
    # 矩形
    img[0, :, 30:50, 40:80] = 1.0
    
    # 圆形
    center_x, center_y = 90, 90
    radius = 15
    y_coords, x_coords = torch.meshgrid(torch.arange(128), torch.arange(128), indexing='ij')
    distances = torch.sqrt((x_coords - center_x)**2 + (y_coords - center_y)**2)
    circle_mask = distances <= radius
    img[0, :, circle_mask] = 0.8
    
    # 添加噪声
    img += 0.1 * torch.randn_like(img)
    img = torch.clamp(img, 0, 1)
    
    return img


def visualize_results(img, edge_map, attention, fourier_coeffs_list):
    """可视化结果"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 原始图像
    axes[0, 0].imshow(img[0].permute(1, 2, 0))
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # 边缘检测结果
    axes[0, 1].imshow(edge_map[0, 0].detach().cpu(), cmap='gray')
    axes[0, 1].set_title('Edge Detection (Sobel)')
    axes[0, 1].axis('off')
    
    # 注意力权重
    axes[0, 2].imshow(attention[0, 0].detach().cpu(), cmap='viridis')
    axes[0, 2].set_title('Attention Weights')
    axes[0, 2].axis('off')
    
    # 加权边缘
    weighted_edges = edge_map[0, 0] * attention[0, 0]
    axes[1, 0].imshow(weighted_edges.detach().cpu(), cmap='hot')
    axes[1, 0].set_title('Weighted Edges')
    axes[1, 0].axis('off')
    
    # 傅里叶重建曲线
    axes[1, 1].imshow(img[0].permute(1, 2, 0), alpha=0.3)
    for i, coeffs in enumerate(fourier_coeffs_list):
        if coeffs is not None and torch.any(coeffs != 0):
            curve_points = reconstruct_fourier_curve_torch(coeffs, 100)
            # 转换回图像坐标
            x_img = curve_points[:, 0] * (img.shape[3] - 1)
            y_img = curve_points[:, 1] * (img.shape[2] - 1)
            axes[1, 1].plot(x_img.detach().cpu(), y_img.detach().cpu(), 'r-', linewidth=2, label=f'Fourier Curve {i}')
    axes[1, 1].set_title('Fourier Curve Reconstruction')
    axes[1, 1].set_xlim(0, img.shape[3]-1)
    axes[1, 1].set_ylim(img.shape[2]-1, 0)
    axes[1, 1].legend()
    
    # 傅里叶系数可视化
    if len(fourier_coeffs_list) > 0 and fourier_coeffs_list[0] is not None:
        coeffs = fourier_coeffs_list[0].detach().cpu().numpy()
        axes[1, 2].bar(range(len(coeffs)), coeffs)
        axes[1, 2].set_title('Fourier Coefficients')
        axes[1, 2].set_xlabel('Coefficient Index')
        axes[1, 2].set_ylabel('Value')
    
    plt.tight_layout()
    plt.savefig('sobel_fourier_test_results.png', dpi=150, bbox_inches='tight')
    # plt.show()  # 注释掉显示，因为可能在无GUI环境中


def main():
    """主测试函数"""
    print("=== 测试Sobel+注意力+傅里叶级数边缘特征处理器 ===\n")
    
    # 创建处理器
    processor = SimpleSobelAttentionProcessor(input_channels=3, ft_terms=8, feature_dim=128)
    processor.eval()
    
    # 创建测试图像
    test_img = create_test_image()
    print(f"测试图像形状: {test_img.shape}")
    
    # 处理
    with torch.no_grad():
        edge_map, attention, fourier_coeffs_list = processor(test_img)
    
    print(f"\n结果统计:")
    print(f"边缘强度范围: {edge_map.min().item():.4f} - {edge_map.max().item():.4f}")
    print(f"注意力权重范围: {attention.min().item():.4f} - {attention.max().item():.4f}")
    print(f"傅里叶系数数量: {len(fourier_coeffs_list)}")
    
    for i, coeffs in enumerate(fourier_coeffs_list):
        if coeffs is not None:
            non_zero = torch.sum(coeffs != 0).item()
            print(f"Batch {i}: {non_zero}/{len(coeffs)} 非零系数")
    
    # 可视化
    visualize_results(test_img, edge_map, attention, fourier_coeffs_list)
    
    print("\n✅ 测试完成！结果已保存为 sobel_fourier_test_results.png")


if __name__ == "__main__":
    main()
