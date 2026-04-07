# Ultralytics YOLO 🚀, AGPL-3.0 license
"""傅里叶推理头模块，用于YOLOv8的傅里叶检测功能"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import check_version

# 导入GSCNN损失函数
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'data_power'))
try:
    from GSCNN_loss import EdgeLoss
    GSCNN_AVAILABLE = True
except ImportError:
    LOGGER.warning("GSCNN_loss模块导入失败，将使用基础损失函数")
    GSCNN_AVAILABLE = False


class FourierInfer(nn.Module):
    """
    YOLOv8 傅里叶推理头（Fourier Transform Inference Head）
    
    基于YOLOv8的anchor-free设计，用于预测物体的傅里叶系数，实现轮廓拟合和遮挡检测
    """
    
    def __init__(self, ft_coef: int, lamda: float, d0: float, ch: List, 
                 stride: List, inplace: bool = True, ec: float = 0.3):
        """
        初始化傅里叶推理头
        
        Args:
            ft_coef: 傅里叶系数的组数，每组包含4个值
            lamda: 形状/频域约束超参数
            d0: 与lamda配套的超参数
            ch: 每个检测层输入通道数列表
            stride: 每个检测层的下采样步长
            inplace: 是否原位操作
            ec: 系数缩放基线偏置
        """
        super().__init__()
        self.nl = len(ch)  # 检测层数量
        self.ft_coef = ft_coef  # 系数组数
        self.ft_length = 2 + 4 * ft_coef  # 每个点的输出长度：中心2 + 系数4*ft_coef
        
        # 为每个检测层构建1x1卷积
        self.m = nn.ModuleList(nn.Conv2d(x, self.ft_length, 1) for x in ch)
        
        # 推理时缓存
        self.grid = [torch.zeros(1)] * self.nl
        
        self.inplace = inplace
        self.lamda = lamda
        self.d0 = d0
        self.cm = None  # 系数缩放向量
        self.ec = ec
        self.stride = torch.tensor(stride, requires_grad=False)

    def forward(self, x):
        """前向传播"""
        z = []  # 推理输出
        
        for i in range(self.nl):
            # 1x1卷积得到每层输出
            x[i] = self.m[i](x[i])  # [bs, 2+4*ft_coef, H, W]
            bs, _, ny, nx = x[i].shape
            
            # 重新排列为 [bs, H, W, 2+4*ft_coef]
            x[i] = x[i].permute(0, 2, 3, 1).contiguous()
            
            if not self.training:
                # 构建网格
                if self.grid[i].shape[2:4] != x[i].shape[1:3]:
                    self.grid[i] = self._make_grid(nx, ny, i)

                y = x[i]
                
                # 将相对中心偏移量转换到像素坐标
                y[..., 0:2] = (self.grid[i] + 0.5 + y[..., 0:2]) * self.stride[i]
                
                # 应用系数缩放
                if self.cm is not None:
                    segments = y[..., 2:].reshape(*y.shape[:-1], -1, 4)
                    scale = (self.ec + self.cm.view(1, 1, 1, -1, 1))
                    result = segments * scale
                    y[..., 2:] = result.reshape(*y.shape[:-1], -1)

                z.append(y)
        
        return x if self.training else (z, x)

    def _make_grid(self, nx=20, ny=20, i=0):
        """构建网格坐标"""
        d = next(self.parameters()).device
        
        if check_version(torch.__version__, '1.10.0'):
            yv, xv = torch.meshgrid([torch.arange(ny).to(d), torch.arange(nx).to(d)], indexing='ij')
        else:
            yv, xv = torch.meshgrid([torch.arange(ny).to(d), torch.arange(nx).to(d)])
        
        # 网格坐标 [ny, nx, 2]
        grid = torch.stack((xv, yv), 2).float()
        
        return grid

    def set_coefficient_scaling(self, cm: torch.Tensor):
        """设置系数缩放向量"""
        self.cm = cm

    def get_fourier_coefficients(self, predictions: List[torch.Tensor]) -> List[np.ndarray]:
        """
        从预测结果中提取傅里叶系数
        
        Args:
            predictions: 模型预测结果
            
        Returns:
            List[np.ndarray]: 傅里叶系数列表
        """
        coeffs_list = []
        
        for pred in predictions:
            # pred: [bs, H, W, 2+4*ft_coef]
            bs, H, W, _ = pred.shape
            
            for b in range(bs):
                for h in range(H):
                    for w in range(W):
                        # 提取中心坐标和傅里叶系数
                        center = pred[b, h, w, :2].cpu().numpy()
                        fourier_coeffs = pred[b, h, w, 2:].cpu().numpy()
                        
                        # 组合为完整的傅里叶系数
                        full_coeffs = np.concatenate([center, fourier_coeffs])
                        coeffs_list.append(full_coeffs)
        
        return coeffs_list

    def extract_fourier_features(self, predictions: List[torch.Tensor]) -> torch.Tensor:
        """
        提取傅里叶特征用于损失计算
        
        Args:
            predictions: 模型预测结果
            
        Returns:
            torch.Tensor: 傅里叶特征张量
        """
        features = []
        
        for pred in predictions:
            # pred: [bs, H, W, 2+4*ft_coef]
            # 提取傅里叶系数部分
            fourier_coeffs = pred[..., 2:]  # [bs, H, W, 4*ft_coef]
            features.append(fourier_coeffs)
        
        return torch.cat(features, dim=1)  # 在空间维度上拼接


class FourierLoss(nn.Module):
    """
    傅里叶损失函数
    """
    
    def __init__(self, ft_coef: int = 10, lamda: float = 1.0, d0: float = 2.0):
        """
        初始化傅里叶损失
        
        Args:
            ft_coef: 傅里叶系数组数
            lamda: 形状约束权重
            d0: 频域约束参数
        """
        super().__init__()
        self.ft_coef = ft_coef
        self.lamda = lamda
        self.d0 = d0
        
    def forward(self, pred_fourier: torch.Tensor, target_fourier: torch.Tensor, 
                target_weights: torch.Tensor = None) -> torch.Tensor:
        """
        计算傅里叶损失
        
        Args:
            pred_fourier: 预测的傅里叶系数 [bs, N, 4*ft_coef]
            target_fourier: 目标的傅里叶系数 [bs, N, 4*ft_coef]
            target_weights: 目标权重 [bs, N]
            
        Returns:
            torch.Tensor: 损失值
        """
        # 形状损失：预测系数与目标系数的MSE
        shape_loss = torch.nn.functional.mse_loss(pred_fourier, target_fourier, reduction='none')
        
        if target_weights is not None:
            # 应用权重
            shape_loss = shape_loss * target_weights.unsqueeze(-1)
        
        shape_loss = shape_loss.mean()
        
        # 频域约束损失：鼓励低频成分，抑制高频噪声
        freq_loss = self._frequency_constraint_loss(pred_fourier)
        
        # 总损失
        total_loss = shape_loss + self.lamda * freq_loss
        
        return total_loss
    
    def _frequency_constraint_loss(self, fourier_coeffs: torch.Tensor) -> torch.Tensor:
        """
        频域约束损失
        
        Args:
            fourier_coeffs: 傅里叶系数 [bs, N, 4*ft_coef]
            
        Returns:
            torch.Tensor: 频域约束损失
        """
        # 将系数重新组织为 [bs, N, ft_coef, 4]
        coeffs_reshaped = fourier_coeffs.view(*fourier_coeffs.shape[:-1], -1, 4)
        
        # 计算每个频率分量的幅度
        magnitudes = torch.norm(coeffs_reshaped, dim=-1)  # [bs, N, ft_coef]
        
        # 高频惩罚：对高阶系数施加更大的惩罚
        freq_weights = torch.arange(1, self.ft_coef + 1, device=fourier_coeffs.device).float()
        freq_weights = freq_weights.view(1, 1, -1)
        
        # 频域约束损失
        freq_loss = torch.mean(magnitudes * freq_weights)
        
        return freq_loss

# 在文件末尾添加傅里叶检测损失函数

class FourierDetectionLoss(nn.Module):
    """
    傅里叶检测损失函数，集成到YOLOv8损失系统
    """
    
    def __init__(self, model, ft_coef: int = 10, lamda: float = 1.0, d0: float = 2.0, 
                 edge_weight: float = 1.0, use_gscnn: bool = True):
        """
        初始化傅里叶检测损失
        
        Args:
            model: YOLOv8模型
            ft_coef: 傅里叶系数组数
            lamda: 形状约束权重
            d0: 频域约束参数
            edge_weight: 边缘检测损失权重（降低从20到1.0）
            use_gscnn: 是否使用GSCNN损失
        """
        super().__init__()
        self.model = model
        self.ft_coef = ft_coef
        self.lamda = lamda
        self.d0 = d0
        self.edge_weight = edge_weight
        self.use_gscnn = use_gscnn and GSCNN_AVAILABLE
        
        # 傅里叶损失
        self.fourier_loss = FourierLoss(ft_coef, lamda, d0)
        
        # GSCNN边缘检测损失（权重从20降低到1.0）
        if self.use_gscnn:
            self.edge_loss = EdgeLoss(cuda=True, edge_weight=edge_weight)
            LOGGER.info(f"GSCNN损失已启用，权重设置为: {edge_weight}")
        else:
            self.edge_loss = None
            LOGGER.info("GSCNN损失未启用，使用基础损失函数")
    
    def forward(self, preds, targets):
        """
        计算傅里叶检测损失
        
        Args:
            preds: 模型预测结果
            targets: 目标标签
            
        Returns:
            dict: 损失字典
        """
        # 分离检测预测和傅里叶预测
        detect_preds = []
        fourier_preds = []
        
        for pred in preds:
            if isinstance(pred, (list, tuple)) and len(pred) == 2:
                # 傅里叶推理头的输出
                fourier_preds.append(pred[0])  # 推理结果
                detect_preds.append(pred[1])   # 训练特征
            else:
                # 普通检测头的输出
                detect_preds.append(pred)
        
        # 计算检测损失（使用原有的检测损失）
        detect_loss = self._compute_detect_loss(detect_preds, targets)
        
        # 计算傅里叶损失
        fourier_loss = self._compute_fourier_loss(fourier_preds, targets)
        
        # 计算GSCNN边缘检测损失
        edge_loss = torch.tensor(0.0, device=detect_preds[0].device)
        if self.use_gscnn and self.edge_loss is not None:
            edge_loss = self._compute_edge_loss(fourier_preds, targets)
        
        # 合并损失（GSCNN权重已从20降低到1.0）
        total_loss = detect_loss + self.lamda * fourier_loss + edge_loss
        
        return {
            'loss': total_loss,
            'detect_loss': detect_loss,
            'fourier_loss': fourier_loss,
            'edge_loss': edge_loss
        }
    
    def _compute_detect_loss(self, preds, targets):
        """计算检测损失"""
        # 这里应该调用YOLOv8原有的检测损失函数
        # 暂时返回0，实际使用时需要集成原有的损失计算
        return torch.tensor(0.0, device=preds[0].device)
    
    def _compute_fourier_loss(self, preds, targets):
        """计算傅里叶损失"""
        if not preds:
            return torch.tensor(0.0, device=targets[0].device)
        
        # 提取傅里叶特征
        fourier_features = []
        for pred in preds:
            # pred: [bs, H, W, 2+4*ft_coef]
            fourier_coeffs = pred[..., 2:]  # 提取傅里叶系数部分
            fourier_features.append(fourier_coeffs)
        
        # 合并特征
        fourier_features = torch.cat(fourier_features, dim=1)  # [bs, N, 4*ft_coef]
        
        # 生成目标傅里叶系数（这里需要根据实际标签生成）
        target_fourier = self._generate_target_fourier(targets)
        
        # 计算傅里叶损失
        loss = self.fourier_loss(fourier_features, target_fourier)
        
        return loss
    
    def _generate_target_fourier(self, targets):
        """
        根据目标标签生成傅里叶系数
        
        Args:
            targets: 目标标签 [bs, N, 6] (class, x, y, w, h, ...)
            
        Returns:
            torch.Tensor: 目标傅里叶系数
        """
        # 这里需要根据目标的边界框和轮廓信息生成傅里叶系数
        # 暂时返回零张量，实际使用时需要实现具体的生成逻辑
        batch_size = targets.shape[0] if len(targets.shape) > 1 else 1
        device = targets.device if hasattr(targets, 'device') else 'cpu'
        
        return torch.zeros(batch_size, targets.shape[1], 4 * self.ft_coef, device=device)

    def _compute_edge_loss(self, fourier_preds, targets):
        """
        计算GSCNN边缘检测损失
        
        Args:
            fourier_preds: 傅里叶预测结果
            targets: 目标标签
            
        Returns:
            torch.Tensor: 边缘检测损失值
        """
        if not fourier_preds or self.edge_loss is None:
            return torch.tensor(0.0, device=targets[0].device)
        
        edge_losses = []
        
        for pred in fourier_preds:
            # pred: [bs, H, W, 2+4*ft_coef]
            bs, H, W, _ = pred.shape
            
            # 从傅里叶系数生成边缘预测
            edge_pred = self._fourier_to_edge_prediction(pred)
            
            # 生成边缘目标（从标签生成）
            edge_target = self._generate_edge_target(targets, H, W)
            
            # 计算边缘损失
            if edge_target is not None:
                loss = self.edge_loss(edge_pred, edge_target)
                edge_losses.append(loss)
        
        if edge_losses:
            return torch.stack(edge_losses).mean()
        else:
            return torch.tensor(0.0, device=targets[0].device)
    
    def _fourier_to_edge_prediction(self, fourier_pred):
        """
        将傅里叶系数转换为边缘预测
        
        Args:
            fourier_pred: 傅里叶预测 [bs, H, W, 2+4*ft_coef]
            
        Returns:
            torch.Tensor: 边缘预测 [bs, 1, H, W]
        """
        # 提取傅里叶系数部分
        fourier_coeffs = fourier_pred[..., 2:]  # [bs, H, W, 4*ft_coef]
        
        # 将系数重新组织为 [bs, H, W, ft_coef, 4]
        coeffs_reshaped = fourier_coeffs.view(*fourier_coeffs.shape[:-1], -1, 4)
        
        # 计算系数的幅度作为边缘强度
        edge_magnitude = torch.norm(coeffs_reshaped, dim=-1)  # [bs, H, W, ft_coef]
        
        # 对所有频率分量求和得到最终边缘预测
        edge_pred = edge_magnitude.sum(dim=-1, keepdim=True)  # [bs, H, W, 1]
        
        # 转换为 [bs, 1, H, W] 格式
        edge_pred = edge_pred.permute(0, 3, 1, 2)
        
        return edge_pred
    
    def _generate_edge_target(self, targets, H, W):
        """
        从目标标签生成边缘目标
        
        Args:
            targets: 目标标签
            H, W: 图像高度和宽度
            
        Returns:
            torch.Tensor: 边缘目标 [bs, 1, H, W]
        """
        try:
            bs = targets.shape[0] if len(targets.shape) > 1 else 1
            device = targets.device if hasattr(targets, 'device') else 'cpu'
            
            # 创建边缘目标张量
            edge_target = torch.zeros(bs, 1, H, W, device=device)
            
            # 这里应该根据实际的边界框标签生成边缘
            # 暂时返回简单的边缘目标，实际使用时需要实现具体的生成逻辑
            
            return edge_target
            
        except Exception as e:
            LOGGER.warning(f"生成边缘目标失败: {e}")
            return None
