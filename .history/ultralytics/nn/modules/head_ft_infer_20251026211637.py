# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
FT推理检测头模块 - 用于旋转目标检测的傅里叶变换系数预测
基于yolov5-ft-polyiou_simple的FTInfer实现
"""

import torch
import torch.nn as nn
import math
from typing import List, Tuple, Optional
from ultralytics.utils.checks import check_version

class FTInfer(nn.Module):
    """
    FT 系数推理头（Fourier Transform Inference Head）
    用于预测旋转边界框的傅里叶变换系数
    
    参数说明：
    - ft_coef: 系数的组数，每组包含 4 个值（共 4*ft_coef 个通道），再加上中心偏移 2 个通道
    - lamda: 形状/频域约束等的超参数
    - d0: 与 lamda 配套的超参数
    - ec: 对 cm（系数缩放向量）的基线缩放偏置
    """
    
    stride = None  # strides computed during build
    dynamic = False  # force grid reconstruction
    export = False  # export mode
    
    def __init__(self, ft_coef=4, lamda=1.0, d0=2.0, ch=(), ec=0.3):
        """
        初始化FT推理头
        
        Args:
            ft_coef (int): 傅里叶系数组数，每组4个值
            lamda (float): 形状约束超参数
            d0 (float): 配套超参数
            ch (tuple): 输入特征图通道列表
            ec (float): 系数缩放基线偏置
        """
        super().__init__()
        
        self.nl = len(ch)  # 检测层数量
        self.ft_coef = ft_coef  # 系数组数（每组 4 个）
        self.ft_length = 2 + 4 * ft_coef  # 每个anchor的输出长度：中心偏移2 + 系数4*ft_coef
        self.lamda = lamda  # 记录超参数
        self.d0 = d0  # 记录超参数
        self.ec = ec  # 缩放基线偏置
        
        # 为每个检测层构建卷积层
        self.m = nn.ModuleList(nn.Conv2d(x, self.ft_length, 1) for x in ch)
        
        # 推理时缓存：网格坐标
        self.grid = [torch.zeros(1)] * self.nl
        
        # 系数缩放向量，形状为 [ft_coef]
        self.cm = None
        
    def forward(self, x):
        """前向传播"""
        z = []  # 推理输出
        
        for i in range(self.nl):
            # 1x1 卷积得到FT系数预测
            x[i] = self.m[i](x[i])  # x[i]: [bs, ft_length, H, W]
            bs, _, ny, nx = x[i].shape
            
            if self.training:
                # 训练时直接返回原始预测
                pass
            else:
                # 推理时进行坐标变换
                if self.grid[i].shape[2:4] != x[i].shape[2:4] or self.dynamic:
                    self.grid[i] = self._make_grid(nx, ny, i)
                
                # 重新排列为 [bs, H, W, ft_length]
                y = x[i].sigmoid()  # 应用sigmoid激活
                y = y.permute(0, 2, 3, 1).contiguous()  # [bs, H, W, ft_length]
                
                # 处理中心偏移量 (前2个通道)
                if hasattr(self, 'stride'):
                    # 将网格坐标加上预测偏移，转换为像素坐标
                    xy = (self.grid[i] + y[..., :2]) * self.stride[i]
                    y = torch.cat((xy, y[..., 2:]), dim=-1)
                
                # 应用系数缩放（如果设置了cm）
                if self.cm is not None:
                    # 对每组4个系数进行逐组缩放
                    coef_part = y[..., 2:]  # [bs, H, W, 4*ft_coef]
                    coef_reshaped = coef_part.reshape(*y.shape[:-1], self.ft_coef, 4)  # [bs, H, W, ft_coef, 4]
                    
                    # 应用缩放因子
                    scale = (self.ec + self.cm.view(1, 1, 1, -1, 1))  # [1, 1, 1, ft_coef, 1]
                    coef_scaled = coef_reshaped * scale
                    
                    # 恢复形状
                    coef_final = coef_scaled.reshape(*y.shape[:-1], -1)  # [bs, H, W, 4*ft_coef]
                    y = torch.cat((y[..., :2], coef_final), dim=-1)
                
                z.append(y)
        
        return x if self.training else z
    
    def _make_grid(self, nx=20, ny=20, i=0):
        """创建网格坐标"""
        d = next(self.parameters()).device
        t = next(self.parameters()).dtype
        
        if check_version(torch.__version__, '1.10.0'):
            yv, xv = torch.meshgrid(torch.arange(ny, device=d, dtype=t), 
                                   torch.arange(nx, device=d, dtype=t), 
                                   indexing='ij')
        else:
            yv, xv = torch.meshgrid(torch.arange(ny, device=d, dtype=t),
                                   torch.arange(nx, device=d, dtype=t))
        
        grid = torch.stack((xv, yv), 2).expand((1, ny, nx, 2))
        return grid
    
    def bias_init(self):
        """初始化偏置"""
        # 参考YOLOv8的偏置初始化方法
        for a, b in zip(self.m, [8.0, 4.0, 2.0]):  # 不同层使用不同的初始化
            a.bias.data[:2] += math.log(8 / (640 / b) ** 2)  # 中心偏移的初始化
            # 系数部分使用较小的初始值
            a.bias.data[2:] += math.log(0.1 / (self.ft_coef * 4))


class FTLoss(nn.Module):
    """
    FT损失函数
    用于训练旋转目标检测的傅里叶系数
    """
    
    def __init__(self, ft_coef=4, lamda=1.0, d0=2.0):
        super().__init__()
        self.ft_coef = ft_coef
        self.lamda = lamda
        self.d0 = d0
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCEWithLogitsLoss()
        
    def forward(self, preds, targets):
        """
        计算FT损失
        
        Args:
            preds: 预测的FT系数 [bs, H, W, 2+4*ft_coef]
            targets: 目标FT系数 [bs, H, W, 2+4*ft_coef]
        """
        # 分别计算中心偏移损失和系数损失
        center_loss = self.mse_loss(preds[..., :2], targets[..., :2])
        coef_loss = self.mse_loss(preds[..., 2:], targets[..., 2:])
        
        # 添加正则化项
        coef_reg = torch.mean(torch.abs(preds[..., 2:]))
        
        total_loss = center_loss + self.lamda * coef_loss + self.d0 * coef_reg
        
        return total_loss, {
            'center_loss': center_loss,
            'coef_loss': coef_loss, 
            'coef_reg': coef_reg,
            'total_ft_loss': total_loss
        }
