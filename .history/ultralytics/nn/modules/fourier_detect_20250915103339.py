# Ultralytics YOLO 🚀, AGPL-3.0 license
"""纯傅里叶级数检测头模块 - 基于yolov5-ft-polyiou_simple的FTInfer"""

import torch
import torch.nn as nn
import math
from typing import List, Tuple, Union, Optional
import os

try:
    from ultralytics.utils import check_version
except ImportError:
    # 如果check_version不可用，定义一个简单的版本检查函数
    def check_version(current, minimum='0.0.0'):
        """简单版本检查函数"""
        try:
            import packaging.version
            return packaging.version.parse(current) >= packaging.version.parse(minimum)
        except:
            return True  # 默认返回True以保持兼容性

class FourierDetect(nn.Module):
    """
    纯傅里叶级数检测头 - 基于yolov5-ft-polyiou_simple的FTInfer架构
    专门处理傅里叶级数系数，与标准YOLO检测头形成双检测头架构
    """
    stride = None
    
    def __init__(self, ft_coef=8, lamda=1.2, d0=0.22, anchors=(), ch=(), stride=(), 
                 inplace=True, ec=0.3):
        """
        初始化傅里叶级数检测头
        
        Args:
            ft_coef (int): 系数的组数，每组包含4个值（共4*ft_coef个通道），
                          再加上中心偏移2个通道，总长度为2+4*ft_coef
            lamda (float): 形状/频域约束等的超参数（此处仅保存，可能在外部或后处理中使用）
            d0 (float): 与lamda配套的超参数（同上，当前模块内未直接使用）
            anchors (tuple): 每个检测层的anchor尺寸，形状为List[List[ax, ay, ...]]，
                           这里在内部被reshape为(nl, na, 2)
            ch (tuple): 每个检测层输入通道数列表，对应每个层各自的卷积输入通道
            stride (tuple): 每个检测层相对于输入图像的下采样步长
                           （输出特征图每个网格对应的像素大小）
            inplace (bool): 是否在原位进行张量赋值加速
            ec (float): 对cm（系数缩放向量）的基线缩放偏置，最终缩放为ec + cm[k]
            
        张量组织：
        - 对每个检测层i，经1x1卷积后输出通道为na * (2 + 4*ft_coef)
        - 推理时重排为[bs, na, H, W, 2 + 4*ft_coef]，前2维为中心偏移量，
          其余为每组4个的系数，共ft_coef组
        """
        super().__init__()
        
        # YOLOv8兼容性处理 - 自动推导anchors
        if len(anchors) == 0:
            # YOLOv8默认每层3个anchor
            na = 3
            nl = len(ch)
            # 创建默认anchor（YOLOv8中anchor概念已弱化，但保持兼容）
            anchors = [[10, 13], [16, 30], [33, 23]] * nl
            anchors = [anchors[i:i+na*2] for i in range(0, len(anchors), na*2)]
        else:
            na = len(anchors[0]) // 2
            nl = len(anchors)
            
        self.nl = nl  # 检测层数量
        self.na = na  # 每层的anchor数量（YOLOv8中通常为1）
        self.ft_coef = ft_coef  # 系数组数（每组4个）
        self.ft_length = 2 + 4 * ft_coef  # 每个anchor的输出长度：中心2 + 系数4*ft_coef
        
        # 为每个检测层构建1x1卷积，将通道映射到na * ft_length
        self.m = nn.ModuleList(nn.Conv2d(x, self.ft_length * self.na, 1) for x in ch)
        
        # 推理时缓存：网格坐标grid和按像素缩放后的anchor展开矩阵anchor_grid
        self.grid = [torch.zeros(1)] * self.nl  # 形如[1, na, H, W, 2]
        self.anchor_grid = [torch.zeros(1)] * self.nl  # 形如[1, na, H, W, 4*ft_coef]
        
        # 注册anchors为buffer，形状(nl, na, 2)，内部以网格单位存储，后续乘以stride变为像素
        self.register_buffer('anchors', torch.tensor(anchors).float().view(self.nl, -1, 2))  # shape(nl,na,2)
        
        self.inplace = inplace  # 是否原位操作
        self.lamda = lamda      # 记录超参数（当前模块中未直接使用）
        self.d0 = d0            # 记录超参数（当前模块中未直接使用）
        
        # cm: 系数缩放向量，形状为[ft_coef]，用于对每组4个系数进行逐组缩放
        self.cm = None
        self.ec = ec            # 缩放基线偏置：最终缩放为(ec + cm[k])
        
        # 处理stride参数
        if isinstance(stride, (list, tuple)):
            self.stride = torch.tensor(stride, requires_grad=False) if len(stride) > 0 else None
        else:
            self.stride = stride
            
    def forward(self, x: List[torch.Tensor]) -> Union[List[torch.Tensor], Tuple]:
        """
        前向传播
        
        Args:
            x (List[torch.Tensor]): 多尺度特征图列表
            
        Returns:
            训练模式: List[torch.Tensor] - 原始特征图列表
            推理模式: Tuple - (解码后的预测, 原始特征图)
        """
        z = []  # 推理输出，按层收集
        
        for i in range(self.nl):
            # RKNN模型特殊处理
            if os.getenv('RKNN_model_hack', '0') != '0':
                z.append(torch.sigmoid(self.m[i](x[i])))
                continue
                
            # 1x1卷积得到每层输出，通道维为na * ft_length
            x[i] = self.m[i](x[i])  # x[i]: [bs, na*(2+4*ft_coef), H, W]
            bs, _, ny, nx = x[i].shape
            
            # 重新排列为[bs, na, H, W, 2+4*ft_coef]
            x[i] = x[i].view(bs, self.na, self.ft_length, ny, nx).permute(0, 1, 3, 4, 2).contiguous()
            
            if not self.training:  # 推理模式
                # 若特征图尺寸变化或首轮推理，构建/更新网格与anchor展开矩阵
                if self.grid[i].shape[2:4] != x[i].shape[2:4]:
                    self.grid[i], self.anchor_grid[i] = self._make_grid(nx, ny, i)
                
                y = x[i]
                
                # 将相对中心偏移量转换到像素坐标：
                # (grid + 0.5)为每个网格中心的整数坐标，叠加预测偏移，再乘stride得到绝对像素坐标
                if self.stride is not None:
                    y[..., 0:2] = (self.grid[i] + 0.5 + y[..., 0:2]) * self.stride[i]
                
                # 将4*ft_coef维的系数从"相对于anchor（网格单位）"转到"像素单位"：
                # anchor_grid[i]形状为[1, na, H, W, 4*ft_coef]，按batch维度扩展到[bs, ...]
                b = y[..., 2:].shape[0]
                anchors_coef = self.anchor_grid[i].expand(b, -1, -1, -1, -1)
                y[..., 2:] = y[..., 2:] * anchors_coef  # [bs, na, H, W, 4*ft_coef]
                
                # 系数缩放处理
                if self.cm is not None:
                    # cm: [ft_coef]，对每组4个系数进行逐组缩放，缩放因子为(ec + cm[k])
                    # 将最后一维拆成[ft_coef, 4]便于组内缩放
                    segments = y[..., 2:].reshape(*y.shape[:-1], -1, 4)  # [bs, na, H, W, ft_coef, 4]
                    scale = (self.ec + self.cm.view(1, 1, 1, 1, -1, 1))  # [1,1,1,1,ft_coef,1]
                    result = segments * scale
                    # 还原回[bs, na, H, W, 4*ft_coef]
                    y[..., 2:] = result.reshape(*y.shape[:-1], -1)
                
                z.append(y)
        
        # RKNN模型特殊处理
        if os.getenv('RKNN_model_hack', '0') != '0':
            return z
            
        # 训练阶段直接返回特征，推理阶段返回(每层解码后的y列表, 原始x列表)
        return x if self.training else (z, x)
    
    def _make_grid(self, nx=20, ny=20, i=0):
        """
        构建网格坐标和anchor展开矩阵
        
        Args:
            nx (int): 特征图宽度
            ny (int): 特征图高度
            i (int): 层索引
            
        Returns:
            grid: [1, na, ny, nx, 2] - 网格坐标
            anchor_grid: [1, na, ny, nx, 4*ft_coef] - anchor展开矩阵
        """
        d = next(self.parameters()).device  # 保持与当前模块相同的设备
        
        # torch版本兼容性处理
        if check_version(torch.__version__, '1.10.0'):  # torch>=1.10.0 meshgrid workaround
            yv, xv = torch.meshgrid([torch.arange(ny).to(d), torch.arange(nx).to(d)], indexing='ij')
        else:
            yv, xv = torch.meshgrid([torch.arange(ny).to(d), torch.arange(nx).to(d)])
            
        # yv/xv形状[ny, nx]，栈叠为[ny, nx, 2]，再扩展为[1, na, ny, nx, 2]
        # grid存储网格左上角的整数坐标（或与0.5组合得到网格中心），单位为"格"
        grid = torch.stack((xv, yv), 2).expand((1, self.na, ny, nx, 2)).float()
        
        # 将anchors（以"格"为单位）乘以stride转为像素单位，并按每组系数的4个维度展开：
        # 先reshape为[1, na, 1, 1, 2, 1]，再扩展到[1, na, ny, nx, 2, 2]，
        # 再reshape为[1, na, ny, nx, 4]，最后repeat到[1, na, ny, nx, 4*ft_coef]
        if self.stride is not None and i < len(self.stride):
            anchor_grid = (self.anchors[i].clone() * self.stride[i]) \
                .view((1, self.na, 1, 1, 2, 1)).expand((1, self.na, ny, nx, 2, 2)) \
                .reshape(1, self.na, ny, nx, -1).repeat(1, 1, 1, 1, self.ft_coef).float()
        else:
            # 如果没有stride信息，使用默认值
            anchor_grid = self.anchors[i].clone() \
                .view((1, self.na, 1, 1, 2, 1)).expand((1, self.na, ny, nx, 2, 2)) \
                .reshape(1, self.na, ny, nx, -1).repeat(1, 1, 1, 1, self.ft_coef).float()
        
        # 返回：
        #   grid:        [1, na, ny, nx, 2]
        #   anchor_grid: [1, na, ny, nx, 4*ft_coef]（每组4个，重复ft_coef次）
        return grid, anchor_grid
