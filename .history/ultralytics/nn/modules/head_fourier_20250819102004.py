# Ultralytics YOLO 🚀, AGPL-3.0 license
"""傅里叶推理头模块，用于YOLOv8的傅里叶检测功能"""

import torch
import torch.nn as nn
from typing import List, Tuple
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import check_version


class FourierInfer(nn.Module):
    """
    YOLOv8 傅里叶推理头（Fourier Transform Inference Head）
    
    基于YOLOv5的FTInfer类，用于预测物体的傅里叶系数，实现轮廓拟合和遮挡检测
    """
    
    def __init__(self, ft_coef: int, lamda: float, d0: float, anchors: List, ch: List, 
                 stride: List, inplace: bool = True, ec: float = 0.3):
        """
        初始化傅里叶推理头
        
        Args:
            ft_coef: 傅里叶系数的组数，每组包含4个值
            lamda: 形状/频域约束超参数
            d0: 与lamda配套的超参数
            anchors: 每个检测层的anchor尺寸
            ch: 每个检测层输入通道数列表
            stride: 每个检测层的下采样步长
            inplace: 是否原位操作
            ec: 系数缩放基线偏置
        """
        super().__init__()
        self.nl = len(anchors)  # 检测层数量
        self.na = len(anchors[0]) // 2  # 每层的anchor数量
        self.ft_coef = ft_coef  # 系数组数
        self.ft_length = 2 + 4 * ft_coef  # 每个anchor的输出长度：中心2 + 系数4*ft_coef
        
        # 为每个检测层构建1x1卷积
        self.m = nn.ModuleList(nn.Conv2d(x, self.ft_length * self.na, 1) for x in ch)
        
        # 推理时缓存
        self.grid = [torch.zeros(1)] * self.nl
        self.anchor_grid = [torch.zeros(1)] * self.nl
        
        # 注册anchors为buffer
        self.register_buffer('anchors', torch.tensor(anchors).float().view(self.nl, -1, 2))
        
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
            x[i] = self.m[i](x[i])  # [bs, na*(2+4*ft_coef), H, W]
            bs, _, ny, nx = x[i].shape
            
            # 重新排列为 [bs, na, H, W, 2+4*ft_coef]
            x[i] = x[i].view(bs, self.na, self.ft_length, ny, nx).permute(0, 1, 3, 4, 2).contiguous()
            
            if not self.training:
                # 构建网格和anchor展开矩阵
                if self.grid[i].shape[2:4] != x[i].shape[2:4]:
                    self.grid[i], self.anchor_grid[i] = self._make_grid(nx, ny, i)

                y = x[i]
                
                # 将相对中心偏移量转换到像素坐标
                y[..., 0:2] = (self.grid[i] + 0.5 + y[..., 0:2]) * self.stride[i]
                
                # 将系数从网格单位转到像素单位
                b = y[..., 2:].shape[0]
                anchors_coef = self.anchor_grid[i].expand(b, -1, -1, -1, -1)
                y[..., 2:] = y[..., 2:] * anchors_coef

                # 应用系数缩放
                if self.cm is not None:
                    segments = y[..., 2:].reshape(*y.shape[:-1], -1, 4)
                    scale = (self.ec + self.cm.view(1, 1, 1, 1, -1, 1))
                    result = segments * scale
                    y[..., 2:] = result.reshape(*y.shape[:-1], -1)

                z.append(y)
        
        return x if self.training else (z, x)

    def _make_grid(self, nx=20, ny=20, i=0):
        """构建网格和anchor展开矩阵"""
        d = next(self.parameters()).device
        
        if check_version(torch.__version__, '1.10.0'):
            yv, xv = torch.meshgrid([torch.arange(ny).to(d), torch.arange(nx).to(d)], indexing='ij')
        else:
            yv, xv = torch.meshgrid([torch.arange(ny).to(d), torch.arange(nx).to(d)])
        
        # 网格坐标
        grid = torch.stack((xv, yv), 2).expand((1, self.na, ny, nx, 2)).float()
        
        # anchor展开矩阵
        anchor_grid = (self.anchors[i].clone() * self.stride[i]) \
            .view((1, self.na, 1, 1, 2, 1)).expand((1, self.na, ny, nx, 2, 2)) \
            .reshape(1, self.na, ny, nx, -1).repeat(1, 1, 1, 1, self.ft_coef).float()
        
        return grid, anchor_grid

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
            # pred: [bs, na, H, W, 2+4*ft_coef]
            bs, na, H, W, _ = pred.shape
            
            for b in range(bs):
                for a in range(na):
                    for h in range(H):
                        for w in range(W):
                            # 提取中心坐标和傅里叶系数
                            center = pred[b, a, h, w, :2].cpu().numpy()
                            fourier_coeffs = pred[b, a, h, w, 2:].cpu().numpy()
                            
                            # 组合为完整的傅里叶系数
                            full_coeffs = np.concatenate([center, fourier_coeffs])
                            coeffs_list.append(full_coeffs)
        
        return coeffs_list
