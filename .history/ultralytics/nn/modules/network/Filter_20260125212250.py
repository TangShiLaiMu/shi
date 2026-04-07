
import argparse
import sys, os
from copy import deepcopy
from pathlib import Path

import pkg_resources as pkg
import torch
import torch.nn as nn
FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
# ROOT = ROOT.relative_to(Path.cwd())  # relative

# from models.common import *
# from models.experimental import *
# from utils.autoanchor import check_anchor_order
# from utils.general import LOGGER, check_version, check_yaml, make_divisible, print_args
# from utils.plots import feature_visualization
# from utils.torch_utils import (copy_attr, fuse_conv_and_bn, initialize_weights, model_info, scale_img, select_device,
#                                time_sync)
# from torchsummary import summary

try:
    import thop  # for FLOPs computation
except ImportError:
    thop = None
    

def check_version(current='0.0.0', minimum='0.0.0', name='version ', pinned=False, hard=False):
    # Check version vs. required version
    current, minimum = (pkg.parse_version(x) for x in (current, minimum))
    result = (current == minimum) if pinned else (current >= minimum)  # bool
    if hard:  # assert min requirements met
        assert result, f'{name}{minimum} required by YOLOv5, but {name}{current} is currently installed'
    else:
        return result



class FTInfer(nn.Module):
    stride=None
    def __init__(self, nc=80, ft_coef=4, ch=(), lamda=1.2, d0=2.2, inplace=True, ec=0.3):
        '''
        FTInfer模块用于傅里叶系数目标检测输出（方案C：匹配同步 + anchor保留）。
        
        参数说明：
        nc: 类别数（与标准Detect保持一致，此处暂不使用）
        ft_coef: 傅里叶系数的项数（每个目标输出多少组傅里叶系数）
        ch: 每个检测层的输入通道数列表（由parse_model自动传递，放在后面）
        lamda: 损失函数中傅里叶项的权重参数
        d0: 损失函数中用于归一化的参数
        inplace: 是否原地操作
        ec: 傅里叶系数缩放因子
        
        🎯 方案C：匹配同步 + anchor保留
        - ✅ na=3（保留anchor提供尺度先验）
        - ✅ 损失函数中共享TAL的grid位置
        - ✅ 在TAL选定的grid上，从na=3中选最佳anchor
        - ✅ 消除匹配不一致，同时保留尺度信息
        
        🔧 注意：参数顺序已调整为兼容parse_model的传参方式
        YAML中: [nc, ft_coef] → parse_model添加ch → 最终: (nc, ft_coef, ch=[...])
        '''
        super().__init__()
        self.nc = nc  # 类别数（保持与Detect一致）
        self.nl = len(ch)  # 检测层数（从通道数自动计算）
        self.na = 3  # 🎯 关键：na=3（保留anchor尺度先验）
        self.ft_coef = ft_coef  # 傅里叶系数项数
        self.ft_length = 2 + 4 * ft_coef  # 每个目标的输出长度：2（中心点）+4*项数（傅里叶系数）
        
        # ✅ 添加reg_max属性以与Detect头兼容（用于v8DetectionLoss初始化）
        # FTInfer不使用DFL，所以设置为1（与不使用DFL的Detect一致）
        self.reg_max = 1
        
        # 🎯 真实Anchor（从数据集K-means聚类，na=3）
        # 格式：[nl=3, na*2=6] (网格单位)
        self.anchors = torch.tensor([
            # P3层 (stride=8): 小物体
            [3.06, 4.41,  5.45, 4.70,  4.64, 8.42],
            # P4层 (stride=16): 中物体
            [2.99, 6.18,  4.78, 4.88,  3.87, 8.78],
            # P5层 (stride=32): 大物体
            [3.65, 5.50,  5.65, 9.17,  10.85, 12.57]
        ]).float()  # [nl, na*2]
        
        # 注册为buffer
        self.register_buffer('anchors_buffer', self.anchors.view(self.nl, -1, 2))  # [nl, na, 2]
        
        # 每个检测层用1x1卷积输出 [batch, na*ft_length, H, W]
        self.m = nn.ModuleList(nn.Conv2d(x, self.ft_length * self.na, 1) for x in ch)
        self.grid = [torch.zeros(1)] * self.nl  # 存储每层的网格坐标（推理用）
        self.anchor_grid = [torch.zeros(1)] * self.nl  # 存储anchor的[w,w,h,h]矩阵（推理用）
        self.inplace = inplace  # 是否原地操作
        self.lamda = lamda      # 损失函数权重
        self.d0 = d0            # 损失归一化参数
        
        # 🔧 关键修复：初始化cm权重（YOLOv5-FT风格）
        # 低阶权重大：cm[0]=1.0, cm[1]=0.5, cm[2]=0.33...
        self.cm = torch.tensor(
            [1.0 / (i + 1) for i in range(ft_coef)],
            dtype=torch.float32
        )
        self.register_buffer('cm_buffer', self.cm)
        print(f"✅ [FTInfer] cm权重已初始化: {self.cm.tolist()}")
        
        self.ec = ec            # 傅里叶系数缩放因子
        self.stride = torch.zeros(self.nl)  # 步长在构建过程中自动计算
        
        # 🔧 添加训练参数（供损失函数读取）
        self.n_loop = 8  # 旋转不变性循环次数
        # Fourier loss权重：针对小值系数（0.001-0.02）大幅提高
        # 诊断结果：ft_coeffs均值仅0.003，需要大幅提高权重以产生可见影响
        self.ft_xy_weight = 25.0   # XY损失权重 (大幅提高50倍)
        self.ft_coef_weight = 1.0  # 系数损失权重 (大幅提高25倍)
        # 预期：对于系数~0.01，loss~0.0001，权重×1.0后 = 0.0001
        #       Detection loss~3.76，占比 = (0.25 + 0.0001)/3.76 ≈ 6.6%

    def forward(self, x):
        """
        前向推理函数（na=3，方案C：匹配同步 + anchor保留）。
        输入：
            x: list，包含每个检测层的特征图 [batch, ch, H, W]
        输出：
            训练时：返回原始预测列表 [bs, na, ny, nx, ft_length]
            推理时：返回 (解码输出, 原始预测) 元组
        
        🎯 方案C关键：
        - na=3：保留anchor尺度信息
        - 损失函数中使用TAL的grid位置
        - 在TAL选定的grid上，从na=3中选最佳anchor
        """
        raw_preds = []  # 存储原始预测（训练用）
        inference_preds = []  # 存储推理解码输出（推理用）
        
        for i in range(self.nl):
            # 兼容RKNN模型hack，直接sigmoid输出
            if os.getenv('RKNN_model_hack', '0') != '0':
                raw_preds.append(torch.sigmoid(self.m[i](x[i])))
                continue
                
            # 1x1卷积，输出 [batch, na*ft_length, H, W]
            xi = self.m[i](x[i])
            bs, _, ny, nx = xi.shape  # 获取batch、特征图高宽
            
            # 重排为 [bs, na, ft_length, ny, nx] → [bs, na, ny, nx, ft_length]
            xi = xi.view(bs, self.na, self.ft_length, ny, nx).permute(0, 1, 3, 4, 2).contiguous()
            # 现在 xi: [bs, na, ny, nx, ft_length]
            
            # 💡 不使用Tanh激活！
            # 原因：网络会自己通过反向传播调整输出范围
            # Tanh约束反而限制了表达能力（results19实验证明）
            
            # 保存原始预测（训练用）
            raw_preds.append(xi)
            
            # 推理模式：应用Anchor缩放
            if not self.training:
                # 生成或更新grid和anchor_grid
                if self.grid[i].shape[2:4] != (ny, nx):
                    self.grid[i], self.anchor_grid[i] = self._make_grid(nx, ny, i)
                
                # 确保在正确设备上
                self.grid[i] = self.grid[i].to(xi.device)
                self.anchor_grid[i] = self.anchor_grid[i].to(xi.device)
                
                y = xi.clone()  # [bs, na, ny, nx, ft_length]
                
                # 安全获取stride
                if len(self.stride) != self.nl:
                    default_strides = torch.tensor([8.0, 16.0, 32.0], device=xi.device)
                    stride_i = default_strides[i] if i < len(default_strides) else 8.0
                else:
                    stride_i = self.stride[i].to(xi.device) if isinstance(self.stride[i], torch.Tensor) else self.stride[i]
                
                # 中心点解码：(grid + 0.5 + offset) * stride
                y[..., 0:2] = (self.grid[i] + 0.5 + y[..., 0:2]) * stride_i
                
                # 系数缩放：相对系数 × Anchor = 绝对系数
                y[..., 2:] = y[..., 2:] * self.anchor_grid[i]
                
                # 可选：应用cm归一化
                if self.cm is not None:
                    cm_device = self.cm.to(y.device)  # 🔧 确保设备一致
                    segments = y[..., 2:].reshape(*y.shape[:-1], -1, 4)  # [bs, na, ny, nx, ft_coef, 4]
                    scale = (self.ec + cm_device.view(1, 1, 1, 1, -1, 1))  # [1, 1, 1, 1, ft_coef, 1]
                    result = segments * scale
                    y[..., 2:] = result.reshape(*y.shape[:-1], -1)
                
                inference_preds.append(y)
                
        # RKNN hack模式直接返回
        if os.getenv('RKNN_model_hack', '0') != '0':
            return raw_preds
        
        # 统一返回格式
        # 训练：返回原始预测列表 [bs, na, ny, nx, ft_length]
        # 推理：返回 (解码输出, 原始预测) 元组
        return raw_preds if self.training else (inference_preds, raw_preds)

    def _make_grid(self, nx=20, ny=20, i=0):
        """
        生成特征图的网格坐标和Anchor矩阵（na=3，方案C）。
        输入：
            nx, ny: 特征图宽高
            i: 检测层索引
        输出：
            grid: 网格坐标 [1, na, ny, nx, 2]
            anchor_grid: Anchor的[w,w,h,h]矩阵 [1, na, ny, nx, 4*ft_coef]
        """
        d = next(self.parameters()).device  # 获取当前设备
        
        # 生成网格坐标
        if check_version(torch.__version__, '1.10.0'):
            yv, xv = torch.meshgrid([torch.arange(ny).to(d), torch.arange(nx).to(d)], indexing='ij')
        else:
            yv, xv = torch.meshgrid([torch.arange(ny).to(d), torch.arange(nx).to(d)])
        # grid: [ny, nx, 2] → [1, na, ny, nx, 2]
        grid = torch.stack((xv, yv), 2).expand((1, self.na, ny, nx, 2)).float()
        
        # 安全获取stride
        if len(self.stride) != self.nl:
            default_strides = torch.tensor([8.0, 16.0, 32.0], device=d)
            stride_i = default_strides[i] if i < len(default_strides) else 8.0
        else:
            stride_i = self.stride[i].to(d) if isinstance(self.stride[i], torch.Tensor) else self.stride[i]
        
        # 生成anchor_grid（na=3）
        anchors_layer = self.anchors_buffer[i].clone().to(d) * stride_i  # [na, 2]
        
        # 构造[w,w,h,h]模式，并重复ft_coef次
        anchor_grid = anchors_layer.view(1, self.na, 1, 1, 2, 1) \
            .expand(1, self.na, ny, nx, 2, 2) \
            .reshape(1, self.na, ny, nx, 4) \
            .repeat(1, 1, 1, 1, self.ft_coef).float()
        
        return grid, anchor_grid
    
    def bias_init(self):
        """
        初始化FT推理头的偏置（na=3，方案C）
        """
        import math
        print(f"🔧 初始化FTInfer偏置，检测层数: {self.nl}, Anchor数: {self.na}")
        
        # 为每个检测层的1x1卷积初始化偏置
        for i, conv in enumerate(self.m):
            if hasattr(conv, 'bias') and conv.bias is not None:
                b = conv.bias.data  # [na * ft_length]
                # 重塑为 [na, ft_length]
                b = b.view(self.na, self.ft_length)
                
                # 对每个anchor
                for j in range(self.na):
                    # 前2个值是中心偏移，初始化为0
                    b[j, :2].fill_(0.0)
                    # 后面的值是傅里叶系数，初始化为小的正值
                    b[j, 2:].fill_(0.01)
                
                # 展平回原shape
                conv.bias.data = b.view(-1)
                print(f"  层 {i}: {self.na}个anchor × {self.ft_length}维, 中心偏移=0, FT系数=0.01")
        
        print(f"✅ FTInfer偏置初始化完成 (na={self.na})")
