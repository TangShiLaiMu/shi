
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
    stride = None

    def __init__(self, nc=80, ft_coef=4, ch=(), lamda=1.2, d0=2.2, inplace=True, ec=0.3):
        """
        FTInfer —— anchor-free 傅里叶轮廓预测头（v5 重构）

        核心改动（相比旧版 na=3）：
          ① na = 1：每个 grid cell 只输出 1 个预测，与 Detect 的 TAL anchor-free 完全对齐，
             消除了 3x 位置扩展带来的梯度冲突与匹配歧义。
          ② SEGate 门控：每尺度一个轻量 Squeeze-and-Excitation 模块，作用于 1×1 Conv 之前，
             自适应地过滤来自 EdgeFusion 的噪声通道，加强有效边缘特征的权重。
          ③ 保留 anchors_buffer（虚拟值 1.0）以保持与 ImprovedFourierLoss 的接口兼容。

        YAML 参数顺序（parse_model 自动追加 ch）：
          [nc, ft_coef] → __init__(nc, ft_coef, ch=[...])
        """
        super().__init__()
        self.nc        = nc
        self.nl        = len(ch)
        self.na        = 1          # anchor-free，与 Detect 的 TAL 位置空间完全一致
        self.ft_coef   = ft_coef
        self.ft_length = 2 + 4 * ft_coef   # xy(2) + coef(4*ft_coef)
        self.reg_max   = 1          # 与 v8DetectionLoss 初始化接口兼容

        # ── 虚拟 anchor buffer（保持损失函数接口兼容，na=1 时归一化因子 =1 无影响）──
        dummy_anchors = torch.ones(self.nl, 1, 2)   # [nl, 1, 2], all 1.0
        self.register_buffer('anchors_buffer', dummy_anchors)

        # ── SEGate 门控：Squeeze-and-Excitation，每尺度独立 ──────────────────
        # AdaptiveAvgPool → Linear → SiLU → Linear → Sigmoid → channel-wise multiply
        self.gates = nn.ModuleList(
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(c, max(c // 16, 4)),
                nn.SiLU(),
                nn.Linear(max(c // 16, 4), c),
                nn.Sigmoid(),
            )
            for c in ch
        )

        # ── 1×1 Conv，anchor-free 输出 ft_length 个通道 ──────────────────────
        self.m = nn.ModuleList(nn.Conv2d(c, self.ft_length, 1) for c in ch)

        # grid 缓存（推理时用）
        self.grid = [torch.zeros(1)] * self.nl

        self.inplace = inplace
        self.lamda   = lamda
        self.d0      = d0
        self.ec      = ec
        self.stride  = torch.zeros(self.nl)

        # cm 权重（低阶系数权重更大，loop_loss 用）
        self.cm = torch.tensor([1.0 / (i + 1) for i in range(ft_coef)], dtype=torch.float32)
        self.register_buffer('cm_buffer', self.cm)
        print(f"✅ [FTInfer v5] na=1 anchor-free + SEGate，ft_coef={ft_coef}，cm={self.cm.tolist()}")

        # 训练参数（供损失函数读取）
        self.n_loop        = 8
        self.ft_xy_weight  = 1.0
        self.ft_coef_weight= 1.0
        self.use_router    = True   # 外部可设为 False 禁用树形路由

    def forward(self, x):
        """
        前向推理（v5 anchor-free + SEGate）。

        输入:  x[i] = [bs, ch_i, H_i, W_i]
        输出:
          训练: raw_preds[i] = [bs, 1, H_i, W_i, ft_length]  （na=1，保持 5D 与损失函数兼容）
          推理: (inference_preds, raw_preds)
        """
        raw_preds = []
        inference_preds = []

        for i in range(self.nl):
            feat = x[i]   # [bs, ch_i, H, W]

            # ── SEGate 通道注意力 ──────────────────────────────────────────────
            gate_w = self.gates[i](feat)                     # [bs, ch_i]
            gate_w = gate_w.view(feat.shape[0], feat.shape[1], 1, 1)
            feat   = feat * gate_w                            # 通道加权

            # ── 1×1 Conv → [bs, ft_length, H, W] ────────────────────────────
            xi = self.m[i](feat)
            bs, _, ny, nx = xi.shape

            # 重排为 [bs, 1, H, W, ft_length]，保持与损失函数期望的 5D 格式一致
            xi = xi.view(bs, 1, self.ft_length, ny, nx).permute(0, 1, 3, 4, 2).contiguous()

            raw_preds.append(xi)

            # ── 推理解码 ──────────────────────────────────────────────────────
            if not self.training:
                if self.grid[i].shape[2:4] != (ny, nx):
                    self.grid[i] = self._make_grid(nx, ny).to(xi.device)  # [1,1,H,W,2]
                else:
                    self.grid[i] = self.grid[i].to(xi.device)

                stride_i = (
                    self.stride[i].to(xi.device)
                    if isinstance(self.stride[i], torch.Tensor)
                    else torch.tensor(self.stride[i], device=xi.device)
                )
                y = xi.clone()  # [bs, 1, H, W, ft_length]
                # 中心点解码（anchor-free：直接 grid+offset，乘以 stride）
                y[..., :2] = (self.grid[i] + 0.5 + y[..., :2]) * stride_i
                # 傅里叶系数保持相对值（推理时由后处理结合 bbox 尺度恢复）
                inference_preds.append(y)

        return raw_preds if self.training else (inference_preds, raw_preds)

    def _make_grid(self, nx=20, ny=20):
        """生成 [1, 1, H, W, 2] 的 grid 坐标（anchor-free，na=1）。"""
        d = next(self.parameters()).device
        if check_version(torch.__version__, '1.10.0'):
            yv, xv = torch.meshgrid(torch.arange(ny, device=d),
                                    torch.arange(nx, device=d), indexing='ij')
        else:
            yv, xv = torch.meshgrid(torch.arange(ny, device=d),
                                    torch.arange(nx, device=d))
        # [1, 1, H, W, 2]：最后一维是 (x, y)
        return torch.stack((xv, yv), dim=-1).view(1, 1, ny, nx, 2).float()

    def bias_init(self):
        """初始化 FTInfer 的 1×1 Conv 偏置（anchor-free，na=1）。"""
        for conv in self.m:
            if hasattr(conv, 'bias') and conv.bias is not None:
                b = conv.bias.data  # [ft_length]
                b[:2].fill_(0.0)    # 中心点偏移初始为 0
                b[2:].fill_(0.01)   # 傅里叶系数初始为小正值
