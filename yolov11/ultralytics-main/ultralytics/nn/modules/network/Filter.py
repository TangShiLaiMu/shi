
import argparse
import sys, os
from copy import deepcopy
from pathlib import Path

import pkg_resources as pkg
import torch
import torch.nn as nn
import torch.nn.functional as F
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
        # ── gain_ft 修复后的权重说明 ────────────────────────────────────────────
        # _compute_fourier_loss_unified 现在会将系数目标乘以 grid_size（20~80），
        # 等效于原版 YOLOv5-FT 的 t_ft * gain_ft，使梯度量级与原版对齐。
        # 因此权重调小（原版: ft_infer_coef=0.01，gain_ft×anchor≈40~160）:
        #   ft_coef_weight = 0.05  ← 对应 gain_ft 放大后约等于 0.05×40 = 2.0 有效贡献
        #   ft_xy_weight   = 1.0   ← xy 未放大，适当降低
        self.n_loop        = 8
        # 【权重策略】对齐历史有效区间（results(9): ft_total~0.09, 比例~1%，从头训练正常收敛）
        # 实测：ft_xy_loss≈0.035, ft_coef_loss≈0.70（gain_ft 已放大目标~14×）
        # 目标：ft_total ≈ 0.09，比例 ~1%（Detection早期≈8.5）
        # 计算：ft_xy×0.5 + ft_coef×0.08 = 0.018 + 0.056 = 0.074 → 0.074/8.5 ≈ 0.87% ✓
        # 注意：绝不超过 results(9) 验证过的安全区间（ft_total<0.12）
        self.ft_xy_weight  = 0.5   # 2×：xy 量小(~0.035)，小幅提升
        self.ft_coef_weight= 0.08  # 8×：coef 有 gain_ft 放大，等效旧版 0.08/14≈0.006，安全
        self.use_router    = False  # 统一用 4 阶预测
        # 梯度停止 → 禁用：小权重本身就是安全阀，梯度停止会使 Backbone 感知不到形状，失去 Fourier 对检测的改善效果
        self.stop_gradient = False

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
            # 梯度隔离：阻止 Fourier 梯度回传到共享 Neck（层17/20/23）
            # 正确截断位置：FTInfer 输入端，使 Conv24/25/26 + FTInfer 参数仍可被 Fourier 梯度更新
            feat = x[i].detach() if (self.training and self.stop_gradient) else x[i]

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


# ─────────────────────────────────────────────────────────────────────────────
# FTInferSolo：FTInfer 独立检测头（继承 Detect，添加 Fourier 分支）
# ─────────────────────────────────────────────────────────────────────────────

class FTInferSolo(nn.Module):
    """
    FTInfer 独立检测头 —— 继承 Detect（DFL+cls），同时添加 SEGate + Fourier 分支。

    设计要点：
      ① 继承 Detect 的 cv2(bbox-DFL) 和 cv3(cls) 分支 → 输出格式与 Detect 完全兼容，
         无需修改 v8DetectionLoss / ImprovedFourierDetectionLoss 的检测部分。
      ② 新增 SEGate + ft 分支（Fourier 轮廓预测）→ 与损失函数中的 FTInfer 部分对接。
      ③ 训练输出: (det_list, ft_list)
           det_list[i] = [bs, reg_max*4+nc, H, W]  （与 Detect.forward 训练输出完全一致）
           ft_list[i]  = [bs, 1, H, W, ft_length]  （与 FTInfer 训练输出完全一致）
         tasks.py 的 _forward_once 将两者展开为 [det×3, ft×3]，传入损失函数。

    YAML 参数：[nc, ft_coef] → __init__(nc, ft_coef, ch=[...])
    """

    # 继承 Detect 的类属性
    dynamic = False
    export  = False
    format  = None
    end2end = False
    max_det = 300
    shape   = None
    anchors = torch.empty(0)
    strides = torch.empty(0)
    legacy  = False
    xyxy    = False

    def __init__(self, nc=7, ft_coef=4, ch=()):
        super().__init__()

        # ── 从 Detect 复制 bbox+cls 分支（保持输出格式完全一致）──────────────
        try:
            from ultralytics.nn.modules.conv import Conv, DWConv
            from ultralytics.nn.modules.head import DFL
            _has_dw = True
        except ImportError:
            from torch.nn import Conv2d
            _has_dw = False

        self.nc      = nc
        self.nl      = len(ch)
        self.reg_max = 16
        self.no      = nc + self.reg_max * 4
        self.stride  = torch.zeros(self.nl)

        c2 = max(16, ch[0] // 4, self.reg_max * 4)
        c3 = max(ch[0], min(nc, 100))

        if _has_dw:
            # 与官方 Detect 完全相同的 cv2/cv3 结构
            self.cv2 = nn.ModuleList(
                nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1))
                for x in ch
            )
            self.cv3 = nn.ModuleList(
                nn.Sequential(
                    nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                    nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                    nn.Conv2d(c3, nc, 1),
                )
                for x in ch
            )
            self.dfl = DFL(self.reg_max)
        else:
            # 降级版本
            self.cv2 = nn.ModuleList(
                nn.Sequential(
                    nn.Conv2d(x, c2, 3, padding=1), nn.BatchNorm2d(c2), nn.SiLU(),
                    nn.Conv2d(c2, c2, 3, padding=1), nn.BatchNorm2d(c2), nn.SiLU(),
                    nn.Conv2d(c2, 4 * self.reg_max, 1)
                ) for x in ch
            )
            self.cv3 = nn.ModuleList(
                nn.Sequential(
                    nn.Conv2d(x, c3, 3, padding=1), nn.BatchNorm2d(c3), nn.SiLU(),
                    nn.Conv2d(c3, c3, 3, padding=1), nn.BatchNorm2d(c3), nn.SiLU(),
                    nn.Conv2d(c3, nc, 1)
                ) for x in ch
            )
            self.dfl = nn.Identity()

        # ── SEGate：每尺度一个通道注意力（仅作用于 Fourier 分支）─────────────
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

        # ── Fourier 分支：1×1 Conv → ft_length 通道 ──────────────────────
        self.ft_coef   = ft_coef
        self.ft_length = 2 + 4 * ft_coef
        self.m = nn.ModuleList(nn.Conv2d(c, self.ft_length, 1) for c in ch)

        # ── Fourier 辅助参数 ──────────────────────────────────────────────
        self.ft_xy_weight   = 4.0
        self.ft_coef_weight = 12.0
        self.use_router     = False
        self.n_loop         = 8
        self.na             = 1
        self.cm = torch.tensor([1.0 / (i + 1) for i in range(ft_coef)], dtype=torch.float32)
        self.register_buffer('cm_buffer', self.cm)
        # 虚拟 anchor buffer（保持 ImprovedFourierDetectionLoss 接口兼容）
        self.register_buffer('anchors_buffer', torch.ones(self.nl, 1, 2))

        print(f"✅ [FTInferSolo] nc={nc}, ft_coef={ft_coef}, reg_max={self.reg_max}, "
              f"ft_xy_weight={self.ft_xy_weight}, ft_coef_weight={self.ft_coef_weight}")

    # ── 推理辅助：与 Detect._inference 兼容 ──────────────────────────────
    def _inference(self, x):
        """复用 Detect 的推理解码，需要先 import。"""
        try:
            from ultralytics.nn.modules.head import Detect as _Detect
            # 临时挂载必要属性
            self.__class__._inference = _Detect._inference
            return _Detect._inference(self, x)
        except Exception:
            # 最简后备：直接 cat 输出
            shape = x[0].shape
            x_cat = torch.cat([xi.view(shape[0], self.no, -1) for xi in x], 2)
            return x_cat

    # ── 前向传播 ──────────────────────────────────────────────────────────
    def forward(self, x):
        """
        训练: 返回 (det_list, ft_list)
          det_list[i] = [bs, reg_max*4+nc, H_i, W_i]  ← 与 Detect 训练输出完全一致
          ft_list[i]  = [bs, 1, H_i, W_i, ft_length]  ← 与 FTInfer 训练输出完全一致
        推理: 返回 (inference_preds, (det_list, ft_list))
        """
        det_list = []
        ft_list  = []

        for i in range(self.nl):
            feat = x[i]   # [bs, C, H, W]

            # ── 检测分支（使用原始特征，不加 SEGate，保持 Detect 质量）───
            det_i = torch.cat([self.cv2[i](feat), self.cv3[i](feat)], dim=1)
            det_list.append(det_i)

            # ── Fourier 分支（SEGate 增强后）──────────────────────────────
            gw = self.gates[i](feat).view(feat.shape[0], feat.shape[1], 1, 1)
            feat_g = feat * gw
            ft_raw = self.m[i](feat_g)            # [bs, ft_length, H, W]
            bs, _, ny, nx = ft_raw.shape
            ft_5d  = ft_raw.view(bs, 1, self.ft_length, ny, nx).permute(0, 1, 3, 4, 2).contiguous()
            ft_list.append(ft_5d)

        if self.training:
            return det_list, ft_list

        # 推理：复用 Detect 的解码逻辑
        y = self._inference(det_list)
        return (y, (det_list, ft_list)) if not self.export else y

    def bias_init(self):
        """初始化 Fourier 分支偏置；cv2/cv3 偏置由 Detect 标准流程处理。"""
        for conv in self.m:
            if hasattr(conv, 'bias') and conv.bias is not None:
                b = conv.bias.data
                b[:2].fill_(0.0)
                b[2:].fill_(0.01)
