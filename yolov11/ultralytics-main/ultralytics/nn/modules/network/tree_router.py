"""
 BoundaryComplexityRouter — MSDNet风格的边界复杂度路由器
======================================================

设计思路（参考 MSDNet: Multi-Scale Dense Networks for Resource Efficient Image Classification）：
  MSDNet 的核心：不同难度的样本走不同深度/分支，路由信号来自模型自身的置信度/特征，
  而非人工标签。

移植到傅里叶系数自适应选择：
  ┌─────────────────────────────────────────────────────────────────┐
  │  GT 傅里叶系数能量分布（训练时）/ 预测系数能量（推理时）           │
  │             ↓                                                   │
  │    高频能量占比 = E(阶数>simple_coef) / E(总)                    │
  │             ↓                                                   │
  │   < 阈值 → 简单分支  ft_coef=3  (14维: 2+4×3)                  │
  │   ≥ 阈值 → 复杂分支  ft_coef=9  (38维: 2+4×9)                  │
  └─────────────────────────────────────────────────────────────────┘

优点：
  - 纯数据驱动，不依赖类别标签
  - 圆形/矩形边界天然低阶能量集中 → 简单分支
  - 手指/不规则边界天然高阶能量显著 → 复杂分支
  - 推理时用预测系数自路由，无需额外参数

路由流程：
  训练时：compute_gt_complexity(gt_ft_targets) → is_complex → ft_coef → truncate
  推理时：compute_pred_complexity(predicted_ft) → is_complex → ft_coef → 选对应精度输出
"""

import torch
import torch.nn as nn


# ── 分支配置 ───────────────────────────────────────────────────────────────────
SIMPLE_FT_COEF  = 2   # 简单分支：2 阶，ft_length = 2+4×2 = 10（低频，适合圆/椭圆边界）
COMPLEX_FT_COEF = 4   # 复杂分支：4 阶，ft_length = 2+4×4 = 18（与现有.ft文件完全对齐）

# 高频能量占比阈值：超过该比例视为"复杂边界"
DEFAULT_COMPLEXITY_THRESHOLD = 0.25


class BoundaryComplexityRouter(nn.Module):
    """
    基于傅里叶系数能量分布的边界复杂度路由器（MSDNet思路移植）。

    路由不参与任何损失函数优化，是纯粹的"门控"机制：
      - 训练时用 GT 傅里叶系数的高频能量占比作为路由信号
      - 推理时用模型预测的傅里叶系数能量自路由

    Args:
        threshold:     高频能量占比阈值（默认 0.25）
        simple_coef:   简单分支阶数（默认 3）
        complex_coef:  复杂分支阶数（默认 9）
    """

    def __init__(
        self,
        threshold:    float = DEFAULT_COMPLEXITY_THRESHOLD,
        simple_coef:  int   = SIMPLE_FT_COEF,   # 默认 2 阶（10维）
        complex_coef: int   = COMPLEX_FT_COEF,  # 默认 4 阶（18维，匹配现有.ft文件）
    ):
        super().__init__()
        self.threshold    = threshold
        self.simple_coef  = simple_coef
        self.complex_coef = complex_coef

    # ─── 核心路由：能量比例计算 ────────────────────────────────────────────────

    def _complexity_ratio(self, ft_data: torch.Tensor) -> torch.Tensor:
        """
        计算傅里叶系数的高频能量占比。

        Args:
            ft_data: [N, 2 + 4*max_coef]  傅里叶系数（前2维为中心点，后4k维为系数）

        Returns:
            ratio: [N]  高频能量 / 总能量，值域 [0, 1]
        """
        if ft_data.shape[0] == 0:
            return torch.zeros(0, device=ft_data.device)

        coeffs = ft_data[:, 2:]                              # [N, 4*max_coef]
        max_coef = coeffs.shape[1] // 4
        terms    = coeffs.reshape(ft_data.shape[0], max_coef, 4)  # [N, K, 4]
        energy   = terms.pow(2).sum(-1)                      # [N, K] 每阶能量

        total_e  = energy.sum(-1).clamp(min=1e-8)            # [N]
        # 高频：阶数索引 >= simple_coef 的分量（即 k+1 > simple_coef → k >= simple_coef）
        high_e   = energy[:, self.simple_coef:].sum(-1)      # [N]
        return high_e / total_e

    def compute_gt_complexity(self, ft_targets: torch.Tensor) -> torch.Tensor:
        """
        从 GT 傅里叶系数判断边界复杂度（训练时使用，Oracle 路由）。

        Args:
            ft_targets: [N, ft_length]  GT 傅里叶系数

        Returns:
            is_complex: [N] bool tensor
        """
        ratio = self._complexity_ratio(ft_targets)
        return ratio >= self.threshold

    def compute_pred_complexity(self, ft_preds: torch.Tensor) -> torch.Tensor:
        """
        从预测傅里叶系数判断边界复杂度（推理时使用，自路由）。

        Args:
            ft_preds: [N, ft_length]  模型预测的傅里叶系数

        Returns:
            is_complex: [N] bool tensor
        """
        return self.compute_gt_complexity(ft_preds)  # 逻辑相同

    def get_ft_coef(self, is_complex: torch.Tensor) -> torch.Tensor:
        """
        将复杂度布尔张量映射到对应的 ft_coef 值。

        Returns:
            ft_coefs: [N] long tensor，值为 simple_coef 或 complex_coef
        """
        return torch.where(
            is_complex,
            torch.full_like(is_complex, self.complex_coef, dtype=torch.long),
            torch.full_like(is_complex, self.simple_coef,  dtype=torch.long),
        )

    # ─── 截断操作（对 target 和 pred 均适用）────────────────────────────────────

    def truncate_targets(
        self, ft_targets: torch.Tensor, ft_coefs: torch.Tensor
    ) -> torch.Tensor:
        """
        按路由结果截断 GT 目标的高阶项。
        简单目标 (ft_coef=3) 的阶数>3 部分置零，令模型学习预测低阶系数即可。

        Args:
            ft_targets: [N, ft_length]
            ft_coefs:   [N] long tensor

        Returns:
            masked: [N, ft_length]
        """
        if ft_targets.shape[0] == 0:
            return ft_targets
        ft_length = ft_targets.shape[1]
        masked = ft_targets.clone()
        for coef in ft_coefs.unique().tolist():
            eff_len = 2 + 4 * int(coef)
            if eff_len < ft_length:
                mask = ft_coefs == coef
                masked[mask, eff_len:] = 0.0
        return masked

    def truncate_preds(
        self, ft_preds: torch.Tensor, ft_coefs: torch.Tensor
    ) -> torch.Tensor:
        """同 truncate_targets，用于预测值。"""
        return self.truncate_targets(ft_preds, ft_coefs)

    # ─── 统计与打印 ────────────────────────────────────────────────────────────

    def print_batch_stats(self, is_complex: torch.Tensor, prefix: str = ""):
        total    = is_complex.numel()
        n_simple  = (~is_complex).sum().item()
        n_complex = is_complex.sum().item()
        bar_s = "█" * int(20 * n_simple  / max(total, 1))
        bar_c = "█" * int(20 * n_complex / max(total, 1))
        print(
            f"  🌿 {prefix}简单(3阶) {n_simple:4d} [{bar_s:<20}]  "
            f"复杂(9阶) {n_complex:4d} [{bar_c:<20}]  "
            f"阈值={self.threshold:.2f}"
        )

    def print_tree(self, **kwargs):
        """与 ClassTreeRouter 接口兼容。"""
        print("\n🌲 [BoundaryComplexityRouter] MSDNet 风格边界复杂度路由")
        print("   ─────────────────────────────────────────────────────")
        print(f"   ├── 简单分支  ft_coef={self.simple_coef}  →  ft_length={2+4*self.simple_coef}维 "
              f"（高频能量占比 < {self.threshold:.0%}）")
        print(f"   │    └── 示例: 圆形安全帽、椭圆护目镜、规则矩形区域")
        print(f"   └── 复杂分支  ft_coef={self.complex_coef}  →  ft_length={2+4*self.complex_coef}维 "
              f"（高频能量占比 ≥ {self.threshold:.0%}）")
        print(f"        └── 示例: 手套手指、背心褶皱、不规则遮挡边界")
        print("   ─────────────────────────────────────────────────────")
        print(f"   路由信号: GT 傅里叶系数高频能量占比（训练时 Oracle 路由）")
        print(f"             预测系数能量占比（推理时 Self 路由，无需额外参数）\n")
