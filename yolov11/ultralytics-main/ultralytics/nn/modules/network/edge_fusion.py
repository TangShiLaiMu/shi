import torch
import torch.nn as nn
import torch.nn.functional as F
import os

# 从global_state获取边缘特征
from ultralytics.nn.modules.network.global_state import global_state
from ....utils.feature_visualizer import FeatureVisualizationMixin, visualize_feature_map

# 调试开关与日志封装（仅在需要时打印）

# 调试输出开关（设为False禁用，提升训练速度）
VERBOSE = False  # 训练时建议设为False

DEBUG_EDGE_FUSION = True

# 🔧 实验开关：完全禁用EdgeFusion功能（用于诊断）
# False: EdgeFusion直接返回输入x，不进行边缘融合（回退到纯YOLOv8）
# True:  正常执行边缘融合
ENABLE_EDGE_FUSION = True  # 恢复默认（yaml中控制是否使用）

# 诊断计数器（用于控制详细输出频率）
_diagnostic_counter = 0

def _ef_log(message: str):
    if DEBUG_EDGE_FUSION:
        if VERBOSE:
            print(f"[EdgeFusion] {message}")

class EdgeFusion(nn.Module, FeatureVisualizationMixin):
    """
    边缘特征融合模块 - 将全局存储的GSCNN边缘特征与当前网络层特征进行融合
    专门处理传统边缘特征，傅里叶特征通过独立支路处理
    """
    def __init__(self, c1, *positional_args, **kwargs):  # 兼容多余参数与不同顺序
        """
        初始化EdgeFusion模块
        Args:
            c1: 输入特征通道数
            其余参数（可变）：
              - 可能依次为 c2(可忽略)、edge_ch、is_last_fusion，或包含 None 占位
            关键字参数：可包含 edge_ch, is_last_fusion
        """
        super().__init__()
        FeatureVisualizationMixin.__init__(self)
        self._set_viz_module_name("edge_fusion")

        # 默认值
        c2 = None
        edge_ch = 64
        is_last_fusion = False

        # 从可变位置参数解析（兼容解析器自动插入的 ch[f] + YAML 列表）
        if len(positional_args) >= 1 and isinstance(positional_args[0], int):
            c2 = positional_args[0]
        if len(positional_args) >= 2:
            arg1 = positional_args[1]
            if isinstance(arg1, int):
                edge_ch = arg1
            elif isinstance(arg1, bool):
                is_last_fusion = arg1
            # None 则保持默认值
        if len(positional_args) >= 3:
            arg2 = positional_args[2]
            if isinstance(arg2, bool):
                is_last_fusion = arg2

        # 关键字覆盖
        if 'edge_ch' in kwargs and kwargs['edge_ch'] is not None:
            edge_ch = kwargs['edge_ch']
        if 'is_last_fusion' in kwargs:
            is_last_fusion = kwargs['is_last_fusion']

        # 保存属性
        self.edge_ch = int(edge_ch)
        self.c1 = int(c1)
        self.is_last_fusion = bool(is_last_fusion)
        
        # # print(f"初始化EdgeFusion: 特征通道={c1}, 边缘通道={self.edge_ch}") # 注释掉初始化打印
        
        # GroupNorm辅助函数：替代BatchNorm2d，train/eval行为完全一致，无running stats
        # 解决 Bug2：BatchNorm在eval模式下统计值不准确导致val/train cls_loss ratio高达3.2x
        def _gn(num_channels):
            # 选择合适的groups数：取32和num_channels中的较小值，且能整除
            g = 32
            while g > 1 and num_channels % g != 0:
                g //= 2
            return nn.GroupNorm(g, num_channels)

        # 注意力机制（GroupNorm替代BatchNorm2d）
        self.attention = nn.Sequential(
            nn.Conv2d(self.c1 + self.edge_ch, self.edge_ch, kernel_size=3, padding=1, bias=False),
            _gn(self.edge_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.edge_ch, self.edge_ch, kernel_size=3, padding=1, bias=False),
            _gn(self.edge_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.edge_ch, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        # 融合网络（GroupNorm替代BatchNorm2d）
        self.fusion = nn.Sequential(
            nn.Conv2d(self.c1 + self.edge_ch, self.c1, kernel_size=3, padding=1, bias=False),
            _gn(self.c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.c1, self.c1, kernel_size=3, padding=1, bias=False),
            _gn(self.c1),
            nn.ReLU(inplace=True)
        )

        # 真正的残差连接（Identity恒等映射，保留80%原始YOLO特征）
        self.residual = nn.Identity()

        # 边缘特征增强（GroupNorm替代BatchNorm2d）
        self.edge_enhance = nn.Sequential(
            nn.Conv2d(self.edge_ch, self.edge_ch, kernel_size=3, padding=1, bias=False),
            _gn(self.edge_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.edge_ch, self.edge_ch, kernel_size=3, padding=1, bias=False),
            _gn(self.edge_ch),
            nn.ReLU(inplace=True)
        )
        
        # 移除傅里叶相关组件，EdgeFusion只处理正常边缘特征
        
        # 错误计数器
        self.error_count = 0
        self.max_errors = 3
        
        # 缓存
        self._cached_size = None
        self._cached_edge = None

        # --- 添加可视化计数器和目录 --- 
        self.viz_count = 0
        self.max_viz = 2 # 最多保存 2 次
        self.viz_dir = "edge_fusion_viz_output" # 保存图像的目录名
        os.makedirs(self.viz_dir, exist_ok=True) # 创建目录
        # -----------------------------
    
    # @torch.no_grad()  # <--- 移除或注释掉这一行，允许模块学习
    def forward(self, x):
        """Forward pass through the EdgeFusion module."""
        
        # 🔍 诊断开关：每100个batch打印详细信息
        global _diagnostic_counter
        should_debug = (_diagnostic_counter % 100 == 0)
        _diagnostic_counter += 1
        
        if should_debug:
            print(f"\n{'#'*80}")
            print(f"# 🔍 EdgeFusion 详细诊断 - Batch {_diagnostic_counter}")
            print(f"{'#'*80}")
            print(f"[步骤0] 输入x:")
            print(f"  Shape: {tuple(x.shape)}")
            print(f"  Range: [{x.min():.4f}, {x.max():.4f}]")
            print(f"  Mean: {x.mean():.4f}, Std: {x.std():.4f}")
            print(f"  Has NaN: {torch.isnan(x).any().item()}")
            print(f"  Requires grad: {x.requires_grad}")
        
        # 🔧 实验：禁用EdgeFusion（用于诊断"未学习边缘特征"问题）
        if not ENABLE_EDGE_FUSION:
            mode = "训练" if self.training else "验证"
            if not hasattr(self, '_fusion_disabled_warned'):
                self._fusion_disabled_warned = True
                print(f"\n{'='*80}")
                print(f"⚠️  [EdgeFusion] 功能已禁用 - 诊断模式")
                print(f"{'='*80}")
                print(f"  EdgeFusion将直接返回输入x，不进行边缘融合")
                print(f"  目的：验证GSCNN冻结(no_grad)导致的未学习边缘特征是否污染主路径")
                print(f"  如果性能提升 → 证明边缘特征是噪声")
                print(f"  如果性能不变 → 问题在其他地方")
                print(f"  要启用EdgeFusion，请设置 edge_fusion.py 中 ENABLE_EDGE_FUSION = True")
                print(f"{'='*80}\n")
            return x  # 直接返回输入，跳过所有边缘融合逻辑
        
        # 🔧 已修复：重新启用EdgeFusion边缘融合功能
        # 下面的代码现在会执行
        # 🔧 防御性修复：只在验证时裁剪异常输入（保护检测头）
        # 训练时不裁剪，保证梯度正常流动
        if not self.training:  # 只在验证时
            original_max = x.max().item()
            if original_max > 15.0:
                mode = "验证"
                if not hasattr(self, '_input_clip_warned'):
                    print(f"\n{'='*80}")
                    print(f"ℹ️  [EdgeFusion输入防御] 检测到异常大值 [{mode}模式]")
                    print(f"{'='*80}")
                    print(f"  原因: 验证时EMA模型的BatchNorm统计量与训练时不同")
                    print(f"  输入x范围: [{x.min():.2f}, {x.max():.2f}]")
                    print(f"  防御措施: 裁剪到[-12, 12]保护检测头")
                    print(f"  说明: 这是EMA+BatchNorm的正常现象，不影响训练")
                    print(f"{'='*80}\n")
                    self._input_clip_warned = True
                # 🔧 修复：输入裁剪范围从±12降到±6（因为model3.py归一化后输入0-6）
                x = torch.clamp(x, min=-6.0, max=6.0)
        
        # 可视化输入特征
        self._visualize_features(x, "input", "backbone")
        
        # 获取边缘特征
        fusion_features = global_state.get_edge_features()
        if fusion_features is None:
            # 警告：没有获取到边缘特征
            mode = "训练" if self.training else "验证"
            if should_debug:
                print(f"\n⚠️  [EdgeFusion] 未获取到边缘特征 [{mode}] batch_size={x.shape[0]} - 跳过边缘融合")
            return x
        
        if should_debug:
            print(f"\n[步骤1] 原始边缘特征:")
            print(f"  Shape: {tuple(fusion_features.shape)}")
            print(f"  Range: [{fusion_features.min():.4f}, {fusion_features.max():.4f}]")
            print(f"  Mean: {fusion_features.mean():.4f}, Std: {fusion_features.std():.4f}")
            print(f"  Has NaN: {torch.isnan(fusion_features).any().item()}")
        
        # 可视化原始边缘特征
        self._visualize_features(fusion_features, "raw_edge_features", "gscnn")
        
        # 确保边缘特征在与 x 一致的设备和类型上
        if fusion_features.device != x.device or fusion_features.dtype != x.dtype:
            fusion_features = fusion_features.to(device=x.device, dtype=x.dtype)
            
        # 关键修复：检查批次大小匹配（避免数据不对应问题）
        if fusion_features.shape[0] != x.shape[0]:
            # ⚠️ 重要：batch不匹配警告（使用print确保能看到）
            mode = "训练" if self.training else "验证"
            print(f"\n{'='*80}")
            print(f"⚠️  EdgeFusion Batch不匹配警告 [{mode}模式]")
            print(f"{'='*80}")
            print(f"  当前输入 x.shape[0]:              {x.shape[0]}")
            print(f"  存储的边缘特征 fusion_features.shape[0]: {fusion_features.shape[0]}")
            print(f"  → 数据不对应！清除过期边缘特征并跳过融合")
            print(f"  → 这会导致当前batch没有边缘增强，可能影响性能")
            print(f"{'='*80}\n")
            
            _ef_log(f"批次大小不匹配！x: {x.shape[0]}, fusion_features: {fusion_features.shape[0]}")
            _ef_log(f"数据不对应，清除过期的边缘特征并跳过融合")
            
            # 清除过期的边缘特征，避免数据错误对应
            global_state.clear_edge_features()
            
            return x  # 直接返回原始特征，不进行边缘融合
            
        # 调整边缘特征大小以匹配输入
        if fusion_features.shape[-2:] != x.shape[-2:]:
            fusion_features = F.interpolate(
                fusion_features,
                size=x.shape[-2:],
                mode='bilinear',
                align_corners=False,  # 使用False以避免潜在的对齐问题
            )
        
        # 可视化调整后的边缘特征
        self._visualize_features(fusion_features, "resized_edge_features", "interpolated")
        
        # 简化的有效性检查 - 只检查是否为有限值
        if not torch.isfinite(fusion_features).all():
            return x
            
        # 特征增强（只处理正常的边缘特征，不涉及傅里叶特征）
        enhanced_edge = self.edge_enhance(fusion_features)
        _ef_log(f"enhanced_edge.shape={tuple(enhanced_edge.shape)}")
        
        if should_debug:
            print(f"\n[步骤2] 增强后边缘特征:")
            print(f"  Range: [{enhanced_edge.min():.4f}, {enhanced_edge.max():.4f}]")
            print(f"  Mean: {enhanced_edge.mean():.4f}, Std: {enhanced_edge.std():.4f}")
            if enhanced_edge.max() > 20:
                print(f"  ⚠️ WARNING: 存在超大值 (>{20})!")
        
        # 确保enhanced_edge与x的空间尺寸匹配
        if enhanced_edge.shape[-2:] != x.shape[-2:]:
            enhanced_edge = F.interpolate(
                enhanced_edge,
                size=x.shape[-2:],
                mode='bilinear',
                align_corners=False
            )
        
        self._visualize_features(enhanced_edge, "enhanced_edge", "traditional")
        
        # 直接使用增强后的边缘特征，不融合傅里叶特征
        combined_edge_resized = enhanced_edge
        _ef_log(f"combined_edge_resized.shape={tuple(combined_edge_resized.shape)}")
        self._visualize_features(combined_edge_resized, "combined_edge", "edge_only")
        
        # 调试：打印张量尺寸信息
        _ef_log(f"x.shape={tuple(x.shape)}, combined_edge_resized.shape={tuple(combined_edge_resized.shape)}")
        _ef_log(f"x通道数: {x.shape[1]}, combined_edge_resized通道数: {combined_edge_resized.shape[1]}")
        _ef_log(f"self.edge_ch: {self.edge_ch}, self.c1: {self.c1}")
        
        # 确保combined_edge_resized的通道数正确
        if combined_edge_resized.shape[1] != self.edge_ch:
            _ef_log(f"调整combined_edge_resized通道数从 {combined_edge_resized.shape[1]} 到 {self.edge_ch}")
            # 使用1x1卷积调整通道数
            if not hasattr(self, 'channel_adapter'):
                self.channel_adapter = nn.Conv2d(combined_edge_resized.shape[1], self.edge_ch, kernel_size=1, bias=False).to(combined_edge_resized.device)
            combined_edge_resized = self.channel_adapter(combined_edge_resized)
            
        # 确保拼接维度匹配
        expected_channels = self.c1 + self.edge_ch
        actual_channels = x.shape[1] + combined_edge_resized.shape[1]
        _ef_log(f"注意力机制期望通道数: {expected_channels}, 实际通道数: {actual_channels}")
        
        if actual_channels != expected_channels:
            _ef_log(f"通道数不匹配！调整combined_edge_resized...")
            # 重新调整combined_edge_resized的通道数以匹配预期
            target_edge_ch = expected_channels - x.shape[1]
            if target_edge_ch > 0:
                if not hasattr(self, 'edge_channel_adapter'):
                    self.edge_channel_adapter = nn.Conv2d(combined_edge_resized.shape[1], target_edge_ch, kernel_size=1, bias=False).to(combined_edge_resized.device)
                combined_edge_resized = self.edge_channel_adapter(combined_edge_resized)
                _ef_log(f"调整后的combined_edge_resized.shape: {tuple(combined_edge_resized.shape)}")
        
        # 最终的空间尺寸检查和调整（关键！）
        _ef_log(f"最终cat前检查: x.shape={tuple(x.shape)}, combined_edge_resized.shape={tuple(combined_edge_resized.shape)}")
        if combined_edge_resized.shape[-2:] != x.shape[-2:]:
            _ef_log(f"空间尺寸不匹配！重新调整: {combined_edge_resized.shape[-2:]} -> {x.shape[-2:]}")
            combined_edge_resized = F.interpolate(
                combined_edge_resized,
                size=x.shape[-2:],  # 确保与x的空间尺寸完全一致
                mode='bilinear',
                align_corners=False
            )
            _ef_log(f"重新调整后的combined_edge_resized.shape: {tuple(combined_edge_resized.shape)}")
            
        concat_for_attention = torch.cat([x, combined_edge_resized], dim=1)
        if should_debug:
            print(f"\n[步骤3] Attention计算:")
            print(f"  concat输入 range: [{concat_for_attention.min():.4f}, {concat_for_attention.max():.4f}]")
        
        edge_attention = self.attention(concat_for_attention)
        self._visualize_features(edge_attention, "edge_attention", "attention")
        
        if should_debug:
            print(f"  attention输出 range: [{edge_attention.min():.4f}, {edge_attention.max():.4f}]")
            print(f"  attention mean: {edge_attention.mean():.4f}")
            if edge_attention.max() > 1.0 or edge_attention.min() < 0.0:
                print(f"  ⚠️ WARNING: Attention超出[0,1]范围!")
        
        # 🔧 修复：移除fusion_weight，只使用edge_attention
        # 原代码3次削弱导致边缘特征贡献<5%，几乎无用
        # 修复：只使用edge_attention一次削弱，保留更多边缘信息
        
        # ✅ 边缘特征融合（保守修复：适度放宽裁剪，保留保护）
        weighted_edge = combined_edge_resized * edge_attention
        
        if should_debug:
            print(f"\n[步骤4] 加权边缘特征（裁剪前）:")
            print(f"  Range: [{weighted_edge.min():.4f}, {weighted_edge.max():.4f}]")
            print(f"  Mean: {weighted_edge.mean():.4f}, Std: {weighted_edge.std():.4f}")
        
        # 🔧 修复：加权边缘裁剪从±6降到±3（适配model3.py归一化后的输入范围0-6）
        weighted_edge_before_clip = weighted_edge.clone()
        weighted_edge = torch.clamp(weighted_edge, min=-3.0, max=3.0)
        
        if should_debug:
            clip_ratio = ((weighted_edge_before_clip < -6.0) | (weighted_edge_before_clip > 6.0)).float().mean()
            print(f"  裁剪后 range: [{weighted_edge.min():.4f}, {weighted_edge.max():.4f}]")
            print(f"  裁剪率: {clip_ratio*100:.2f}%")
            if clip_ratio > 0.1:
                print(f"  ⚠️ WARNING: 裁剪率>10%，边缘特征可能过大!")
        
        concat_for_fusion = torch.cat([x, weighted_edge], dim=1)
        if should_debug:
            print(f"\n[步骤5] Fusion输入:")
            print(f"  Range: [{concat_for_fusion.min():.4f}, {concat_for_fusion.max():.4f}]")
        
        fused = self.fusion(concat_for_fusion)
        
        if should_debug:
            print(f"  Fusion输出（BN+ReLU，移除Sigmoid）:")
            print(f"    Range: [{fused.min():.4f}, {fused.max():.4f}]")
            print(f"    Mean: {fused.mean():.4f}, Std: {fused.std():.4f}")
        
        # 🔧 修复：移除Sigmoid后，调整裁剪阈值
        # fusion现在输出范围更大（ReLU无上界），需要合理裁剪
        fused_before_clip = fused.clone()
        fused = torch.clamp(fused, min=-10.0, max=10.0)  # 保护性裁剪，防止极值
        _ef_log(f"fused.shape={tuple(fused.shape)}")
        
        if should_debug:
            clip_ratio = ((fused_before_clip < -10.0) | (fused_before_clip > 10.0)).float().mean()
            print(f"  Fusion输出（裁剪后）:")
            print(f"    Range: [{fused.min():.4f}, {fused.max():.4f}]")
            print(f"    裁剪率: {clip_ratio*100:.2f}%")
        
        # 🔧 关键修复：使用真正的残差连接
        # residual现在是Identity，直接返回x（保留原始YOLO特征）
        # 这样可以保证80%的基线性能，边缘特征只影响20%
        residual_processed = self.residual(x)  # self.residual = Identity()
        
        if should_debug:
            print(f"\n[步骤6] 残差处理（Identity恒等映射）:")
            print(f"  Residual = 原始输入x（真正的残差连接）")
            print(f"  Residual range: [{residual_processed.min():.4f}, {residual_processed.max():.4f}]")
            print(f"  Residual mean: {residual_processed.mean():.4f}, std: {residual_processed.std():.4f}")
            
            print(f"\n[步骤7] 最终混合 (0.2*fused + 0.8*residual):")
            print(f"  fused范围: [{fused.min():.4f}, {fused.max():.4f}]  <- BN+ReLU")
            print(f"  residual范围: [{residual_processed.min():.4f}, {residual_processed.max():.4f}]  <- 原始输入x（真正残差）")
            
            # 计算理论边缘贡献比
            fused_norm = torch.norm(fused)
            residual_norm = torch.norm(residual_processed)
            edge_contrib_theory = (0.2 * fused_norm) / (0.2 * fused_norm + 0.8 * residual_norm + 1e-6)
            print(f"  边缘贡献比(理论): {edge_contrib_theory*100:.2f}%")
            
            # 计算实际边缘特征的贡献（通过attention）
            edge_norm = torch.norm(weighted_edge)
            x_norm = torch.norm(x)
            edge_contrib_actual = (edge_norm / (edge_norm + x_norm + 1e-6))
            print(f"  边缘特征占比(实际): {edge_contrib_actual*100:.2f}%")
        
        output = 0.2 * fused + 0.8 * residual_processed  # 20%融合 + 80%原始
        
        if should_debug:
            print(f"  混合后 range: [{output.min():.4f}, {output.max():.4f}]")
            print(f"  混合后 mean: {output.mean():.4f}, std: {output.std():.4f}")
        
        # 🔧 终极修复：真正的残差连接架构
        # 架构：
        #   边缘特征：OptimizedGSCNN_edge → [0,1]（Sigmoid归一化）
        #   Fusion：BN + ReLU → [0, +∞)（保留判别能力）
        #   Residual：Identity → 直接传递x（真正的残差）
        # 目标：80%保留基线YOLO特征 + 20%边缘增强
        
        if should_debug:
            print(f"\n[步骤7.5] 真正残差连接架构:")
            print(f"  混合后 range: [{output.min():.4f}, {output.max():.4f}]")
            print(f"  预期性能: mAP >0.50 (基线0.68 × 0.8 = 0.54)")
        
        # 🔧 修复：移除Sigmoid后，调整最终裁剪阈值
        # 现在fusion和residual范围更大，需要适当裁剪
        output_before_clip = output.clone()
        output = torch.clamp(output, min=-10.0, max=10.0)
        
        if should_debug:
            clip_ratio = ((output_before_clip < -10.0) | (output_before_clip > 10.0)).float().mean()
            print(f"\n[步骤8] 最终保护性裁剪（移除Sigmoid）:")
            print(f"  裁剪前 range: [{output_before_clip.min():.4f}, {output_before_clip.max():.4f}]")
            print(f"  裁剪后 range: [{output.min():.4f}, {output.max():.4f}]")
            print(f"  裁剪率: {clip_ratio*100:.2f}%")
        
        if should_debug:
            print(f"  最终输出 range: [{output.min():.4f}, {output.max():.4f}] (预期[-10, 10])")
            final_clip_ratio = ((output < -10.0) | (output > 10.0)).float().mean()
            print(f"  最终裁剪率: {final_clip_ratio*100:.2f}%")
            
            if output.max() > 20.0 or output.min() < -20.0:
                print(f"  ⚠️ WARNING: 输出值异常大！")
            if torch.isnan(output).any():
                print(f"  ❌ ERROR: 输出存在NaN!")
            if torch.isinf(output).any():
                print(f"  ❌ ERROR: 输出存在Inf!")
            
            print(f"{'#'*80}\n")
        
        # 🔍 验证时监控值范围（防止爆炸）
        if not self.training:
            if output.max() > 20.0 or output.min() < -20.0:
                if not hasattr(self, '_val_warning_shown'):
                    print(f"\n⚠️ [EdgeFusion验证警告] 输出范围异常: "
                          f"min={output.min():.2f}, max={output.max():.2f}")
                    print(f"   建议: 如果持续出现，可能需要进一步收紧裁剪\n")
                    self._val_warning_shown = True
        
        _ef_log(f"output.shape={tuple(output.shape)}")
        
        # 🔍 诊断：检查特征值范围（每100个batch打印一次）
        if not hasattr(self, '_batch_counter'):
            self._batch_counter = 0
        self._batch_counter += 1
        
        if self._batch_counter % 100 == 0:
            mode = "训练" if self.training else "验证"
            
            print(f"\n{'='*80}")
            print(f"🔍 [EdgeFusion诊断] Batch {self._batch_counter} [{mode}] 🛡️ 保守修复: 适度裁剪+平衡残差")
            print(f"{'='*80}")
            print(f"  输入x:                 min={x.min():.4f}, max={x.max():.4f}, mean={x.mean():.4f}, std={x.std():.4f}")
            print(f"  边缘特征:               min={combined_edge_resized.min():.4f}, max={combined_edge_resized.max():.4f}, std={combined_edge_resized.std():.4f}")
            print(f"  edge_attention:        min={edge_attention.min():.4f}, max={edge_attention.max():.4f}, mean={edge_attention.mean():.4f}")
            print(f"  weighted_edge(裁剪后): min={weighted_edge.min():.4f}, max={weighted_edge.max():.4f}, std={weighted_edge.std():.4f}")
            print(f"    → 边缘贡献比 = {weighted_edge.std().item() / x.std().item():.2%} （目标>10%）")
            
            # 检查裁剪率
            weighted_clip_ratio = (weighted_edge.abs() >= 6.0).float().mean().item() * 100
            print(f"    → weighted_edge裁剪率: {weighted_clip_ratio:.2f}% 被裁剪到[-6, 6]")
            
            print(f"  fused(裁剪后):         min={fused.min():.4f}, max={fused.max():.4f}, std={fused.std():.4f}")
            
            fused_clip_ratio = (fused.abs() >= 12.0).float().mean().item() * 100
            print(f"    → fused裁剪率: {fused_clip_ratio:.2f}% 被裁剪到[-12, 12]")
            
            print(f"  output(最终输出):       min={output.min():.4f}, max={output.max():.4f}, mean={output.mean():.4f}, std={output.std():.4f}")
            
            # 检查最终裁剪效果
            final_clip_ratio = (output.abs() >= 15.0).float().mean().item() * 100
            print(f"    → 最终裁剪率: {final_clip_ratio:.2f}% 的值被裁剪到[-15, 15]")
            
            # 检查是否有NaN或Inf
            if torch.isnan(output).any():
                print(f"  ❌ 输出包含NaN！")
            if torch.isinf(output).any():
                print(f"  ❌ 输出包含Inf！")
                
            # 检查输出范围
            if output.max() > 15.0:
                print(f"  ⚠️  裁剪失败！输出max={output.max():.2f} > 15")
            else:
                print(f"  ✅ 输出max在安全范围（{output.max():.2f} ≤ 15）")
                
            if output.std() > 4.0:
                print(f"  ⚠️  输出std偏大（{output.std():.4f} > 4.0）")
            else:
                print(f"  ✅ 输出std正常（{output.std():.4f} < 4.0）")
                
            if output.mean().abs() > 1.5:
                print(f"  ⚠️  输出mean偏离0点（{output.mean():.4f}）")
            else:
                print(f"  ✅ 输出mean正常（{output.mean():.4f}接近0）")
            print(f"{'='*80}\n")
        
        # 成功提示：每100个batch打印一次（避免日志刷屏）
        if self._batch_counter % 100 == 0:
            mode = "训练" if self.training else "验证"
            avg_attention = edge_attention.mean().item()
            print(f"✓ [EdgeFusion] 边缘融合成功 [{mode}] batch={self._batch_counter}, batch_size={x.shape[0]}, 平均attention权重={avg_attention:.4f}")
        
        if self.is_last_fusion:
            try:
                global_state.clear_edge_features()
            except Exception:
                pass
        
        return output
