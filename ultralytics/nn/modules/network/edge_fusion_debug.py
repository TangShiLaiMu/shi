# EdgeFusion 详细诊断版本
# 在关键步骤添加print来追踪数值问题

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.network.global_state import global_state

# 诊断计数器
_debug_counter = 0

def debug_tensor(name, tensor, step):
    """详细的tensor诊断"""
    print(f"\n{'='*80}")
    print(f"🔍 [{step}] {name}")
    print(f"{'='*80}")
    print(f"  Shape: {tuple(tensor.shape)}")
    print(f"  Dtype: {tensor.dtype}")
    print(f"  Device: {tensor.device}")
    print(f"  Range: [{tensor.min():.4f}, {tensor.max():.4f}]")
    print(f"  Mean: {tensor.mean():.4f}")
    print(f"  Std: {tensor.std():.4f}")
    print(f"  Has NaN: {torch.isnan(tensor).any().item()}")
    print(f"  Has Inf: {torch.isinf(tensor).any().item()}")
    print(f"  Requires grad: {tensor.requires_grad}")
    if tensor.requires_grad and tensor.grad is not None:
        print(f"  Grad range: [{tensor.grad.min():.4f}, {tensor.grad.max():.4f}]")
    
    # 检查异常值
    if tensor.max() > 50:
        print(f"  ⚠️ WARNING: 存在超大值 (>{50})!")
    if tensor.min() < -50:
        print(f"  ⚠️ WARNING: 存在超小值 (<{-50})!")
    if torch.isnan(tensor).any():
        print(f"  ❌ ERROR: 存在NaN!")
    if torch.isinf(tensor).any():
        print(f"  ❌ ERROR: 存在Inf!")

class EdgeFusionDebug(nn.Module):
    """带详细诊断的EdgeFusion"""
    
    def __init__(self, c1, *args, **kwargs):
        super().__init__()
        
        # 保存基本参数
        self.c1 = c1
        self.edge_ch = 128
        
        print(f"\n{'='*80}")
        print(f"🔧 初始化 EdgeFusionDebug")
        print(f"{'='*80}")
        print(f"  输入通道(c1): {c1}")
        print(f"  边缘通道: {self.edge_ch}")
        
        # 边缘增强模块
        self.edge_enhance = nn.Sequential(
            nn.Conv2d(self.edge_ch, self.edge_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.edge_ch),
            nn.ReLU(inplace=True),
        )
        
        # Attention机制
        self.attention = nn.Sequential(
            nn.Conv2d(self.c1 + self.edge_ch, self.edge_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.edge_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.edge_ch, self.edge_ch, 1, bias=False),
            nn.Sigmoid()
        )
        
        # 融合模块
        self.fusion = nn.Sequential(
            nn.Conv2d(self.c1 + self.edge_ch, self.c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.c1),
            nn.ReLU(inplace=True),
        )
        
        # 残差模块
        self.residual = nn.Sequential(
            nn.Conv2d(self.c1, self.c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.c1),
            nn.ReLU(inplace=True)
        )
        
        # 输出BatchNorm
        self.output_norm = nn.BatchNorm2d(self.c1)
        
        print(f"✅ EdgeFusionDebug 初始化完成")
    
    def forward(self, x):
        global _debug_counter
        _debug_counter += 1
        
        # 每100个batch打印一次详细诊断
        should_debug = (_debug_counter % 100 == 0)
        
        if should_debug:
            print(f"\n{'#'*80}")
            print(f"# EdgeFusion Forward Pass #{_debug_counter}")
            print(f"{'#'*80}")
            debug_tensor("输入x", x, "步骤0")
        
        # 步骤1: 获取边缘特征
        edge_features = global_state.get_edge_features()
        
        if edge_features is None:
            if should_debug:
                print(f"\n⚠️ 未获取到边缘特征，直接返回输入")
            return x
        
        if should_debug:
            debug_tensor("原始边缘特征", edge_features, "步骤1")
        
        # 步骤2: 检查batch匹配
        if edge_features.shape[0] != x.shape[0]:
            if should_debug:
                print(f"\n❌ Batch不匹配: edge={edge_features.shape[0]}, x={x.shape[0]}")
            return x
        
        # 步骤3: 调整边缘特征大小
        if edge_features.shape[-2:] != x.shape[-2:]:
            if should_debug:
                print(f"\n🔄 调整边缘特征尺寸: {edge_features.shape[-2:]} -> {x.shape[-2:]}")
            edge_features = F.interpolate(
                edge_features, size=x.shape[-2:],
                mode='bilinear', align_corners=False
            )
            if should_debug:
                debug_tensor("调整后边缘特征", edge_features, "步骤3")
        
        # 步骤4: 边缘增强
        enhanced_edge = self.edge_enhance(edge_features)
        if should_debug:
            debug_tensor("增强后边缘", enhanced_edge, "步骤4")
        
        # 步骤5: Attention计算
        concat_for_attention = torch.cat([x, enhanced_edge], dim=1)
        if should_debug:
            debug_tensor("Attention输入", concat_for_attention, "步骤5a")
        
        edge_attention = self.attention(concat_for_attention)
        if should_debug:
            debug_tensor("Attention权重", edge_attention, "步骤5b")
            print(f"  Attention统计: min={edge_attention.min():.4f}, max={edge_attention.max():.4f}, mean={edge_attention.mean():.4f}")
        
        # 步骤6: 加权边缘特征
        weighted_edge = enhanced_edge * edge_attention
        if should_debug:
            debug_tensor("加权边缘(裁剪前)", weighted_edge, "步骤6a")
        
        # 裁剪
        weighted_edge = torch.clamp(weighted_edge, min=-6.0, max=6.0)
        if should_debug:
            debug_tensor("加权边缘(裁剪后)", weighted_edge, "步骤6b")
            clip_ratio = ((weighted_edge == -6.0) | (weighted_edge == 6.0)).float().mean()
            print(f"  裁剪率: {clip_ratio*100:.2f}%")
        
        # 步骤7: 特征融合
        concat_for_fusion = torch.cat([x, weighted_edge], dim=1)
        if should_debug:
            debug_tensor("Fusion输入", concat_for_fusion, "步骤7a")
        
        fused = self.fusion(concat_for_fusion)
        if should_debug:
            debug_tensor("Fusion输出(裁剪前)", fused, "步骤7b")
        
        # 裁剪
        fused = torch.clamp(fused, min=-12.0, max=12.0)
        if should_debug:
            debug_tensor("Fusion输出(裁剪后)", fused, "步骤7c")
            clip_ratio = ((fused == -12.0) | (fused == 12.0)).float().mean()
            print(f"  裁剪率: {clip_ratio*100:.2f}%")
        
        # 步骤8: 残差处理
        residual_processed = self.residual(x)
        if should_debug:
            debug_tensor("残差输出", residual_processed, "步骤8")
        
        # 步骤9: 最终融合 (关键步骤！)
        if should_debug:
            print(f"\n{'='*80}")
            print(f"🎯 最终融合 (权重: 0.2 fused + 0.8 residual)")
            print(f"{'='*80}")
            print(f"  fused范围: [{fused.min():.4f}, {fused.max():.4f}]")
            print(f"  residual范围: [{residual_processed.min():.4f}, {residual_processed.max():.4f}]")
            
            # 计算边缘贡献比
            fused_norm = fused.norm()
            residual_norm = residual_processed.norm()
            edge_contribution = (0.2 * fused_norm) / (0.2 * fused_norm + 0.8 * residual_norm)
            print(f"  边缘贡献比(理论): {edge_contribution*100:.2f}%")
        
        output = 0.2 * fused + 0.8 * residual_processed
        if should_debug:
            debug_tensor("混合输出(BN前)", output, "步骤9")
        
        # 步骤10: BatchNorm
        output = self.output_norm(output)
        if should_debug:
            debug_tensor("BN输出(裁剪前)", output, "步骤10a")
        
        # 最终裁剪
        output = torch.clamp(output, min=-15.0, max=15.0)
        if should_debug:
            debug_tensor("最终输出(裁剪后)", output, "步骤10b")
            clip_ratio = ((output == -15.0) | (output == 15.0)).float().mean()
            print(f"  裁剪率: {clip_ratio*100:.2f}%")
            
            print(f"\n{'#'*80}")
            print(f"# EdgeFusion Forward Pass #{_debug_counter} 完成")
            print(f"{'#'*80}\n")
        
        return output

# 使用说明
"""
在 YAML 中替换 EdgeFusion 为 EdgeFusionDebug 即可：

backbone:
  ...
  - [-1, 1, EdgeFusionDebug, []]  # 替换这里

运行训练后，每100个batch会打印详细的诊断信息，包括：
1. 每一步的tensor统计（范围、均值、标准差）
2. 是否存在NaN/Inf
3. 梯度信息
4. 裁剪率
5. 边缘贡献比

通过这些信息可以精确定位数值问题发生在哪一步
"""
