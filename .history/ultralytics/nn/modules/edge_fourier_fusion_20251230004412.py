"""
Edge-Fourier协同模块
用边缘特征增强Fourier轮廓拟合能力
"""

import torch
import torch.nn as nn

__all__ = ['EdgeGuidedFusion']


class EdgeGuidedFusion(nn.Module):
    """
    边缘引导的特征融合模块
    
    将边缘特征与Neck特征融合，增强FTInfer的轮廓感知能力
    
    核心思想：
    1. 边缘特征从global_state获取（不受YOLOv8 scale缩放影响，固定128通道）
    2. Neck特征提供语义信息（物体类别和位置）
    3. 融合后的特征让Fourier能更准确地拟合轮廓
    
    Args:
        c_neck (int): Neck特征通道数
        c_edge (int): 边缘特征通道数，默认128（对应OptimizedGSCNN_edge的feature_fusion输出）
        reduction (int): 注意力机制的降维比例，默认4
        upsample_factor (int): 边缘特征的上采样倍数（从P1/2到目标尺度），默认4
    """
    
    def __init__(self, c_neck, c_edge=128, reduction=4, upsample_factor=4):
        super().__init__()
        self.c_neck = c_neck
        self.c_edge = c_edge
        self.upsample_factor = upsample_factor
        
        # 🔧 边缘特征尺寸调整：使用双线性插值动态适应目标尺寸
        # 边缘特征来自OptimizedGSCNN_edge，固定80×80（640输入的1/8）
        # 不同FPN层需要不同尺寸：P3(80×80), P4(40×40), P5(20×20)
        # 因此不使用固定的ConvTranspose，而是在forward中动态调整
        
        # 2. 通道对齐（边缘特征→Neck通道数）
        self.edge_proj = nn.Sequential(
            nn.Conv2d(c_edge, c_neck, 1, bias=False),
            nn.BatchNorm2d(c_neck),
            nn.SiLU(inplace=True)
        )
        
        # 3. 空间注意力机制（边缘引导）
        # 边缘特征生成空间注意力权重图，指导哪些空间位置需要关注
        # 输出1个通道的注意力图 [B, 1, H, W]
        self.attention = nn.Sequential(
            nn.Conv2d(c_neck, c_neck // reduction, 1, bias=False),
            nn.BatchNorm2d(c_neck // reduction),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_neck // reduction, 1, 1, bias=False),  # 🔧 输出1通道
            nn.Sigmoid()
        )
        
        # 4. 特征融合
        self.fusion = nn.Sequential(
            nn.Conv2d(c_neck * 2, c_neck, 1, bias=False),
            nn.BatchNorm2d(c_neck),
            nn.SiLU(inplace=True)
        )
        
        print(f"✅ [EdgeGuidedFusion] 初始化:")
        print(f"   - Neck通道: {c_neck}")
        print(f"   - Edge通道: {c_edge}")
        print(f"   - 注意力降维: {reduction}x")
        print(f"   - 尺寸调整: 动态插值（适应P3/P4/P5）")
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x (list): [neck_feat, edge_feat_placeholder]
                - neck_feat: Neck特征 [B, c_neck, H, W]
                - edge_feat_placeholder: 占位符（实际从global_state获取边缘特征）
        
        Returns:
            torch.Tensor: 融合后的特征 [B, c_neck, H, W]
        """
        from ultralytics.nn.modules.network.global_state import global_state
        
        neck_feat = x[0] if isinstance(x, list) else x
        
        # 🔥 从global_state获取边缘特征（128通道，不受scale缩放影响）
        edge_feat = global_state.get_edge_features()
        
        # 检查边缘特征是否可用
        if edge_feat is None:
            # 如果没有边缘特征，直接返回Neck特征
            return neck_feat
        
        # 1. 调整边缘特征到与neck相同的空间尺寸
        # 边缘特征通常是80×80（640输入的1/8），需要调整到目标尺寸
        target_h, target_w = neck_feat.shape[2], neck_feat.shape[3]
        if edge_feat.shape[2] != target_h or edge_feat.shape[3] != target_w:
            edge_up = torch.nn.functional.interpolate(
                edge_feat, 
                size=(target_h, target_w),
                mode='bilinear',
                align_corners=False
            )  # [B, c_edge, H, W]
        else:
            edge_up = edge_feat
        
        # 2. 通道对齐
        edge_proj = self.edge_proj(edge_up)  # [B, c_neck, H, W]
        
        # 3. 边缘特征生成注意力权重
        # 边缘区域权重高，平滑区域权重低
        attn = self.attention(edge_proj)  # [B, c_neck, H, W]
        
        # 4. 边缘引导的特征增强
        # 让Neck特征更关注边缘区域
        neck_enhanced = neck_feat * (1 + attn)  # 边缘区域特征增强
        
        # 5. 特征融合
        # 结合原始Neck特征和边缘增强特征
        concat = torch.cat([neck_enhanced, edge_proj], dim=1)  # [B, c_neck*2, H, W]
        out = self.fusion(concat)  # [B, c_neck, H, W]
        
        return out


class EdgeGuidedFusionMultiScale(nn.Module):
    """
    多尺度边缘引导融合（用于P3/P4/P5）
    
    Args:
        channels (list): 各尺度的通道数，如 [256, 512, 1024]
        c_edge (int): 边缘特征通道数
        reduction (int): 注意力降维比例
    """
    
    def __init__(self, channels, c_edge=64, reduction=4):
        super().__init__()
        self.scales = len(channels)
        
        # 为每个尺度创建融合模块
        self.fusions = nn.ModuleList([
            EdgeGuidedFusion(c, c_edge, reduction, upsample_factor=4 * (2 ** i))
            for i, c in enumerate(channels)
        ])
        
        print(f"✅ [EdgeGuidedFusionMultiScale] 初始化 {self.scales} 个尺度")
    
    def forward(self, neck_feats, edge_feat):
        """
        Args:
            neck_feats (list): [P3, P4, P5] Neck特征
            edge_feat (torch.Tensor): 边缘特征 [B, 64, H/2, W/2]
        
        Returns:
            list: 融合后的特征 [P3', P4', P5']
        """
        out_feats = []
        for i, (neck_feat, fusion) in enumerate(zip(neck_feats, self.fusions)):
            fused = fusion([neck_feat, edge_feat])
            out_feats.append(fused)
        
        return out_feats

