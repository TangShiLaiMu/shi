# Ultralytics YOLO 🚀, AGPL-3.0 license
"""简化的边缘感知检测头模块 - 移除傅里叶级数功能"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Union

# 导入全局状态管理
from ultralytics.nn.modules.network.global_state import global_state
# 导入基础模块
from .conv import Conv
from .block import DFL
import math
try:
    from ultralytics.utils.tal import make_anchors, dist2bbox
except ImportError:
    # 兼容性处理
    def make_anchors(feats, strides, grid_cell_offset=0.5):
        """生成anchor点"""
        anchor_points, stride_tensor = [], []
        for i, stride in enumerate(strides):
            h, w = feats[i].shape[-2:]
            sx = torch.arange(end=w, dtype=torch.float32, device=feats[i].device) + grid_cell_offset
            sy = torch.arange(end=h, dtype=torch.float32, device=feats[i].device) + grid_cell_offset
            sy, sx = torch.meshgrid(sy, sx, indexing='ij')
            anchor_points.append(torch.stack((sx, sy), -1).view(-1, 2))
            stride_tensor.append(torch.full((h * w, 1), stride, dtype=torch.float32, device=feats[i].device))
        return torch.cat(anchor_points), torch.cat(stride_tensor)
    
    def dist2bbox(distance, anchor_points, xywh=True, dim=-1):
        """距离转边界框"""
        lt, rb = distance.chunk(2, dim)
        x1y1 = anchor_points - lt
        x2y2 = anchor_points + rb
        if xywh:
            c_xy = (x1y1 + x2y2) / 2
            wh = x2y2 - x1y1
            return torch.cat((c_xy, wh), dim)
        return torch.cat((x1y1, x2y2), dim)

class EdgeAwareDetect(nn.Module):
    """
    纯边缘感知检测头
    专注于边缘感知特征的目标检测，不包含傅里叶级数功能
    """
    dynamic = False
    export = False
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)

    def __init__(self, nc=80, edge_ch=64, ch=(), reg_max=16, inplace=True):
        """
        初始化边缘感知检测头
        
        Args:
            nc (int): 类别数量
            edge_ch (int): 边缘特征通道数
            ch (tuple): 输入特征图通道列表
            reg_max (int): DFL的最大偏移量
            inplace (bool): 原位操作标志
        """
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = reg_max
        self.edge_ch = edge_ch
        self.inplace = inplace
        
        # 输出通道数
        self.no_bbox = self.reg_max * 4  # 边界框输出通道
        self.no = self.nc + self.no_bbox  # 总输出通道
        
        self.stride = torch.zeros(self.nl)
        
        # 构建预测分支
        self.cv_bbox = nn.ModuleList()  # 边界框预测分支
        self.cv_cls = nn.ModuleList()   # 分类预测分支
        
        for i in range(self.nl):
            # 融合输入通道数（backbone特征 + 边缘特征）
            combined_ch = ch[i] + self.edge_ch
            
            # 边界框回归分支
            bbox_hidden = max(16, ch[i] // 4, self.reg_max * 4)
            self.cv_bbox.append(nn.Sequential(
                Conv(combined_ch, bbox_hidden, 3),
                Conv(bbox_hidden, bbox_hidden, 3),
                nn.Conv2d(bbox_hidden, self.no_bbox, 1)
            ))
            
            # 分类预测分支
            cls_hidden = max(16, ch[i] // 4)
            self.cv_cls.append(nn.Sequential(
                Conv(combined_ch, cls_hidden, 3),
                Conv(cls_hidden, cls_hidden, 3),
                nn.Conv2d(cls_hidden, self.nc, 1)
            ))
        
        # DFL模块
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def forward(self, x: List[torch.Tensor]) -> Union[List[torch.Tensor], Tuple]:
        """
        前向传播
        
        Args:
            x: 来自backbone的特征图列表
            
        Returns:
            训练模式: List[torch.Tensor] - 预测结果列表
            推理模式: Tuple - (解码后的预测, 原始预测)
        """
        outputs = []
        
        # 获取边缘特征
        edge_features = self._get_edge_features()
        
        for i in range(self.nl):
            # 获取当前层的特征图
            xi = x[i]
            batch_size, _, height, width = xi.shape
            
            # 融合边缘特征
            if edge_features is not None and i < len(edge_features):
                edge_feat = edge_features[i]
                
                # 调整边缘特征尺寸以匹配当前层
                if edge_feat.shape[-2:] != xi.shape[-2:]:
                    edge_feat = F.interpolate(
                        edge_feat, 
                        size=(height, width), 
                        mode='bilinear', 
                        align_corners=False
                    )
                
                # 确保边缘特征通道数正确
                if edge_feat.shape[1] != self.edge_ch:
                    # 如果通道数不匹配，使用1x1卷积调整
                    if not hasattr(self, f'edge_adapt_{i}'):
                        setattr(self, f'edge_adapt_{i}', 
                               nn.Conv2d(edge_feat.shape[1], self.edge_ch, 1).to(xi.device))
                    edge_feat = getattr(self, f'edge_adapt_{i}')(edge_feat)
                
                # 融合特征
                combined_xi = torch.cat([xi, edge_feat], dim=1)
            else:
                # 如果没有边缘特征，创建零特征
                zero_edge = torch.zeros(batch_size, self.edge_ch, height, width, 
                                      device=xi.device, dtype=xi.dtype)
                combined_xi = torch.cat([xi, zero_edge], dim=1)
            
            # 预测边界框和分类
            pred_bbox = self.cv_bbox[i](combined_xi)
            pred_cls = self.cv_cls[i](combined_xi)
            
            # 组合输出（分类 + 边界框）
            outputs.append(torch.cat((pred_cls, pred_bbox), 1))
        
        if self.training:
            return outputs
        else:
            # 推理模式
            return self._inference_forward(outputs)
    
    def _get_edge_features(self):
        """
        获取边缘特征
        从全局状态中获取边缘特征，如果没有则返回None
        """
        try:
            # 尝试从全局状态获取边缘特征
            edge_features = global_state.get('edge_features', None)
            
            if edge_features is not None:
                # 确保边缘特征是列表格式
                if not isinstance(edge_features, (list, tuple)):
                    edge_features = [edge_features] * self.nl
                elif len(edge_features) == 1 and self.nl > 1:
                    # 如果只有一个边缘特征，复制到所有层
                    edge_features = edge_features * self.nl
                
                return edge_features
            
            return None
            
        except Exception as e:
            # 如果获取边缘特征失败，返回None
            return None
    
    def _inference_forward(self, outputs):
        """推理模式的前向传播"""
        shape = outputs[0].shape  # BCHW
        
        # 获取anchor和stride信息
        if self.anchors.shape[0] == 0:
            # 如果没有预设anchor，使用make_anchors生成
            self.anchors, self.strides = (x.transpose(0, 1) for x in make_anchors(outputs, self.stride, 0.5))
        
        # 处理每个输出
        for i in range(len(outputs)):
            outputs[i] = outputs[i].view(shape[0], self.no, -1)
        
        x_cat = torch.cat(outputs, 2)
        
        # 分离分类和回归结果
        box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)
        
        # 解码边界框
        dbox = self.decode_bboxes(box)
        
        # 应用sigmoid到分类分数
        cls = cls.sigmoid()
        
        return torch.cat((dbox, cls), 1), outputs
    
    def decode_bboxes(self, bboxes):
        """解码边界框"""
        # 使用DFL解码
        bboxes = self.dfl(bboxes)
        
        # 转换为边界框格式
        return dist2bbox(bboxes, self.anchors.unsqueeze(0), xywh=True, dim=1) * self.strides
    
    def bias_init(self):
        """初始化偏置"""
        # 初始化分类分支的偏置
        for conv in self.cv_cls:
            if isinstance(conv[-1], nn.Conv2d):
                b = conv[-1].bias.view(-1)
                b.data.fill_(-math.log((1 - 0.01) / 0.01))
                conv[-1].bias = torch.nn.Parameter(b.view(-1), requires_grad=True)
        
        # 初始化回归分支的偏置
        for conv in self.cv_bbox:
            if isinstance(conv[-1], nn.Conv2d):
                b = conv[-1].bias.view(-1)
                b.data.fill_(1.0)
                conv[-1].bias = torch.nn.Parameter(b.view(-1), requires_grad=True)


class EdgeAwareDetectV2(nn.Module):
    """
    增强版边缘感知检测头
    支持更复杂的边缘特征融合策略
    """
    
    def __init__(self, nc=80, edge_ch=64, ch=(), reg_max=16, 
                 fusion_strategy='concat', attention_type='se'):
        """
        初始化增强版边缘感知检测头
        
        Args:
            nc (int): 类别数量
            edge_ch (int): 边缘特征通道数
            ch (tuple): 输入特征图通道列表
            reg_max (int): DFL的最大偏移量
            fusion_strategy (str): 特征融合策略 ('concat', 'add', 'attention')
            attention_type (str): 注意力类型 ('se', 'cbam', 'eca')
        """
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = reg_max
        self.edge_ch = edge_ch
        self.fusion_strategy = fusion_strategy
        self.attention_type = attention_type
        
        # 输出通道数
        self.no_bbox = self.reg_max * 4
        self.no = self.nc + self.no_bbox
        
        self.stride = torch.zeros(self.nl)
        
        # 根据融合策略确定输入通道数
        if fusion_strategy == 'concat':
            input_channels = [ch[i] + edge_ch for i in range(self.nl)]
        else:
            input_channels = list(ch)
        
        # 构建特征融合模块
        self.edge_fusion = nn.ModuleList()
        
        # 构建预测分支
        self.cv_bbox = nn.ModuleList()
        self.cv_cls = nn.ModuleList()
        
        for i in range(self.nl):
            # 边缘特征融合模块
            if fusion_strategy == 'attention':
                self.edge_fusion.append(self._build_attention_fusion(ch[i], edge_ch))
                final_ch = ch[i]
            else:
                self.edge_fusion.append(nn.Identity())
                final_ch = input_channels[i]
            
            # 边界框预测分支
            bbox_hidden = max(16, final_ch // 4, self.reg_max * 4)
            self.cv_bbox.append(nn.Sequential(
                Conv(final_ch, bbox_hidden, 3),
                Conv(bbox_hidden, bbox_hidden, 3),
                nn.Conv2d(bbox_hidden, self.no_bbox, 1)
            ))
            
            # 分类预测分支
            cls_hidden = max(16, final_ch // 4)
            self.cv_cls.append(nn.Sequential(
                Conv(final_ch, cls_hidden, 3),
                Conv(cls_hidden, cls_hidden, 3),
                nn.Conv2d(cls_hidden, self.nc, 1)
            ))
        
        # DFL模块
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()
    
    def _build_attention_fusion(self, backbone_ch, edge_ch):
        """构建注意力融合模块"""
        if self.attention_type == 'se':
            return SEAttentionFusion(backbone_ch, edge_ch)
        elif self.attention_type == 'cbam':
            return CBAMAttentionFusion(backbone_ch, edge_ch)
        else:
            return SimpleAttentionFusion(backbone_ch, edge_ch)
    
    def forward(self, x: List[torch.Tensor]) -> Union[List[torch.Tensor], Tuple]:
        """前向传播"""
        outputs = []
        edge_features = self._get_edge_features()
        
        for i in range(self.nl):
            xi = x[i]
            
            # 特征融合
            if edge_features is not None and i < len(edge_features):
                fused_feat = self._fuse_features(xi, edge_features[i], i)
            else:
                fused_feat = xi
            
            # 预测
            pred_bbox = self.cv_bbox[i](fused_feat)
            pred_cls = self.cv_cls[i](fused_feat)
            
            outputs.append(torch.cat((pred_cls, pred_bbox), 1))
        
        return outputs if self.training else self._inference_forward(outputs)
    
    def _fuse_features(self, backbone_feat, edge_feat, layer_idx):
        """融合backbone特征和边缘特征"""
        # 调整边缘特征尺寸
        if edge_feat.shape[-2:] != backbone_feat.shape[-2:]:
            edge_feat = F.interpolate(
                edge_feat, size=backbone_feat.shape[-2:],
                mode='bilinear', align_corners=False
            )
        
        # 调整边缘特征通道数
        if edge_feat.shape[1] != self.edge_ch:
            if not hasattr(self, f'edge_proj_{layer_idx}'):
                setattr(self, f'edge_proj_{layer_idx}',
                       nn.Conv2d(edge_feat.shape[1], self.edge_ch, 1).to(backbone_feat.device))
            edge_feat = getattr(self, f'edge_proj_{layer_idx}')(edge_feat)
        
        # 应用融合策略
        if self.fusion_strategy == 'concat':
            return torch.cat([backbone_feat, edge_feat], dim=1)
        elif self.fusion_strategy == 'add':
            # 调整通道数以匹配
            if backbone_feat.shape[1] != edge_feat.shape[1]:
                if not hasattr(self, f'edge_adapt_{layer_idx}'):
                    setattr(self, f'edge_adapt_{layer_idx}',
                           nn.Conv2d(edge_feat.shape[1], backbone_feat.shape[1], 1).to(backbone_feat.device))
                edge_feat = getattr(self, f'edge_adapt_{layer_idx}')(edge_feat)
            return backbone_feat + edge_feat
        elif self.fusion_strategy == 'attention':
            return self.edge_fusion[layer_idx](backbone_feat, edge_feat)
        else:
            return backbone_feat
    
    def _get_edge_features(self):
        """获取边缘特征"""
        try:
            return global_state.get('edge_features', None)
        except:
            return None
    
    def _inference_forward(self, outputs):
        """推理模式前向传播"""
        # 与EdgeAwareDetect相同的推理逻辑
        shape = outputs[0].shape
        
        if self.anchors.shape[0] == 0:
            self.anchors, self.strides = (x.transpose(0, 1) for x in make_anchors(outputs, self.stride, 0.5))
        
        for i in range(len(outputs)):
            outputs[i] = outputs[i].view(shape[0], self.no, -1)
        
        x_cat = torch.cat(outputs, 2)
        box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)
        
        dbox = self.decode_bboxes(box)
        cls = cls.sigmoid()
        
        return torch.cat((dbox, cls), 1), outputs
    
    def decode_bboxes(self, bboxes):
        """解码边界框"""
        bboxes = self.dfl(bboxes)
        return dist2bbox(bboxes, self.anchors.unsqueeze(0), xywh=True, dim=1) * self.strides


# 注意力融合模块
class SEAttentionFusion(nn.Module):
    """SE注意力特征融合"""
    
    def __init__(self, backbone_ch, edge_ch):
        super().__init__()
        total_ch = backbone_ch + edge_ch
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(total_ch, total_ch // 16),
            nn.ReLU(inplace=True),
            nn.Linear(total_ch // 16, total_ch),
            nn.Sigmoid()
        )
        
    def forward(self, backbone_feat, edge_feat):
        # 拼接特征
        concat_feat = torch.cat([backbone_feat, edge_feat], dim=1)
        
        # SE注意力
        b, c, _, _ = concat_feat.size()
        y = self.global_pool(concat_feat).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        
        return concat_feat * y.expand_as(concat_feat)


class SimpleAttentionFusion(nn.Module):
    """简单注意力特征融合"""
    
    def __init__(self, backbone_ch, edge_ch):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv2d(backbone_ch + edge_ch, 1, 1),
            nn.Sigmoid()
        )
        
    def forward(self, backbone_feat, edge_feat):
        concat_feat = torch.cat([backbone_feat, edge_feat], dim=1)
        attention_map = self.attention(concat_feat)
        return concat_feat * attention_map


class CBAMAttentionFusion(nn.Module):
    """CBAM注意力特征融合"""
    
    def __init__(self, backbone_ch, edge_ch):
        super().__init__()
        total_ch = backbone_ch + edge_ch
        
        # 通道注意力
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(total_ch, total_ch // 16, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(total_ch // 16, total_ch, 1),
            nn.Sigmoid()
        )
        
        # 空间注意力
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3),
            nn.Sigmoid()
        )
        
    def forward(self, backbone_feat, edge_feat):
        concat_feat = torch.cat([backbone_feat, edge_feat], dim=1)
        
        # 通道注意力
        ca = self.channel_attention(concat_feat)
        feat_ca = concat_feat * ca
        
        # 空间注意力
        sa_input = torch.cat([
            torch.mean(feat_ca, dim=1, keepdim=True),
            torch.max(feat_ca, dim=1, keepdim=True)[0]
        ], dim=1)
        sa = self.spatial_attention(sa_input)
        
        return feat_ca * sa
