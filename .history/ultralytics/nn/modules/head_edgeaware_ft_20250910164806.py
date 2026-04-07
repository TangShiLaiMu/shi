# Ultralytics YOLO 🚀, AGPL-3.0 license
"""边缘感知傅里叶检测头模块"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Tuple, Union, Dict, Optional

# 导入全局状态管理
from ultralytics.nn.modules.network.global_state import global_state
# 导入基础模块
from .conv import Conv
from .block import DFL
from ultralytics.utils.tal import make_anchors, dist2bbox
# 导入自适应傅里叶模块
from .adaptive_fourier import AdaptiveFourierSelector, AdaptiveFourierProcessor, AdaptiveFourierConfig

class EdgeAwareFTDetect(nn.Module):
    """
    边缘感知傅里叶检测头
    结合EdgeAwareDetect和FTDetect的优势，同时输出边界框和傅里叶系数
    """
    dynamic = False
    export = False
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)

    def __init__(self, nc=80, ft_coef=8, ec=0.3, edge_ch=64, enable_adaptive_fourier=False, 
                 inplace=True, ch: Tuple[int, ...]=(), adaptive_config=None, 
                 reg_max=16, feature_dim=256, interpolation_mode='bilinear'):
        """
        初始化边缘感知傅里叶检测头
        
        Args:
            nc (int): 类别数量
            ft_coef (int): 最大傅里叶系数组数 (自适应模式下为上限)
            ec (float): 傅里叶系数缩放因子
            edge_ch (int): 边缘特征通道数
            enable_adaptive_fourier (bool): 是否启用自适应傅里叶级数
            ch (tuple): 输入特征图通道列表
            inplace (bool): 原位操作标志
            adaptive_config (dict): 自适应傅里叶配置字典
        """
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.max_ft_coef = ft_coef
        self.enable_adaptive_fourier = enable_adaptive_fourier
        
        # 立即设置配置参数，以便后续使用
        self.reg_max = reg_max
        self.feature_dim = feature_dim  # 特征维度配置
        self.interpolation_mode = interpolation_mode  # 插值模式配置
        
        # 自适应傅里叶配置
        if enable_adaptive_fourier:
            # 导入自适应傅里叶模块
            from ultralytics.nn.modules.adaptive_fourier import AdaptiveFourierSelector, AdaptiveFourierProcessor, AdaptiveFourierConfig
            
            # 使用传入的配置或默认配置
            if adaptive_config is None:
                # 从全局配置获取自适应参数（如果可用）
                try:
                    from ultralytics.cfg import get_cfg
                    cfg = get_cfg()
                    self.adaptive_config = {
                        'min_ft_coef': getattr(cfg, 'min_ft_coef', 2),
                        'max_ft_coef': getattr(cfg, 'max_ft_coef', ft_coef),
                        'size_thresholds': getattr(cfg, 'adaptive_size_thresholds', self._get_dynamic_thresholds()),
                        'area_based': getattr(cfg, 'adaptive_area_based', True),
                    }
                except:
                    # 回退到默认配置
                    self.adaptive_config = AdaptiveFourierConfig.get_general_config()
            else:
                self.adaptive_config = adaptive_config
                
            self.selector = AdaptiveFourierSelector(**self.adaptive_config)
            self.ft_coef = self.selector.min_ft_coef  # 用最小值作为基础
            # 处理器支持所有可能的阶数（使用配置化特征维度）
            self.adaptive_processor = AdaptiveFourierProcessor(
                max_ft_coef=self.max_ft_coef,
                feature_dim=self.feature_dim
            )
        else:
            self.ft_coef = ft_coef
            self.selector = None
            self.adaptive_processor = None
            
        self.ft_length = 2 + 4 * self.max_ft_coef  # 使用最大长度以支持所有情况
        self.edge_ch = edge_ch
        self.ec = ec
        self.inplace = inplace
        
        # 回归分支参数（配置化）
        self.no_bbox = self.reg_max * 4  # 边界框输出通道
        self.no_ft = self.ft_length  # 傅里叶系数输出通道
        
        self.stride = torch.zeros(self.nl)
        
        # 构建预测分支（支持懒构建）
        self.cv_bbox = nn.ModuleList()  # 边界框预测分支
        self.cv_ft = nn.ModuleList()    # 傅里叶系数预测分支  
        self.cv_cls = nn.ModuleList()   # 分类预测分支
        
        if self.nl > 0:
            for i in range(self.nl):
                # 融合输入通道数
                combined_ch = ch[i] + self.edge_ch
                
                # 边界框回归分支
                bbox_hidden = max(16, ch[i] // 4, self.reg_max * 4)
                self.cv_bbox.append(nn.Sequential(
                    Conv(combined_ch, bbox_hidden, 3),
                    Conv(bbox_hidden, bbox_hidden, 3),
                    nn.Conv2d(bbox_hidden, self.no_bbox, 1)
                ))
                
                # 傅里叶系数预测分支
                ft_hidden = max(32, ch[i] // 4)
                self.cv_ft.append(nn.Sequential(
                    Conv(combined_ch, ft_hidden, 3),
                    Conv(ft_hidden, ft_hidden, 3), 
                    nn.Conv2d(ft_hidden, self.no_ft, 1)
                ))
                
                # 分类预测分支
                cls_hidden = max(16, ch[i] // 4)
                self.cv_cls.append(nn.Sequential(
                    Conv(combined_ch, cls_hidden, 3),
                    Conv(cls_hidden, cls_hidden, 3),
                    nn.Conv2d(cls_hidden, self.nc, 1)
                ))
        else:
            # 懒构建标志：在首次前向根据输入特征动态初始化
            self._lazy_build = True
        
        # DFL模块
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()
        
        # 错误计数
        self._error_count = 0
        self._max_errors = 5

    def forward(self, x: List[torch.Tensor]) -> Union[List[torch.Tensor], Tuple]:
        """
        前向传播
        
        Args:
            x: 来自backbone的特征图列表
            
        Returns:
            训练模式: 原始输出列表
            推理模式: (bbox, fourier_coeffs, cls, raw_outputs)
        """
        # 懒构建：若初始化时未提供 ch，则基于运行时特征动态初始化分支
        if getattr(self, '_lazy_build', False):
            inferred_ch = [xi.shape[1] for xi in x]
            self.nl = len(inferred_ch)
            for i in range(self.nl):
                combined_ch = inferred_ch[i] + self.edge_ch
                bbox_hidden = max(16, inferred_ch[i] // 4, self.reg_max * 4)
                self.cv_bbox.append(nn.Sequential(
                    Conv(combined_ch, bbox_hidden, 3),
                    Conv(bbox_hidden, bbox_hidden, 3),
                    nn.Conv2d(bbox_hidden, self.no_bbox, 1)
                ))
                ft_hidden = max(32, inferred_ch[i] // 4)
                self.cv_ft.append(nn.Sequential(
                    Conv(combined_ch, ft_hidden, 3),
                    Conv(ft_hidden, ft_hidden, 3), 
                    nn.Conv2d(ft_hidden, self.no_ft, 1)
                ))
                cls_hidden = max(16, inferred_ch[i] // 4)
                self.cv_cls.append(nn.Sequential(
                    Conv(combined_ch, cls_hidden, 3),
                    Conv(cls_hidden, cls_hidden, 3),
                    nn.Conv2d(cls_hidden, self.nc, 1)
                ))
            delattr(self, '_lazy_build')
        
        shape = x[0].shape
        outputs = []
        
        # 获取边缘特征
        edge_features = global_state.get_edge_features()
        
        if edge_features is None:
            if self._error_count < self._max_errors:
                print(f"警告 (EdgeAwareFTDetect): 未找到边缘特征，使用零填充")
                self._error_count += 1
            # 创建零填充边缘特征
            dummy_edge = torch.zeros(shape[0], self.edge_ch, shape[2], shape[3],
                                   device=x[0].device, dtype=x[0].dtype)
        else:
            dummy_edge = None
        
        # 处理每个尺度的特征图
        for i in range(self.nl):
            xi = x[i]
            xi_shape = xi.shape
            
            # 准备边缘特征（智能适应性处理）
            if edge_features is not None:
                current_edge = self._adapt_edge_features(edge_features, xi)
                if current_edge is None:
                    # 适应失败，使用兼容的零填充
                    current_edge = self._create_compatible_zeros(xi_shape, xi.device, xi.dtype)
            else:
                # 智能调整零填充特征尺寸
                current_edge = self._adapt_dummy_edge(dummy_edge, xi_shape, xi.device, xi.dtype)
            
            # 智能特征融合
            combined_xi = self._safe_feature_fusion(xi, current_edge, i)
            
            # 分支预测
            pred_bbox = self.cv_bbox[i](combined_xi)    # [B, reg_max*4, H, W]
            pred_ft = self.cv_ft[i](combined_xi)        # [B, ft_length, H, W] 
            pred_cls = self.cv_cls[i](combined_xi)      # [B, nc, H, W]
            
            # 组合所有预测
            outputs.append(torch.cat((pred_bbox, pred_ft, pred_cls), 1))
        
        # 清理边缘特征引用
        if edge_features is not None:
            global_state.release_reference()
        
        if self.training:
            return outputs
        else:
            # 推理模式后处理
            if self.dynamic or self.shape != shape:
                self.anchors, self.strides = (x.transpose(0, 1) for x in make_anchors(outputs, self.stride, 0.5))
                self.shape = shape
            
            # 重整形和拼接
            outputs_reshaped = [o.view(shape[0], -1, o.shape[-1] * o.shape[-2]) for o in outputs]
            pred_cat = torch.cat(outputs_reshaped, 2)
            
            # 分离不同类型的预测
            bbox_pred, ft_pred, cls_pred = pred_cat.split([self.no_bbox, self.no_ft, self.nc], 1)
            
            # 解码边界框
            dbox = dist2bbox(self.dfl(bbox_pred), self.anchors.unsqueeze(0), xywh=True, dim=1)
            dbox *= self.strides
            
            # 自适应傅里叶系数处理
            if self.enable_adaptive_fourier and self.selector is not None:
                ft_pred = self._adaptive_fourier_processing(ft_pred, dbox)
            else:
                # 传统处理傅里叶系数
                # 中心点坐标缩放
                ft_pred[:, 0:2, :] = ft_pred[:, 0:2, :] * self.strides
                # 傅里叶系数缩放  
                ft_pred[:, 2:, :] = ft_pred[:, 2:, :] * self.strides * self.ec
            
            return dbox, ft_pred, cls_pred, outputs

    def bias_init(self):
        """初始化偏置"""
        if hasattr(self, 'stride') and self.stride.max() > 0:
            for i in range(self.nl):
                # 类别偏置初始化
                if hasattr(self, 'cv_cls') and i < len(self.cv_cls):
                    prior_prob = 0.01
                    bias_value = -math.log((1 - prior_prob) / prior_prob)
                    cls_conv = self.cv_cls[i][-1]
                    if hasattr(cls_conv, 'bias') and cls_conv.bias is not None:
                        nn.init.constant_(cls_conv.bias, bias_value)
                
                # 边界框偏置初始化
                bbox_conv = self.cv_bbox[i][-1]
                if hasattr(bbox_conv, 'bias') and bbox_conv.bias is not None:
                    nn.init.constant_(bbox_conv.bias, 1.0)
                    
                # 傅里叶系数偏置初始化为0
                ft_conv = self.cv_ft[i][-1]
                if hasattr(ft_conv, 'bias') and ft_conv.bias is not None:
                    nn.init.constant_(ft_conv.bias, 0.0)
    
    def _adaptive_fourier_processing(self, ft_pred: torch.Tensor, dbox: torch.Tensor) -> torch.Tensor:
        """
        自适应傅里叶系数处理
        
        Args:
            ft_pred: 原始傅里叶系数预测 [B, ft_length, num_anchors]
            dbox: 解码后的边界框 [B, 4, num_anchors] (cx, cy, w, h)
            
        Returns:
            processed_ft: 处理后的傅里叶系数 [B, variable_length, num_anchors]
        """
        B, _, num_anchors = ft_pred.shape
        device = ft_pred.device
        
        # 转换边界框格式用于选择器 (cx, cy, w, h) -> (x1, y1, x2, y2)
        cx, cy, w, h = dbox[:, 0], dbox[:, 1], dbox[:, 2], dbox[:, 3]
        x1 = cx - w / 2
        y1 = cy - h / 2  
        x2 = cx + w / 2
        y2 = cy + h / 2
        
        processed_coeffs = []
        adaptive_info = []  # 存储每个样本的自适应信息
        
        for b in range(B):
            # 当前batch的边界框
            batch_bboxes = torch.stack([x1[b], y1[b], x2[b], y2[b]], dim=1)  # [num_anchors, 4]
            batch_ft_pred = ft_pred[b].permute(1, 0)  # [num_anchors, ft_length]
            
            # 选择傅里叶级数阶数
            ft_coefs = self.selector.select_ft_coef(batch_bboxes)  # [num_anchors]
            
            # 处理每个anchor的预测
            batch_processed = []
            for anchor_idx in range(num_anchors):
                ft_coef = ft_coefs[anchor_idx].item()
                anchor_pred = batch_ft_pred[anchor_idx]  # [ft_length]
                
                # 截取有效的傅里叶系数长度
                effective_length = 2 + 4 * ft_coef
                effective_pred = anchor_pred[:effective_length]
                
                # 缩放处理
                processed_pred = torch.zeros_like(anchor_pred)
                processed_pred[:effective_length] = effective_pred
                
                # 中心点坐标缩放
                processed_pred[0:2] = processed_pred[0:2] * self.strides[anchor_idx % len(self.strides)]
                # 傅里叶系数缩放  
                if effective_length > 2:
                    processed_pred[2:effective_length] = (processed_pred[2:effective_length] * 
                                                        self.strides[anchor_idx % len(self.strides)] * self.ec)
                
                batch_processed.append(processed_pred)
            
            # 拼接当前batch的结果
            batch_result = torch.stack(batch_processed, dim=0).permute(1, 0)  # [ft_length, num_anchors]
            processed_coeffs.append(batch_result)
            
            # 记录自适应信息（用于调试和统计）
            unique_coefs, counts = torch.unique(ft_coefs, return_counts=True)
            adaptive_info.append({
                'ft_coef_distribution': dict(zip(unique_coefs.cpu().tolist(), counts.cpu().tolist())),
                'avg_object_size': batch_bboxes[:, 2:].prod(dim=1).mean().item(),  # 平均面积
            })
        
        # 组合所有batch的结果
        result = torch.stack(processed_coeffs, dim=0)  # [B, ft_length, num_anchors]
        
        # 可选：记录统计信息
        if hasattr(self, '_adaptive_stats'):
            self._adaptive_stats = adaptive_info
        
        return result
    
    def get_adaptive_statistics(self) -> Optional[List[Dict]]:
        """获取自适应选择的统计信息"""
        return getattr(self, '_adaptive_stats', None)
    
    def _adapt_edge_features(self, edge_features: torch.Tensor, xi: torch.Tensor) -> Optional[torch.Tensor]:
        """
        智能适应边缘特征到目标张量的设备、类型和尺寸
        
        Args:
            edge_features: 原始边缘特征
            xi: 目标张量（用于获取设备、类型、尺寸信息）
            
        Returns:
            适应后的边缘特征，失败时返回None
        """
        try:
            current_edge = edge_features
            
            # 智能设备适应
            if current_edge.device != xi.device:
                current_edge = current_edge.to(device=xi.device, non_blocking=True)
                
            # 智能数据类型适应
            if current_edge.dtype != xi.dtype:
                # 只在必要时进行类型转换，避免精度损失
                if current_edge.dtype.is_floating_point == xi.dtype.is_floating_point:
                    current_edge = current_edge.to(dtype=xi.dtype)
                else:
                    print(f"警告: 跳过不兼容的数据类型转换 {current_edge.dtype} -> {xi.dtype}")
            
            # 智能尺寸适应
            target_size = xi.shape[2:]
            if current_edge.shape[2:] != target_size:
                # 根据尺寸变化选择最佳插值方式
                scale_factor = target_size[0] / current_edge.shape[2]
                mode = self._choose_interpolation_mode(scale_factor)
                
                current_edge = F.interpolate(
                    current_edge, 
                    size=target_size, 
                    mode=mode, 
                    align_corners=False if mode == 'bilinear' else None
                )
            
            return current_edge
            
        except Exception as e:
            print(f"边缘特征适应失败: {e}")
            return None
    
    def _create_compatible_zeros(self, shape: Tuple[int, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """创建兼容的零张量"""
        return torch.zeros(shape[0], self.edge_ch, shape[2], shape[3], 
                          device=device, dtype=dtype)
    
    def _adapt_dummy_edge(self, dummy_edge: torch.Tensor, target_shape: Tuple[int, ...], 
                         device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """智能适应dummy边缘特征"""
        try:
            if dummy_edge.shape[2:] != target_shape[2:]:
                scale_factor = target_shape[2] / dummy_edge.shape[2]
                mode = self._choose_interpolation_mode(scale_factor)
                
                dummy_edge = F.interpolate(
                    dummy_edge, size=target_shape[2:],
                    mode=mode, align_corners=False if mode == 'bilinear' else None
                )
            return dummy_edge
        except Exception as e:
            print(f"Dummy边缘特征适应失败: {e}")
            return self._create_compatible_zeros(target_shape, device, dtype)
    
    def _choose_interpolation_mode(self, scale_factor: float) -> str:
        """根据缩放因子智能选择插值模式"""
        if scale_factor >= 2.0:  # 大幅放大
            return 'bilinear'
        elif scale_factor <= 0.5:  # 大幅缩小
            return 'area'
        else:  # 轻微调整
            return self.interpolation_mode
    
    def _safe_feature_fusion(self, xi: torch.Tensor, edge_features: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """
        安全的特征融合，具有智能错误处理
        
        Args:
            xi: 主特征张量
            edge_features: 边缘特征张量  
            layer_idx: 层索引（用于调试）
            
        Returns:
            融合后的特征张量
        """
        try:
            # 验证张量兼容性
            if not self._validate_tensor_compatibility(xi, edge_features):
                edge_features = self._make_tensors_compatible(xi, edge_features)
            
            return torch.cat([xi, edge_features], dim=1)
            
        except RuntimeError as e:
            print(f"层 {layer_idx} 特征融合失败: {e}")
            # 智能回退：创建形状匹配的特征
            compatible_edge = self._create_compatible_zeros(xi.shape, xi.device, xi.dtype)
            return torch.cat([xi, compatible_edge], dim=1)
    
    def _validate_tensor_compatibility(self, xi: torch.Tensor, edge_features: torch.Tensor) -> bool:
        """验证张量融合兼容性"""
        return (xi.device == edge_features.device and 
                xi.dtype == edge_features.dtype and
                xi.shape[0] == edge_features.shape[0] and  # batch size
                xi.shape[2:] == edge_features.shape[2:])   # spatial dimensions
    
    def _make_tensors_compatible(self, xi: torch.Tensor, edge_features: torch.Tensor) -> torch.Tensor:
        """使张量兼容"""
        # 设备适应
        if edge_features.device != xi.device:
            edge_features = edge_features.to(device=xi.device, non_blocking=True)
        
        # 类型适应
        if edge_features.dtype != xi.dtype:
            edge_features = edge_features.to(dtype=xi.dtype)
        
        # 空间尺寸适应
        if edge_features.shape[2:] != xi.shape[2:]:
            scale_factor = xi.shape[2] / edge_features.shape[2]
            mode = self._choose_interpolation_mode(scale_factor)
            edge_features = F.interpolate(
                edge_features, size=xi.shape[2:], 
                mode=mode, align_corners=False if mode == 'bilinear' else None
            )
        
        return edge_features
    
    def _get_dynamic_thresholds(self) -> List[int]:
        """
        动态计算尺寸阈值，基于输入通道和模型参数
        
        Returns:
            计算得出的尺寸阈值列表
        """
        # 基于输入特征通道数动态计算阈值
        base_threshold = 32
        if hasattr(self, 'ch') and self.ch:
            # 基于输入通道数调整基础阈值
            avg_channels = sum(self.ch) / len(self.ch) if self.ch else 256
            scale_factor = max(0.5, min(2.0, avg_channels / 256))
            base_threshold = int(base_threshold * scale_factor)
        
        # 生成自适应阈值序列
        thresholds = []
        current = base_threshold
        multipliers = [1, 3, 8, 16]  # 动态倍数而非硬编码值
        
        for mult in multipliers:
            thresholds.append(current * mult)
        
        return thresholds
