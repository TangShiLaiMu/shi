# Ultralytics YOLO 🚀, AGPL-3.0 license
"""边缘感知傅里叶检测头模块"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Tuple, Union, Dict

# 导入全局状态管理
from ultralytics.nn.modules.network.global_state import global_state
# 导入基础模块
from .conv import Conv
from .block import DFL
from ultralytics.utils.tal import make_anchors, dist2bbox
# 导入形状感知分类器
from .fourier_shape_classifier import ShapeAwareClassifier, get_fourier_coeffs_from_global_state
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
                 inplace=True, enable_shape_learning=True, shape_weight=0.3, ch: Tuple[int, ...]=(),
                 adaptive_config=None):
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
            enable_shape_learning (bool): 是否启用形状学习
            shape_weight (float): 形状特征权重
            adaptive_config (dict): 自适应傅里叶配置字典
        """
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.max_ft_coef = ft_coef
        self.enable_adaptive_fourier = enable_adaptive_fourier
        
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
                        'size_thresholds': getattr(cfg, 'adaptive_size_thresholds', [32, 96, 256, 512]),
                        'area_based': getattr(cfg, 'adaptive_area_based', True),
                    }
                except:
                    # 回退到默认配置
                    self.adaptive_config = AdaptiveFourierConfig.get_general_config()
            else:
                self.adaptive_config = adaptive_config
                
            self.selector = AdaptiveFourierSelector(**self.adaptive_config)
            self.ft_coef = self.selector.min_ft_coef  # 用最小值作为基础
            # 处理器支持所有可能的阶数
            self.adaptive_processor = AdaptiveFourierProcessor(
                max_ft_coef=self.max_ft_coef,
                feature_dim=256
            )
        else:
            self.ft_coef = ft_coef
            self.selector = None
            self.adaptive_processor = None
            
        self.ft_length = 2 + 4 * self.max_ft_coef  # 使用最大长度以支持所有情况
        self.edge_ch = edge_ch
        self.ec = ec
        self.inplace = inplace
        self.enable_shape_learning = enable_shape_learning
        self.shape_weight = shape_weight
        
        # 回归分支参数
        self.reg_max = 16
        self.no_bbox = self.reg_max * 4  # 边界框输出通道
        self.no_ft = self.ft_length  # 傅里叶系数输出通道
        
        self.stride = torch.zeros(self.nl)
        
        # 构建预测分支
        self.cv_bbox = nn.ModuleList()  # 边界框预测分支
        self.cv_ft = nn.ModuleList()    # 傅里叶系数预测分支  
        self.cv_feature = nn.ModuleList()  # CNN特征提取分支（用于形状感知分类）
        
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
            
            # CNN特征提取分支（为形状感知分类提供特征）
            feature_hidden = max(64, ch[i] // 2)
            self.cv_feature.append(nn.Sequential(
                Conv(combined_ch, feature_hidden, 3),
                Conv(feature_hidden, feature_hidden, 3),
                Conv(feature_hidden, 256, 1),  # 输出256维特征用于分类
            ))
        
        # 形状感知分类器（如果启用）
        if self.enable_shape_learning:
            self.shape_classifier = ShapeAwareClassifier(
                nc=nc, 
                ft_coef=ft_coef, 
                feature_dim=256,  # 与cv_feature输出维度匹配
                shape_weight=shape_weight
            )
        else:
            # 传统分类分支
            self.cv_cls = nn.ModuleList()
            for i in range(self.nl):
                combined_ch = ch[i] + self.edge_ch
                cls_hidden = max(ch[i], min(self.nc, 100))
                self.cv_cls.append(nn.Sequential(
                    Conv(combined_ch, cls_hidden, 3),
                    Conv(cls_hidden, cls_hidden, 3),
                    nn.Conv2d(cls_hidden, self.nc, 1)
                ))
        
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
            训练模式: 原始输出列表 或 (outputs, shape_results)
            推理模式: (bbox, fourier_coeffs, cls, raw_outputs) 或 (bbox, fourier_coeffs, shape_results, raw_outputs)
        """
        shape = x[0].shape
        outputs = []
        cnn_features_list = []  # 存储CNN特征用于形状感知分类
        ft_preds_list = []      # 存储傅里叶系数预测
        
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
            
            # 准备边缘特征
            if edge_features is not None:
                current_edge = edge_features
                # 设备和类型匹配
                if current_edge.device != xi.device:
                    current_edge = current_edge.to(device=xi.device)
                if current_edge.dtype != xi.dtype:
                    current_edge = current_edge.to(dtype=xi.dtype)
                    
                # 尺寸调整
                if current_edge.shape[2:] != xi_shape[2:]:
                    current_edge = F.interpolate(
                        current_edge, size=xi_shape[2:], 
                        mode='bilinear', align_corners=False
                    )
            else:
                # 调整零填充特征尺寸
                if dummy_edge.shape[2:] != xi_shape[2:]:
                    dummy_edge = F.interpolate(
                        dummy_edge, size=xi_shape[2:],
                        mode='bilinear', align_corners=False
                    )
                current_edge = dummy_edge
            
            # 特征融合
            try:
                combined_xi = torch.cat([xi, current_edge], dim=1)
            except RuntimeError as e:
                print(f"特征融合失败: {e}")
                combined_xi = torch.cat([xi, torch.zeros_like(current_edge)], dim=1)
            
            # 分支预测
            pred_bbox = self.cv_bbox[i](combined_xi)    # [B, reg_max*4, H, W]
            pred_ft = self.cv_ft[i](combined_xi)        # [B, ft_length, H, W] 
            cnn_features = self.cv_feature[i](combined_xi)  # [B, 256, H, W]
            
            # 存储用于形状感知分类
            cnn_features_list.append(cnn_features)
            ft_preds_list.append(pred_ft)
            
            if self.enable_shape_learning:
                # 形状感知分类将在后续处理
                outputs.append(torch.cat((pred_bbox, pred_ft), 1))  # 暂时不包含分类
            else:
                # 传统分类
                pred_cls = self.cv_cls[i](combined_xi)    # [B, nc, H, W]
                outputs.append(torch.cat((pred_bbox, pred_ft, pred_cls), 1))
        
        # 形状感知分类处理（如果启用）
        shape_results = None
        if self.enable_shape_learning:
            # 将所有尺度的特征展平并拼接
            B = shape[0]
            all_cnn_features = []
            all_ft_predictions = []
            
            for i in range(self.nl):
                # CNN特征: [B, 256, H, W] -> [B, H*W, 256]
                cnn_feat = cnn_features_list[i].permute(0, 2, 3, 1).flatten(1, 2)
                all_cnn_features.append(cnn_feat)
                
                # 傅里叶系数: [B, ft_length, H, W] -> [B, H*W, ft_length]  
                ft_pred = ft_preds_list[i].permute(0, 2, 3, 1).flatten(1, 2)
                all_ft_predictions.append(ft_pred)
            
            # 拼接所有尺度
            concat_cnn_features = torch.cat(all_cnn_features, dim=1)  # [B, total_anchors, 256]
            concat_ft_predictions = torch.cat(all_ft_predictions, dim=1)  # [B, total_anchors, ft_length]
            
            # 形状感知分类
            shape_results = self.shape_classifier(concat_cnn_features, concat_ft_predictions)
            
            # 将分类结果重新组织回多尺度格式
            cls_logits = shape_results['fused_logits']  # [B, total_anchors, nc]
            
            # 分解回各个尺度
            start_idx = 0
            for i in range(self.nl):
                H, W = outputs[i].shape[2:]
                num_anchors = H * W
                
                # 提取当前尺度的分类结果
                current_cls = cls_logits[:, start_idx:start_idx + num_anchors, :]  # [B, H*W, nc]
                current_cls = current_cls.permute(0, 2, 1).view(B, self.nc, H, W)  # [B, nc, H, W]
                
                # 拼接到输出中
                outputs[i] = torch.cat((outputs[i], current_cls), 1)
                
                start_idx += num_anchors
        
        # 释放边缘特征引用
        if edge_features is not None:
            global_state.release_reference()
        
        if self.training:
            if self.enable_shape_learning:
                # 为了兼容UltraLytics的loss处理，我们需要将shape_results嵌入到outputs中
                # 或者使用正确的tuple格式
                return (shape_results, outputs)  # shape_results是dict，outputs是list - 符合预期模式
            else:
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
            
            if self.enable_shape_learning:
                return dbox, ft_pred, shape_results, outputs
            else:
                return dbox, ft_pred, cls_pred, outputs

    def bias_init(self):
        """初始化偏置"""
        if hasattr(self, 'stride') and self.stride.max() > 0:
            for i in range(self.nl):
                # 类别偏置初始化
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
