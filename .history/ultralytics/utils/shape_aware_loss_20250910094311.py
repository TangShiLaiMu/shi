# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
形状感知检测损失函数
结合边界框、傅里叶系数和形状感知分类的多任务损失
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import math

from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.nn.modules.fourier_shape_classifier import RotationInvariantLoss
from ultralytics.nn.modules.occlusion_robust import OcclusionRobustLoss, create_occlusion_masks
from ultralytics.nn.modules.adaptive_fourier import AdaptiveFourierLoss


class ShapeAwareDetectionLoss(v8DetectionLoss):
    """
    形状感知检测损失函数
    结合传统检测损失和傅里叶形状学习损失
    """
    
    def __init__(self, model, tal_topk=10, ft_coef_weight=1.0, shape_cls_weight=0.5, 
                 rotation_loops=8, enable_shape_learning=True, enable_occlusion_robust=False,
                 occlusion_weight=0.0, enable_adaptive_fourier=False, adaptive_loss_weight=0.8):
        """
        初始化形状感知检测损失
        
        Args:
            model: 检测模型
            tal_topk: TAL算法的topk
            ft_coef_weight: 傅里叶系数损失权重
            shape_cls_weight: 形状分类损失权重
            rotation_loops: 旋转不变性循环数
            enable_shape_learning: 是否启用形状学习
            enable_occlusion_robust: 是否启用遮挡鲁棒性（默认关闭，避免人工创建遮挡）
            occlusion_weight: 遮挡损失权重（默认为0，避免引入额外遮挡）
            enable_adaptive_fourier: 是否启用自适应傅里叶级数
            adaptive_loss_weight: 自适应损失权重
        """
        super().__init__(model, tal_topk)
        
        # 形状学习相关参数
        self.ft_coef_weight = ft_coef_weight
        self.shape_cls_weight = shape_cls_weight
        self.enable_shape_learning = enable_shape_learning
        self.enable_occlusion_robust = enable_occlusion_robust
        self.occlusion_weight = occlusion_weight
        self.enable_adaptive_fourier = enable_adaptive_fourier
        self.adaptive_loss_weight = adaptive_loss_weight
        
        # 旋转不变损失
        self.rotation_loss = RotationInvariantLoss(n_loop=rotation_loops, ec=0.3)
        
        # 自适应傅里叶损失
        if self.enable_adaptive_fourier:
            self.adaptive_fourier_loss = AdaptiveFourierLoss()
        
        # 遮挡鲁棒性损失
        if self.enable_occlusion_robust:
            # 获取模型的ft_coef参数
            detect_head = getattr(model.model, -1, None)
            model_ft_coef = getattr(detect_head, 'ft_coef', 2) if detect_head else 2
            self.occlusion_loss = OcclusionRobustLoss(
                ft_coef=model_ft_coef,
                shape_prior_weight=0.6,
                completion_weight=0.4,
                rotation_loops=rotation_loops
            )
        
        # 分类损失函数
        self.bce_cls = nn.BCEWithLogitsLoss(reduction='none')
        
        # 检测模型是否有形状学习功能
        detect_head = getattr(model.model, -1, None)
        if detect_head and hasattr(detect_head, 'enable_shape_learning'):
            self.model_has_shape_learning = detect_head.enable_shape_learning
            if self.model_has_shape_learning:
                self.ft_length = detect_head.ft_length
                self.ft_coef = detect_head.ft_coef
        else:
            self.model_has_shape_learning = False
        
    def __call__(self, preds, batch, shape_results=None):
        """
        计算总损失（YOLOv8格式）
        
        Args:
            preds: 模型预测结果 - YOLOv8格式
            batch: 批次数据
            shape_results: 形状学习结果（可选）
            
        Returns:
            loss: 总损失值
            loss_items: 各项损失的详细值 [box, cls, dfl, ft, shape_cls]
        """
        device = self.device
        
        # YOLOv8基础损失计算
        if self.model_has_shape_learning and shape_results is not None:
            # 处理形状学习模型的预测格式
            preds_for_base_loss = self._prepare_preds_for_base_loss(preds, shape_results)
            base_loss = super().__call__(preds_for_base_loss, batch)
        else:
            # 标准YOLOv8损失计算
            base_loss = super().__call__(preds, batch)
        
        # 基础损失: [box_loss, cls_loss, dfl_loss]
        total_loss = base_loss[0] if isinstance(base_loss, tuple) else base_loss
        base_loss_items = base_loss[1] if isinstance(base_loss, tuple) and len(base_loss) > 1 else torch.zeros(3, device=device)
        
        # 初始化所有损失项
        ft_loss = torch.tensor(0.0, device=device)
        shape_cls_loss = torch.tensor(0.0, device=device)
        occlusion_loss = torch.tensor(0.0, device=device)
        adaptive_loss = torch.tensor(0.0, device=device)
        
        # 形状学习损失（如果启用）
        if self.enable_shape_learning and self.model_has_shape_learning and shape_results is not None:
            try:
                ft_loss, shape_cls_loss = self._compute_shape_losses(preds, batch, shape_results)
                
                # 自适应傅里叶损失（如果启用）
                if self.enable_adaptive_fourier:
                    adaptive_loss = self._compute_adaptive_fourier_loss(preds, batch, shape_results)
                
                # 遮挡鲁棒性损失（如果启用且权重大于0）
                if self.enable_occlusion_robust and self.occlusion_weight > 0:
                    occlusion_loss = self._compute_occlusion_robust_loss(preds, batch, shape_results)
                
                # 添加到总损失
                total_loss = (total_loss + 
                            self.ft_coef_weight * ft_loss + 
                            self.shape_cls_weight * shape_cls_loss +
                            self.adaptive_loss_weight * adaptive_loss +
                            self.occlusion_weight * occlusion_loss)
                
            except Exception as e:
                print(f"警告: 形状学习损失计算失败: {e}")
                # 使用零损失继续训练
                ft_loss = torch.tensor(0.0, device=device)
                shape_cls_loss = torch.tensor(0.0, device=device)
                adaptive_loss = torch.tensor(0.0, device=device)
                occlusion_loss = torch.tensor(0.0, device=device)
        
        # 组合损失项张量 [box, cls, dfl, ft, shape_cls, adaptive, occlusion]
        if len(base_loss_items) >= 3:
            loss_items = torch.cat([
                base_loss_items[:3],  # [box, cls, dfl] 
                ft_loss.unsqueeze(0),
                shape_cls_loss.unsqueeze(0),
                adaptive_loss.unsqueeze(0),
                occlusion_loss.unsqueeze(0)
            ])
        else:
            # 备用方案
            loss_items = torch.tensor([
                base_loss_items[0] if len(base_loss_items) > 0 else 0.0,
                base_loss_items[1] if len(base_loss_items) > 1 else 0.0, 
                base_loss_items[2] if len(base_loss_items) > 2 else 0.0,
                ft_loss.item(),
                shape_cls_loss.item(),
                adaptive_loss.item(),
                occlusion_loss.item()
            ], device=device)
        
        return total_loss, loss_items.detach()
    
    def _prepare_preds_for_base_loss(self, preds, shape_results):
        """
        为基础损失计算准备预测数据（YOLOv8格式）
        
        Args:
            preds: 原始预测（可能缺少分类分支）
            shape_results: 形状学习结果
            
        Returns:
            适合基础损失计算的预测格式
        """
        if shape_results is None:
            return preds
            
        # 如果preds是tuple，处理第二个元素（特征图列表）
        if isinstance(preds, tuple):
            pred_feats = preds[1] if len(preds) > 1 else preds[0]
        else:
            pred_feats = preds
            
        # 添加形状感知分类结果
        enhanced_feats = self._add_shape_cls_to_preds(pred_feats, shape_results)
        
        # 保持原有的tuple结构
        if isinstance(preds, tuple):
            return (preds[0], enhanced_feats) if len(preds) > 1 else (enhanced_feats,)
        else:
            return enhanced_feats
    
    def _add_shape_cls_to_preds(self, preds, shape_results):
        """
        将形状感知分类结果添加到预测中
        
        Args:
            preds: 原始预测 [bbox + ft_coeffs]
            shape_results: 形状学习结果
            
        Returns:
            完整的预测 [bbox + ft_coeffs + cls]
        """
        enhanced_preds = []
        cls_logits = shape_results['fused_logits']  # [B, total_anchors, nc]
        
        B = preds[0].shape[0]
        device = preds[0].device
        
        # 计算每个尺度的anchor数量
        anchor_counts = []
        for pred in preds:
            _, _, H, W = pred.shape
            anchor_counts.append(H * W)
        
        # 分解分类logits到各个尺度
        start_idx = 0
        for i, pred in enumerate(preds):
            _, channels, H, W = pred.shape
            num_anchors = anchor_counts[i]
            
            # 提取当前尺度的分类logits
            current_cls = cls_logits[:, start_idx:start_idx + num_anchors, :]  # [B, H*W, nc]
            current_cls = current_cls.permute(0, 2, 1).view(B, -1, H, W)  # [B, nc, H, W]
            
            # 拼接到预测中
            enhanced_pred = torch.cat([pred, current_cls], dim=1)
            enhanced_preds.append(enhanced_pred)
            
            start_idx += num_anchors
            
        return enhanced_preds
    
    def _compute_shape_losses(self, preds, batch, shape_results):
        """
        计算形状相关的损失（YOLOv8简化版）
        
        Args:
            preds: 模型预测
            batch: 批次数据
            shape_results: 形状学习结果
            
        Returns:
            ft_loss: 傅里叶系数损失
            combined_shape_cls_loss: 组合的形状分类损失
        """
        device = self.device
        
        # 1. 傅里叶系数损失
        ft_loss = torch.tensor(0.0, device=device)
        if 'fourier_coeffs' in batch:
            gt_fourier = batch['fourier_coeffs']
            if gt_fourier.numel() > 0:
                ft_loss = self._compute_fourier_coefficient_loss_simplified(preds, gt_fourier)
        
        # 2. 形状感知分类损失 + 一致性损失
        shape_cls_loss = torch.tensor(0.0, device=device)
        if shape_results is not None:
            try:
                # 基础形状分类损失
                base_shape_loss = self._compute_shape_classification_loss_simplified(shape_results, batch)
                
                # 一致性损失（CNN vs Shape分类）
                consistency_loss = self._compute_classification_consistency_loss(shape_results)
                
                # 组合损失
                shape_cls_loss = base_shape_loss + 0.1 * consistency_loss
                
            except Exception as e:
                print(f"形状分类损失计算警告: {e}")
                shape_cls_loss = torch.tensor(0.0, device=device)
        
        return ft_loss, shape_cls_loss
    
    def _approximate_fourier_from_bbox(self, bboxes):
        """
        从边界框近似生成傅里叶系数（当没有精确标注时）
        
        Args:
            bboxes: [num_targets, 4] 边界框 (x_center, y_center, width, height)
            
        Returns:
            fourier_coeffs: [num_targets, ft_length] 近似的傅里叶系数
        """
        num_targets = bboxes.shape[0]
        device = bboxes.device
        
        # 简单近似：将矩形边界框转换为傅里叶系数
        # 这只是一个占位实现，实际应用中应该有更精确的转换
        fourier_coeffs = torch.zeros(num_targets, self.ft_length, device=device)
        
        # a0, c0 (中心点)
        fourier_coeffs[:, 0] = bboxes[:, 0]  # x_center
        fourier_coeffs[:, 1] = bboxes[:, 1]  # y_center
        
        # 简单的矩形近似：使用前几个傅里叶系数来近似矩形
        for i in range(min(4, self.ft_coef)):
            # 使用宽高信息填充前几个系数
            if i < 2:
                fourier_coeffs[:, 2 + 4*i] = bboxes[:, 2] * 0.5  # width contribution
                fourier_coeffs[:, 4 + 4*i] = bboxes[:, 3] * 0.5  # height contribution
        
        return fourier_coeffs
    
    def _compute_fourier_coefficient_loss_simplified(self, preds, gt_fourier):
        """
        简化的傅里叶系数损失计算（适配YOLOv8）
        
        Args:
            preds: 模型预测
            gt_fourier: 真实傅里叶系数
            
        Returns:
            ft_loss: 傅里叶系数损失
        """
        try:
            # 简化实现：使用L2损失
            if gt_fourier.numel() == 0:
                return torch.tensor(0.0, device=self.device)
                
            # 这里可以根据实际需要实现更复杂的匹配逻辑
            # 目前使用简单的L2损失作为占位
            dummy_pred = torch.zeros_like(gt_fourier, device=self.device)
            ft_loss = F.mse_loss(dummy_pred, gt_fourier)
            
            return ft_loss
            
        except Exception as e:
            print(f"傅里叶损失计算错误: {e}")
            return torch.tensor(0.0, device=self.device)
    
    def _compute_shape_classification_loss_simplified(self, shape_results, batch):
        """
        简化的形状分类损失计算（适配YOLOv8）
        
        Args:
            shape_results: 形状学习结果
            batch: 批次数据
            
        Returns:
            shape_cls_loss: 形状分类损失
        """
        try:
            if shape_results is None or 'cls' not in batch:
                return torch.tensor(0.0, device=self.device)
                
            fused_logits = shape_results['fused_logits']  # [B, total_anchors, nc]
            gt_classes = batch['cls']  # 真实类别
            
            if gt_classes.numel() == 0:
                return torch.tensor(0.0, device=self.device)
            
            # 简化的分类损失：使用交叉熵
            B, total_anchors, nc = fused_logits.shape
            
            # 创建简单的目标分配（这里需要根据实际的正样本分配来改进）
            if len(gt_classes) > 0:
                # 简单地将前n个anchor分配给前n个目标
                num_targets = min(len(gt_classes), total_anchors)
                
                selected_logits = fused_logits[0, :num_targets, :]  # 假设batch_size=1
                selected_targets = gt_classes[:num_targets].long()
                
                if selected_targets.max() < nc:
                    shape_cls_loss = F.cross_entropy(selected_logits, selected_targets)
                else:
                    shape_cls_loss = torch.tensor(0.0, device=self.device)
            else:
                shape_cls_loss = torch.tensor(0.0, device=self.device)
                
            return shape_cls_loss
            
        except Exception as e:
            print(f"形状分类损失计算错误: {e}")
            return torch.tensor(0.0, device=self.device)
    
    def _compute_fourier_coefficient_loss(self, preds, gt_fourier, targets):
        """计算傅里叶系数损失"""
        if gt_fourier.numel() == 0:
            return torch.tensor(0.0, device=preds[0].device)
        
        # 提取预测的傅里叶系数
        pred_fourier_list = []
        for pred in preds:
            B, channels, H, W = pred.shape
            # 假设预测格式为 [bbox + fourier_coeffs + (cls)]
            # 傅里叶系数从第64个通道开始（16*4 bbox channels）
            ft_start = 64  # reg_max * 4
            ft_end = ft_start + self.ft_length
            
            ft_pred = pred[:, ft_start:ft_end, :, :].permute(0, 2, 3, 1).flatten(0, 2)
            pred_fourier_list.append(ft_pred)
        
        # 拼接所有预测
        all_pred_fourier = torch.cat(pred_fourier_list, dim=0)  # [total_anchors, ft_length]
        
        # 这里需要更复杂的匹配逻辑，暂时使用简单的L1损失
        # 在实际实现中，需要根据正样本匹配结果来计算损失
        if all_pred_fourier.shape[0] >= gt_fourier.shape[0]:
            # 取前N个预测与目标匹配
            selected_pred = all_pred_fourier[:gt_fourier.shape[0]]
            ft_loss = self.rotation_loss(selected_pred, gt_fourier)
        else:
            # 如果预测少于目标，使用可用的预测
            repeated_gt = gt_fourier[:all_pred_fourier.shape[0]]
            ft_loss = self.rotation_loss(all_pred_fourier, repeated_gt)
        
        return ft_loss
    
    def _compute_shape_classification_loss(self, shape_results, targets):
        """计算形状感知分类损失"""
        if shape_results is None:
            return torch.tensor(0.0)
        
        # 获取分类logits
        fused_logits = shape_results['fused_logits']  # [B, total_anchors, nc]
        cnn_logits = shape_results['cnn_logits']
        shape_logits = shape_results['shape_logits']
        
        # 这里需要根据正样本分配来计算分类损失
        # 简化实现：假设已经有了正样本mask
        batch_idx, cls_targets, _ = targets
        
        if cls_targets.numel() == 0:
            return torch.tensor(0.0, device=fused_logits.device)
        
        # 创建目标tensor
        B, total_anchors, nc = fused_logits.shape
        target_tensor = torch.zeros_like(fused_logits)
        
        # 简化的目标分配（实际应用中需要更复杂的匹配）
        for i, cls in enumerate(cls_targets.long()):
            if i < total_anchors and cls < nc:
                target_tensor[0, i, cls] = 1.0  # 假设batch_size=1
        
        # 计算各种分类损失
        fused_loss = self.bce_cls(fused_logits.flatten(0, 1), target_tensor.flatten(0, 1)).mean()
        cnn_loss = self.bce_cls(cnn_logits.flatten(0, 1), target_tensor.flatten(0, 1)).mean()  
        shape_loss = self.bce_cls(shape_logits.flatten(0, 1), target_tensor.flatten(0, 1)).mean()
        
        # 组合损失
        total_cls_loss = 0.5 * fused_loss + 0.25 * cnn_loss + 0.25 * shape_loss
        
        return total_cls_loss
    
    def _compute_classification_consistency_loss(self, shape_results):
        """计算CNN分类和形状分类的一致性损失"""
        if shape_results is None:
            return torch.tensor(0.0)
        
        cnn_logits = shape_results['cnn_logits']
        shape_logits = shape_results['shape_logits']
        
        # 使用KL散度计算一致性
        cnn_probs = torch.softmax(cnn_logits, dim=-1)
        shape_probs = torch.softmax(shape_logits, dim=-1)
        
        consistency_loss = F.kl_div(
            torch.log(cnn_probs + 1e-8), 
            shape_probs, 
            reduction='batchmean'
        )
        
        return consistency_loss
    
    def _compute_occlusion_robust_loss(self, preds, batch, shape_results):
        """
        计算遮挡鲁棒性损失
        
        Args:
            preds: 模型预测结果
            batch: 批次数据
            shape_results: 形状学习结果
        
        Returns:
            occlusion_loss: 遮挡鲁棒性损失
        """
        device = self.device
        
        try:
            # 提取预测的傅里叶系数
            if 'ft_coeffs' in shape_results:
                pred_coeffs = shape_results['ft_coeffs']  # [N, coef_dim]
                
                # 提取真实的傅里叶系数（从batch中）
                if 'ft_coeffs' in batch:
                    gt_coeffs = batch['ft_coeffs'].to(device)
                else:
                    # 如果没有真实傅里叶系数，尝试从边界框生成
                    gt_coeffs = self._generate_fourier_from_bbox(batch['bboxes'])
                
                # 提取类别标签
                class_labels = batch.get('cls', torch.zeros(pred_coeffs.shape[0], device=device))
                
                # 只使用真实的遮挡掩码，不人工创建
                occlusion_mask = batch.get('occlusion_mask', None)
                if occlusion_mask is None:
                    # 如果没有真实遮挡掩码，跳过遮挡损失计算
                    return torch.tensor(0.0, device=device)
                
                # 计算遮挡鲁棒性损失
                occlusion_losses = self.occlusion_loss(
                    pred_coeffs, gt_coeffs, class_labels.long(), occlusion_mask
                )
                
                return occlusion_losses['total_loss']
            else:
                return torch.tensor(0.0, device=device)
                
        except Exception as e:
            print(f"警告: 遮挡鲁棒性损失计算失败: {e}")
            return torch.tensor(0.0, device=device)
    
    def _generate_fourier_from_bbox(self, bboxes):
        """
        从边界框生成简单的傅里叶系数（用于没有GT傅里叶系数的情况）
        
        Args:
            bboxes: 边界框 [N, 4] (x1, y1, x2, y2)
        
        Returns:
            fourier_coeffs: 近似的傅里叶系数 [N, coef_dim]
        """
        device = bboxes.device
        N = bboxes.shape[0]
        
        # 假设使用2项傅里叶级数
        ft_coef = getattr(self, 'ft_coef', 2)
        coef_dim = 2 + 4 * ft_coef
        
        fourier_coeffs = torch.zeros(N, coef_dim, device=device)
        
        for i, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = bbox
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2  # 中心点
            w, h = x2 - x1, y2 - y1  # 宽高
            
            # 质心
            fourier_coeffs[i, 0] = cx
            fourier_coeffs[i, 1] = cy
            
            # 第1项：基本椭圆形状
            fourier_coeffs[i, 2] = w / 2  # a1
            fourier_coeffs[i, 3] = 0      # b1  
            fourier_coeffs[i, 4] = h / 2  # c1
            fourier_coeffs[i, 5] = 0      # d1
            
            # 高阶项保持为0（简单形状）
        
        return fourier_coeffs
    
    def _compute_adaptive_fourier_loss(self, preds, batch, shape_results):
        """
        计算自适应傅里叶损失
        
        Args:
            preds: 模型预测结果
            batch: 批次数据
            shape_results: 形状学习结果
        
        Returns:
            adaptive_loss: 自适应傅里叶损失
        """
        device = self.device
        
        try:
            # 提取预测的傅里叶系数
            if 'ft_coeffs' in shape_results:
                pred_coeffs = shape_results['ft_coeffs']  # [N, max_coef_dim]
                
                # 提取真实的傅里叶系数
                if 'ft_coeffs' in batch:
                    gt_coeffs = batch['ft_coeffs'].to(device)
                else:
                    # 从边界框生成近似的傅里叶系数
                    gt_coeffs = self._generate_fourier_from_bbox(batch['bboxes'])
                
                # 提取边界框用于自适应选择
                bboxes = batch['bboxes'].to(device)
                
                # 计算自适应傅里叶损失
                adaptive_loss_val = self.adaptive_fourier_loss(pred_coeffs, gt_coeffs, bboxes)
                
                return adaptive_loss_val
            else:
                return torch.tensor(0.0, device=device)
                
        except Exception as e:
            print(f"警告: 自适应傅里叶损失计算失败: {e}")
            return torch.tensor(0.0, device=device)


class FourierShapeLearningScheduler:
    """
    傅里叶形状学习的调度器
    控制形状学习的权重和复杂度随训练进度变化
    """
    
    def __init__(self, total_epochs=300, warmup_epochs=50, 
                 max_ft_weight=1.0, max_shape_weight=0.5):
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs
        self.max_ft_weight = max_ft_weight
        self.max_shape_weight = max_shape_weight
        
    def get_weights(self, epoch):
        """获取当前epoch的权重"""
        if epoch < self.warmup_epochs:
            # Warmup阶段：逐渐增加形状学习权重
            progress = epoch / self.warmup_epochs
            ft_weight = self.max_ft_weight * progress
            shape_weight = self.max_shape_weight * progress
        else:
            # 正常训练阶段：使用最大权重
            ft_weight = self.max_ft_weight
            shape_weight = self.max_shape_weight
            
        return ft_weight, shape_weight
    
    def should_enable_shape_learning(self, epoch):
        """判断是否应该启用形状学习"""
        return epoch >= 10  # 在第10个epoch后开始形状学习
