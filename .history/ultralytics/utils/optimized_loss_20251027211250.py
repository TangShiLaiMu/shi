"""
优化的损失函数，针对cls_loss初始爆炸问题
"""

import torch
import torch.nn as nn
from ultralytics.utils.loss import v8DetectionLoss


class OptimizedDetectionLoss(v8DetectionLoss):
    """
    优化的检测损失，针对以下场景：
    1. nc设置较大但实际使用类别较少
    2. 复杂模型架构导致初始训练不稳定
    3. 需要更快收敛的场景
    
    优化策略：
    1. 使用Focal Loss降低简单样本权重
    2. 添加Label Smoothing
    3. 渐进式损失权重（warm-up）
    4. 自适应类别平衡
    """
    
    def __init__(self, model, tal_topk=10, detect_only=False, 
                 use_focal_loss=True, focal_gamma=2.0, 
                 label_smoothing=0.0, cls_warmup_epochs=10):
        """
        Args:
            model: YOLO模型
            tal_topk: TaskAlignedAssigner的topk参数
            detect_only: 是否只使用Detect头
            use_focal_loss: 是否使用Focal Loss代替BCE
            focal_gamma: Focal Loss的gamma参数
            label_smoothing: 标签平滑系数 (0-0.1推荐)
            cls_warmup_epochs: 分类损失warm-up的epoch数
        """
        super().__init__(model, tal_topk, detect_only)
        
        self.use_focal_loss = use_focal_loss
        self.focal_gamma = focal_gamma
        self.label_smoothing = label_smoothing
        self.cls_warmup_epochs = cls_warmup_epochs
        self.current_epoch = 0
        
        # 如果使用focal loss，替换BCE
        if use_focal_loss:
            from ultralytics.utils.loss import FocalLoss
            self.focal = FocalLoss(self.bce, gamma=focal_gamma)
        
        print(f"✨ 使用OptimizedDetectionLoss:")
        print(f"  - Focal Loss: {use_focal_loss} (gamma={focal_gamma})")
        print(f"  - Label Smoothing: {label_smoothing}")
        print(f"  - Cls Warmup Epochs: {cls_warmup_epochs}")
    
    def set_epoch(self, epoch):
        """设置当前epoch，用于warm-up调度"""
        self.current_epoch = epoch
    
    def get_cls_weight(self):
        """
        计算分类损失的warm-up权重
        前期降低分类损失权重，让模型先学习bbox
        """
        if self.current_epoch >= self.cls_warmup_epochs:
            return 1.0
        else:
            # 线性warm-up
            return 0.1 + 0.9 * (self.current_epoch / self.cls_warmup_epochs)
    
    def __call__(self, preds, batch):
        """计算优化后的损失"""
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        feats = preds[1] if isinstance(preds, tuple) else preds
        
        # 安全检查
        if not feats or len(feats) == 0:
            try:
                model_param = next(self.model.parameters())
                dummy_loss = model_param.new_zeros(1, requires_grad=True) + model_param.abs().mean() * 1e-8
            except StopIteration:
                dummy_loss = torch.tensor(1e-7, device=self.device, requires_grad=True)
            loss_items = torch.zeros(3, device=self.device)
            return dummy_loss, loss_items
        
        pred_scores, pred_distri = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.nc, self.reg_max * 4), 1
        )
        
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        
        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        anchor_points, stride_tensor = self.make_anchors(feats, self.stride, 0.5)
        
        # Targets
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        
        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
        
        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )
        
        target_scores_sum = max(target_scores.sum(), 1)
        
        # === 优化的分类损失 ===
        
        # 1. Label Smoothing
        if self.label_smoothing > 0:
            target_scores = target_scores * (1 - self.label_smoothing) + self.label_smoothing / self.nc
        
        # 2. 使用Focal Loss或BCE
        if self.use_focal_loss:
            loss[1] = self.focal(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum
        else:
            loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum
        
        # 3. Warm-up权重调整
        cls_warmup_weight = self.get_cls_weight()
        
        # Bbox loss
        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask
            )
        
        # 应用损失权重
        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.cls * cls_warmup_weight  # cls gain with warmup
        loss[2] *= self.hyp.dfl  # dfl gain
        
        return loss.sum() * batch_size, loss.detach()
    
    def make_anchors(self, feats, strides, grid_cell_offset=0.5):
        """生成anchor points和stride tensor"""
        from ultralytics.utils.tal import make_anchors
        return make_anchors(feats, strides, grid_cell_offset)

