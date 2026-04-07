# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
YOLOv8傅里叶损失函数 - 简洁版
基于YOLOv5-FT的核心思想，适配YOLOv8的anchor-free架构

关键改进：
1. ✅ 使用TAL匹配结果（与Detect同步）
2. ✅ 使用GT bbox作为"伪anchor"（替代YOLOv5的真实anchor）
3. ✅ loop_loss旋转不变性
4. ✅ cm归一化（高低频权重）
5. ✅ 简洁明了的实现
"""

import torch
import torch.nn as nn
import math

from ultralytics.utils.loss import v8DetectionLoss


def loop_loss(n_loop, ft_coefs_labels, ft_coef_pi, cm=None, ec=0.1):
    """
    旋转不变性损失（YOLOv5-FT）
    
    通过n_loop次旋转找到GT与预测的最佳匹配
    
    Args:
        n_loop: 旋转次数（建议8）
        ft_coefs_labels: GT傅里叶系数 [nt, ft_len]，格式：[a0, c0, a1, b1, c1, d1, ...]
        ft_coef_pi: 预测的傅里叶系数 [nt, ft_len]
        cm: 系数权重 [term]，低阶权重大
        ec: 缩放因子
    
    Returns:
        最优旋转后的GT [nt, ft_len]
    """
    if n_loop == 0:
        return ft_coefs_labels
    
    nt = ft_coefs_labels.shape[0]
    if nt == 0:
        return ft_coefs_labels
    
    # 提取系数 (跳过a0, c0)
    coefs = ft_coefs_labels[:, 2:].view(nt, -1, 4)  # [nt, term, 4]
    a_ft = coefs[:, :, 0]  # [nt, term]
    b_ft = coefs[:, :, 1]
    c_ft = coefs[:, :, 2]
    d_ft = coefs[:, :, 3]
    
    # 存储所有旋转结果
    ft_coef_loop = torch.zeros([n_loop, nt, ft_coefs_labels.shape[1]], device=ft_coef_pi.device)
    ft_coef_loop[:, :, :2] = ft_coefs_labels[:, :2]  # a0, c0不变
    
    # 旋转变换
    for t in range(n_loop):
        term = a_ft.shape[1]
        angle = 2 * math.pi * t / n_loop
        
        for k in range(term):
            k_angle = (k + 1) * angle
            t_cos = math.cos(k_angle)
            t_sin = math.sin(k_angle)
            
            # 旋转公式
            ft_coef_loop[t, :, 2 + 4*k + 0] =  t_cos * a_ft[:, k] + t_sin * b_ft[:, k]
            ft_coef_loop[t, :, 2 + 4*k + 1] = -t_sin * a_ft[:, k] + t_cos * b_ft[:, k]
            ft_coef_loop[t, :, 2 + 4*k + 2] =  t_cos * c_ft[:, k] + t_sin * d_ft[:, k]
            ft_coef_loop[t, :, 2 + 4*k + 3] = -t_sin * c_ft[:, k] + t_cos * d_ft[:, k]
    
    # 计算每次旋转的损失
    loss_nt = torch.abs(ft_coef_loop - ft_coef_pi)  # [n_loop, nt, ft_len]
    
    # 应用cm归一化
    if cm is not None and cm.numel() > 0:
        term = cm.shape[0]
        loss_coef = loss_nt[:, :, 2:].view(n_loop, nt, term, 4)
        loss_coef = loss_coef / (ec + cm.view(1, 1, term, 1))
        loss_nt[:, :, 2:] = loss_coef.view(n_loop, nt, term * 4)
    
    loss_nt = loss_nt.mean(-1)  # [n_loop, nt]
    
    # 选择损失最小的旋转
    nt_indices = torch.argmin(loss_nt.T, dim=-1)  # [nt]
    ft_coef_min = ft_coef_loop[nt_indices, torch.arange(nt)]  # [nt, ft_len]
    
    return ft_coef_min


class FourierLossV8(v8DetectionLoss):
    """
    YOLOv8傅里叶损失函数 - 简洁版
    
    核心思想（从YOLOv5-FT移植）：
    1. 使用TAL匹配正样本
    2. 预测是相对值，乘以"伪anchor"（GT bbox）得到绝对值
    3. 与GT（绝对值）比较
    4. loop_loss旋转不变性 + cm归一化
    """
    
    def __init__(self, model, tal_topk=10):
        """
        初始化
        
        Args:
            model: 双头模型（Detect + FTInfer）
            tal_topk: TAL匹配的topk参数
        """
        super().__init__(model, tal_topk)
        
        # 获取傅里叶参数
        self._init_fourier_params(model)
        
        # 损失函数
        self.ftloss_xy = nn.SmoothL1Loss(reduction='mean')
        self.ftloss_coef = nn.SmoothL1Loss(reduction='mean')
        
        print(f"[FourierLossV8] 初始化完成:")
        print(f"  ft_coef={self.ft_coef}, n_loop={self.n_loop}")
        print(f"  ft_xy_weight={self.ft_xy_weight}, ft_coef_weight={self.ft_coef_weight}")
        print(f"  cm权重: {self.cm.tolist() if self.cm is not None else 'None'}")
    
    def _init_fourier_params(self, model):
        """从FTInfer头获取参数"""
        # 查找FTInfer头
        ftinfer_head = None
        for m in model.model if hasattr(model, 'model') else [model]:
            if hasattr(m, 'ft_coef'):
                ftinfer_head = m
                break
        
        if ftinfer_head:
            self.ft_coef = ftinfer_head.ft_coef
            self.ft_length = 2 + 4 * self.ft_coef
            self.n_loop = getattr(ftinfer_head, 'n_loop', 8)
            self.ec = getattr(ftinfer_head, 'ec', 0.1)
            
            # cm权重
            self.cm = getattr(ftinfer_head, 'cm', None)
            if self.cm is None:
                self.cm = torch.tensor([1.0 / (i + 1) for i in range(self.ft_coef)])
            
            # 损失权重
            self.ft_xy_weight = getattr(ftinfer_head, 'ft_xy_weight', 0.1)
            self.ft_coef_weight = getattr(ftinfer_head, 'ft_coef_weight', 0.004)
        else:
            # 默认值
            self.ft_coef = 4
            self.ft_length = 18
            self.n_loop = 8
            self.ec = 0.1
            self.cm = torch.tensor([1.0, 0.5, 0.333, 0.25])
            self.ft_xy_weight = 0.1
            self.ft_coef_weight = 0.004
            print("⚠️ [FourierLossV8] 未找到FTInfer头，使用默认参数")
    
    def __call__(self, preds, batch):
        """
        计算总损失
        
        Args:
            preds: [det_P3, det_P4, det_P5, ft_P3, ft_P4, ft_P5]
            batch: 包含'fourier_targets'和'ft_batch_idx'
        
        Returns:
            total_loss, loss_items
        """
        # 分离Detect和FTInfer预测
        if len(preds) == 6:
            detect_preds = preds[:3]
            fourier_preds = preds[3:]
            has_fourier = True
        else:
            detect_preds = preds[:3] if len(preds) >= 3 else preds
            fourier_preds = []
            has_fourier = False
        
        # ========== 1. 计算Detection损失 ==========
        device = batch['img'].device
        loss = torch.zeros(3, device=device)  # box, cls, dfl
        
        # 准备Detect预测
        pred_distri, pred_scores = torch.cat(
            [xi.view(detect_preds[0].shape[0], self.no, -1) for xi in detect_preds], 2
        ).split((self.reg_max * 4, self.nc), 1)
        
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        
        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(detect_preds[0].shape[2:], device=device, dtype=dtype) * self.stride[0]
        
        # 生成anchor points
        from ultralytics.utils.tal import make_anchors
        anchor_points, stride_tensor = make_anchors(detect_preds, self.stride, 0.5)
        
        # 准备targets
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        
        # TAL匹配
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )
        
        target_scores_sum = max(target_scores.sum(), 1)
        
        # Cls loss
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum
        
        # Bbox loss
        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask
            )
        
        # ========== 2. 计算Fourier损失 ==========
        fourier_xy_loss = torch.tensor(0.0, device=device)
        fourier_coef_loss = torch.tensor(0.0, device=device)
        
        if has_fourier and 'fourier_targets' in batch and fg_mask.sum() > 0:
            fourier_xy_loss, fourier_coef_loss = self._compute_fourier_loss(
                fourier_preds, batch, fg_mask, target_gt_idx, batch_size
            )
        
        # ========== 3. 合并损失 ==========
        # 应用Detection权重
        loss[0] *= self.hyp.get('box', 7.5) if isinstance(self.hyp, dict) else self.hyp.box
        loss[1] *= self.hyp.get('cls', 0.5) if isinstance(self.hyp, dict) else self.hyp.cls
        loss[2] *= self.hyp.get('dfl', 1.5) if isinstance(self.hyp, dict) else self.hyp.dfl
        
        # 计算总损失
        total_loss = (loss.sum() * batch_size + 
                     self.ft_xy_weight * fourier_xy_loss + 
                     self.ft_coef_weight * fourier_coef_loss)
        
        # 返回loss_items用于日志
        return total_loss, loss.detach()
    
    def _compute_fourier_loss(self, fourier_preds, batch, fg_mask, target_gt_idx, batch_size):
        """
        计算傅里叶损失（YOLOv5-FT风格）
        
        关键步骤：
        1. 使用TAL的fg_mask提取正样本
        2. 获取对应的GT傅里叶目标
        3. 获取对应的GT bbox作为"伪anchor"
        4. 预测 * 伪anchor = 绝对值
        5. 与GT（绝对值）比较
        6. loop_loss + cm归一化
        
        Args:
            fourier_preds: [ft_P3, ft_P4, ft_P5]，每个是 [bs, na, H, W, ft_len]
            batch: 包含'fourier_targets', 'ft_batch_idx', 'bboxes'
            fg_mask: TAL匹配的正样本mask [bs, N]
            target_gt_idx: 正样本对应的GT索引 [bs, N]
            batch_size: batch大小
        
        Returns:
            xy_loss, coef_loss
        """
        device = fourier_preds[0].device
        
        # 获取傅里叶目标
        fourier_targets = batch['fourier_targets'].to(device)  # [total_gt, ft_len]
        ft_batch_idx = batch.get('ft_batch_idx', batch['batch_idx']).to(device)
        gt_bboxes = batch['bboxes'].to(device)  # [total_gt, 4] xyxy归一化
        
        if fourier_targets.shape[0] == 0 or fg_mask.sum() == 0:
            return torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)
        
        # ========== 步骤1：展平FTInfer预测 ==========
        # FTInfer: [bs, na, H, W, ft_len] -> [bs, na*H*W, ft_len]
        all_ft_preds = []
        for ft_pred in fourier_preds:
            if ft_pred.dim() == 5:
                bs, na, h, w, ft_len = ft_pred.shape
                all_ft_preds.append(ft_pred.reshape(bs, na*h*w, ft_len))
            elif ft_pred.dim() == 4:  # 旧格式兼容
                bs, ft_len, h, w = ft_pred.shape
                all_ft_preds.append(ft_pred.permute(0, 2, 3, 1).reshape(bs, h*w, ft_len))
        
        all_ft_preds = torch.cat(all_ft_preds, dim=1)  # [bs, N_ft, ft_len]
        
        # ========== 步骤2：扩展fg_mask以匹配na=3 ==========
        # fg_mask: [bs, N_detect] -> [bs, na*N_detect]
        na = 3
        fg_mask_expanded = fg_mask.unsqueeze(2).repeat(1, 1, na).reshape(batch_size, -1)
        target_gt_idx_expanded = target_gt_idx.unsqueeze(2).repeat(1, 1, na).reshape(batch_size, -1)
        
        # ========== 步骤3：提取正样本 ==========
        matched_preds = []
        matched_targets = []
        matched_bboxes = []  # 用作伪anchor
        
        for b in range(batch_size):
            fg_mask_b = fg_mask_expanded[b]
            if fg_mask_b.sum() == 0:
                continue
            
            # 提取正样本预测
            ft_pred_pos = all_ft_preds[b][fg_mask_b]  # [M_b, ft_len]
            
            # 提取对应的GT索引
            target_gt_idx_b = target_gt_idx_expanded[b][fg_mask_b]
            
            # 获取该batch的傅里叶目标
            ft_mask_b = (ft_batch_idx == b)
            ft_targets_b = fourier_targets[ft_mask_b]
            gt_bboxes_b = gt_bboxes[ft_mask_b]
            
            if ft_targets_b.shape[0] == 0:
                continue
            
            # 映射到对应的GT
            for pos_idx in range(len(target_gt_idx_b)):
                gt_idx = target_gt_idx_b[pos_idx].item()
                if gt_idx >= ft_targets_b.shape[0]:
                    continue
                
                matched_preds.append(ft_pred_pos[pos_idx])
                matched_targets.append(ft_targets_b[gt_idx])
                matched_bboxes.append(gt_bboxes_b[gt_idx])
        
        if len(matched_preds) == 0:
            return torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)
        
        # 堆叠
        matched_preds = torch.stack(matched_preds, dim=0)  # [M, ft_len]
        matched_targets = torch.stack(matched_targets, dim=0)  # [M, ft_len]
        matched_bboxes = torch.stack(matched_bboxes, dim=0)  # [M, 4] xyxy归一化
        
        # ========== 步骤4：YOLOv5-FT风格的损失计算 ==========
        
        # 1. XY损失（中心点）
        ft_xy_pred = 0.5 + matched_preds[:, :2]  # 加0.5偏移（YOLOv5-FT风格）
        ft_xy_target = matched_targets[:, :2]
        xy_loss = self.ftloss_xy(ft_xy_pred, ft_xy_target)
        
        # 2. 系数损失
        # 🎯 关键：构造伪anchor [w,w,h,h]
        bbox_w = matched_bboxes[:, 2] - matched_bboxes[:, 0]  # [M]
        bbox_h = matched_bboxes[:, 3] - matched_bboxes[:, 1]  # [M]
        anchors_coef = torch.stack([bbox_w, bbox_w, bbox_h, bbox_h], dim=-1)  # [M, 4]
        anchors_coef = anchors_coef.unsqueeze(1).repeat(1, self.ft_coef, 1).view(-1, 4*self.ft_coef)  # [M, 4*ft_coef]
        
        # 🎯 关键：预测 * 伪anchor = 绝对值（模仿YOLOv5-FT的 pi_f * anchors）
        ft_coef_pred = matched_preds[:, 2:] * anchors_coef  # [M, 4*ft_coef]
        ft_coef_target = matched_targets[:, 2:]  # [M, 4*ft_coef] 已经是绝对值
        
        # 🎯 关键：loop_loss旋转不变性
        if self.n_loop > 0:
            cm_device = self.cm.to(device)
            ft_coef_target_rotated = loop_loss(
                self.n_loop,
                ft_coef_target,
                ft_coef_pred,
                cm_device,
                self.ec
            )
            coef_loss = self._ftloss_coef_cm(ft_coef_pred, ft_coef_target_rotated)
        else:
            coef_loss = self._ftloss_coef_cm(ft_coef_pred, ft_coef_target)
        
        return xy_loss, coef_loss
    
    def _ftloss_coef_cm(self, ft_coef_pred, ft_coef_target):
        """
        系数损失（cm归一化）- YOLOv5-FT风格
        
        对每组4个系数 [a_k, b_k, c_k, d_k] 分别计算损失，
        并用cm[k]进行归一化（低阶权重大）
        
        Args:
            ft_coef_pred: [M, 4*term]
            ft_coef_target: [M, 4*term]
        
        Returns:
            total_loss
        """
        term = ft_coef_pred.shape[-1] // 4
        total_loss = 0.0
        
        cm_device = self.cm.to(ft_coef_pred.device)
        
        for k in range(term):
            start_idx = 4 * k
            end_idx = 4 * (k + 1)
            
            pred_segment = ft_coef_pred[:, start_idx:end_idx]  # [M, 4]
            target_segment = ft_coef_target[:, start_idx:end_idx]  # [M, 4]
            
            # 🎯 关键：目标除以(ec + cm[k])进行归一化
            # 低阶(k=0): cm[0]=1.0 → 除以(0.1+1.0)=1.1 → 权重大
            # 高阶(k=3): cm[3]=0.25 → 除以(0.1+0.25)=0.35 → 权重小
            target_normalized = target_segment / (self.ec + cm_device[k])
            
            segment_loss = self.ftloss_coef(pred_segment, target_normalized)
            total_loss += segment_loss
        
        return total_loss


def build_fourier_loss_v8(model, **kwargs):
    """
    构建YOLOv8傅里叶损失函数
    
    Args:
        model: 双头模型
        **kwargs: 其他参数
    
    Returns:
        FourierLossV8实例
    """
    return FourierLossV8(model, **kwargs)

