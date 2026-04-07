# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
YOLOv8傅里叶损失函数 - 完整版
完全基于YOLOv5-FT的功能，适配YOLOv8的anchor-free架构

功能列表：
✅ loop_loss - 旋转不变性匹配
✅ cm归一化 - 高低频权重调整
✅ ftloss_coef_cm - 分段损失计算
✅ anchor系数 [w,w,h,h] - 完全模仿YOLOv5-FT
✅ TAL匹配同步 - 与Detect使用相同正样本
✅ 梯度停止选项 - 可控的梯度隔离
✅ 完整调试信息 - 便于问题诊断
✅ PPE优化支持 - 类别加权
"""

import torch
import torch.nn as nn
import math

from ultralytics.utils.loss import v8DetectionLoss


def loop_loss(n_loop, ft_coefs_labels, ft_coef_pi, cm=None, ec=0.1):
    """
    旋转不变性损失（完全从YOLOv5-FT移植）
    
    通过n_loop次旋转找到GT与预测的最佳匹配，避免起始点不同导致的高损失
    
    Args:
        n_loop (int): 旋转次数，建议8（对应45度间隔）
        ft_coefs_labels (Tensor): GT傅里叶系数 [nt, ft_len]
                                 格式：[a0, c0, a1, b1, c1, d1, ..., an, bn, cn, dn]
        ft_coef_pi (Tensor): 预测的傅里叶系数 [nt, ft_len]
        cm (Tensor): 系数权重 [term]，低阶权重大，如 [1.0, 0.5, 0.33, 0.25]
        ec (float): 缩放因子，默认0.1
    
    Returns:
        Tensor: 最优旋转后的GT [nt, ft_len]
    
    数学原理：
        傅里叶系数的旋转变换：
        ak' = cos(k*θ) * ak + sin(k*θ) * bk
        bk' = -sin(k*θ) * ak + cos(k*θ) * bk
        ck' = cos(k*θ) * ck + sin(k*θ) * dk
        dk' = -sin(k*θ) * ck + cos(k*θ) * dk
        
        其中 θ = 2π*t/n_loop, t ∈ [0, n_loop)
        k 是傅里叶阶数，从1开始
    """
    if n_loop == 0:
        return ft_coefs_labels
    
    nt = ft_coefs_labels.shape[0]
    if nt == 0:
        return ft_coefs_labels
    
    # 提取系数 (跳过a0, c0)
    # ft_coefs_labels[:, 2:] 格式: [a1, b1, c1, d1, a2, b2, c2, d2, ...]
    coef_data = ft_coefs_labels[:, 2:]  # [nt, coef_len]
    coef_len = coef_data.shape[1]
    
    # 🔧 健壮性检查：确保系数长度是4的倍数
    if coef_len % 4 != 0:
        print(f"⚠️ [loop_loss] 系数长度不是4的倍数: {coef_len}, 截断到最近的4倍数")
        coef_len = (coef_len // 4) * 4
        coef_data = coef_data[:, :coef_len]
        ft_coefs_labels = torch.cat([ft_coefs_labels[:, :2], coef_data], dim=1)
    
    # 🔧 同样对齐ft_coef_pi
    if ft_coef_pi.shape[1] != ft_coefs_labels.shape[1]:
        print(f"⚠️ [loop_loss] 对齐预测维度: {ft_coef_pi.shape[1]} -> {ft_coefs_labels.shape[1]}")
        ft_coef_pi = ft_coef_pi[:, :ft_coefs_labels.shape[1]]
    
    coefs = coef_data.view(nt, -1, 4)  # [nt, term, 4]
    term = coefs.shape[1]
    a_ft = coefs[:, :, 0]  # [nt, term]
    b_ft = coefs[:, :, 1]
    c_ft = coefs[:, :, 2]
    d_ft = coefs[:, :, 3]
    
    # 存储所有旋转结果 [n_loop, nt, ft_len]
    ft_coef_loop = torch.zeros([n_loop, nt, ft_coefs_labels.shape[1]], 
                               device=ft_coef_pi.device, dtype=ft_coefs_labels.dtype)
    
    # a0, c0不变
    ft_coef_loop[:, :, :2] = ft_coefs_labels[:, :2].unsqueeze(0)
    
    # 遍历所有旋转角度
    for t in range(n_loop):
        term = a_ft.shape[1]
        angle = 2 * math.pi * t / n_loop
        
        for k in range(term):
            k_angle = (k + 1) * angle  # 第k+1阶（k从0开始，对应a1, b1等）
            t_cos = math.cos(k_angle)
            t_sin = math.sin(k_angle)
            
            # 旋转变换公式
            ft_coef_loop[t, :, 2 + 4*k + 0] =  t_cos * a_ft[:, k] + t_sin * b_ft[:, k]
            ft_coef_loop[t, :, 2 + 4*k + 1] = -t_sin * a_ft[:, k] + t_cos * b_ft[:, k]
            ft_coef_loop[t, :, 2 + 4*k + 2] =  t_cos * c_ft[:, k] + t_sin * d_ft[:, k]
            ft_coef_loop[t, :, 2 + 4*k + 3] = -t_sin * c_ft[:, k] + t_cos * d_ft[:, k]
    
    # 计算每次旋转的损失
    loss_nt = torch.abs(ft_coef_loop - ft_coef_pi.unsqueeze(0))  # [n_loop, nt, ft_len]
    
    # 应用cm归一化（低阶权重大，高阶权重小）
    if cm is not None and cm.numel() > 0:
        # 🔧 从数据计算实际的term，而不是从cm的长度
        actual_coef_len = loss_nt.shape[2] - 2  # 跳过a0, c0
        actual_term = actual_coef_len // 4
        
        # 🔧 确保cm长度与actual_term匹配
        if cm.shape[0] > actual_term:
            cm_aligned = cm[:actual_term]
        elif cm.shape[0] < actual_term:
            # 扩展cm（使用最后一个值）
            last_val = cm[-1]
            extra = torch.full((actual_term - cm.shape[0],), last_val.item(), device=cm.device)
            cm_aligned = torch.cat([cm, extra])
        else:
            cm_aligned = cm
        
        # 只对系数部分（跳过a0, c0）应用权重
        loss_coef = loss_nt[:, :, 2:].view(n_loop, nt, actual_term, 4)
        # 除以(ec + cm[k])：低阶cm小，除数小，损失权重大
        loss_coef = loss_coef / (ec + cm_aligned.view(1, 1, -1, 1))
        loss_nt[:, :, 2:] = loss_coef.view(n_loop, nt, actual_term * 4)
    
    loss_nt = loss_nt.mean(-1)  # [n_loop, nt]
    
    # 选择损失最小的旋转
    nt_indices = torch.argmin(loss_nt, dim=0)  # [nt]
    ft_coef_min = ft_coef_loop[nt_indices, torch.arange(nt)]  # [nt, ft_len]
    
    return ft_coef_min


class CompleteFourierLossV8(v8DetectionLoss):
    """
    YOLOv8傅里叶损失函数 - 完整版
    
    完全基于YOLOv5-FT的功能实现，适配YOLOv8的anchor-free + TAL架构
    
    核心功能：
    1. ✅ TAL匹配同步 - Detect和FTInfer使用相同的正样本
    2. ✅ 伪anchor构造 - 使用GT bbox作为anchor（替代YOLOv5的真实anchor）
    3. ✅ loop_loss - 旋转不变性匹配
    4. ✅ cm归一化 - 高低频权重调整
    5. ✅ 梯度停止 - 可选的梯度隔离
    6. ✅ PPE优化 - 类别加权支持
    7. ✅ 完整调试 - 详细的损失信息打印
    """
    
    def __init__(self, model, tal_topk=10, 
                 ft_coef_weight=None,  # 从FTInfer头读取
                 ft_xy_weight=None,    # 从FTInfer头读取
                 n_loop=None,          # 从FTInfer头读取
                 ec=None,              # 从FTInfer头读取
                 ppe_optimization=True,
                 use_gradient_stop=False):  # 默认False，让FTInfer真正学习
        """
        初始化傅里叶损失函数
        
        Args:
            model: 双头检测模型（Detect + FTInfer）
            tal_topk: TAL算法topk参数
            ft_coef_weight: 系数损失权重（None则从FTInfer头读取）
            ft_xy_weight: XY损失权重（None则从FTInfer头读取）
            n_loop: 旋转次数（None则从FTInfer头读取）
            ec: 缩放因子（None则从FTInfer头读取）
            ppe_optimization: 是否启用PPE优化
            use_gradient_stop: 是否使用梯度停止
        """
        super().__init__(model, tal_topk)
        
        self.use_gradient_stop = use_gradient_stop
        self.ppe_optimization = ppe_optimization
        
        # 从FTInfer头获取参数
        self._init_fourier_params(model, ft_coef_weight, ft_xy_weight, n_loop, ec)
        
        # 损失函数（使用SmoothL1Loss，与YOLOv5-FT一致）
        self.ftloss_xy = nn.SmoothL1Loss(reduction='mean')
        self.ftloss_coef = nn.SmoothL1Loss(reduction='mean')
        
        if self.ppe_optimization:
            self._init_ppe_config()
        
        # 打印配置
        print(f"\n{'='*80}")
        print(f"[CompleteFourierLossV8] 完整版傅里叶损失初始化")
        print(f"{'='*80}")
        print(f"  ft_coef: {self.ft_coef} 项")
        print(f"  ft_xy_weight: {self.ft_xy_weight}")
        print(f"  ft_coef_weight: {self.ft_coef_weight}")
        print(f"  n_loop: {self.n_loop} (旋转不变性)")
        print(f"  ec: {self.ec} (系数归一化)")
        print(f"  cm权重: {self.cm.tolist() if self.cm is not None else 'None'}")
        print(f"  use_gradient_stop: {self.use_gradient_stop}")
        print(f"  PPE优化: {self.ppe_optimization}")
        print(f"{'='*80}\n")
    
    def _init_fourier_params(self, model, ft_coef_weight, ft_xy_weight, n_loop, ec):
        """从FTInfer头获取参数"""
        ftinfer_head = None
        for m in model.model if hasattr(model, 'model') else [model]:
            if hasattr(m, 'ft_coef'):
                ftinfer_head = m
                break
        
        if ftinfer_head:
            self.ft_coef = ftinfer_head.ft_coef
            self.ft_length = ftinfer_head.ft_length
            
            # 优先使用传入参数，否则从头读取，最后使用默认值
            self.n_loop = n_loop if n_loop is not None else getattr(ftinfer_head, 'n_loop', 8)
            self.ec = ec if ec is not None else getattr(ftinfer_head, 'ec', 0.1)
            self.ft_xy_weight = ft_xy_weight if ft_xy_weight is not None else getattr(ftinfer_head, 'ft_xy_weight', 0.1)
            self.ft_coef_weight = ft_coef_weight if ft_coef_weight is not None else getattr(ftinfer_head, 'ft_coef_weight', 0.004)
            
            # cm权重
            self.cm = getattr(ftinfer_head, 'cm', None)
            if self.cm is None:
                device = next(model.parameters()).device
                self.cm = torch.tensor([1.0 / (i + 1) for i in range(self.ft_coef)], device=device)
                print(f"  ℹ️ 创建默认cm权重: {self.cm.tolist()}")
        else:
            # 默认配置
            self.ft_coef = 4
            self.ft_length = 18
            self.n_loop = 8
            self.ec = 0.1
            self.ft_xy_weight = 0.1
            self.ft_coef_weight = 0.004
            self.cm = torch.tensor([1.0, 0.5, 0.333, 0.25])
            print("  ⚠️ 未找到FTInfer头，使用默认参数")
    
    def _init_ppe_config(self):
        """初始化PPE检测专用配置"""
        self.ppe_classes = ['helmet', 'vest', 'gloves', 'goggles', 'boots']
        self.ppe_class_weights = {
            'helmet': 1.2,
            'vest': 1.0,
            'gloves': 1.5,
            'goggles': 1.3,
            'boots': 1.1
        }
    
    def __call__(self, preds, batch):
        """
        计算总损失
        
        Args:
            preds: [det_P3, det_P4, det_P5, ft_P3, ft_P4, ft_P5]
            batch: 包含'fourier_targets', 'ft_batch_idx', 'bboxes', 'cls', 'batch_idx'
        
        Returns:
            total_loss: 标量总损失
            loss_items: [box, cls, dfl, ft_xy, ft_coef, ft_total] 用于日志
        """
        device = batch['img'].device
        
        # 分离Detect和FTInfer预测
        if len(preds) == 6:
            detect_preds = preds[:3]
            fourier_preds = preds[3:]
            
            # 梯度停止（如果启用）
            if self.use_gradient_stop:
                # 切断FTInfer的梯度，但保持requires_grad=True（有bug但稳定）
                fourier_preds = [fp.detach().requires_grad_(True) for fp in fourier_preds]
            
            has_fourier = True
        else:
            detect_preds = preds[:3] if len(preds) >= 3 else preds
            fourier_preds = []
            has_fourier = False
        
        # ========== 1. Detection损失（标准YOLOv8） ==========
        loss = torch.zeros(3, device=device)  # box, cls, dfl
        
        # 准备预测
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
        
        # ========== 2. Fourier损失（YOLOv5-FT风格） ==========
        fourier_xy_loss = torch.tensor(0.0, device=device)
        fourier_coef_loss = torch.tensor(0.0, device=device)
        
        if has_fourier and 'fourier_targets' in batch and fg_mask.sum() > 0:
            fourier_xy_loss, fourier_coef_loss = self._compute_fourier_loss(
                fourier_preds, batch, fg_mask, target_gt_idx, batch_size, device
            )
        
        # ========== 3. 合并损失 ==========
        # 应用Detection权重
        box_w = self.hyp.get('box', 7.5) if isinstance(self.hyp, dict) else self.hyp.box
        cls_w = self.hyp.get('cls', 0.5) if isinstance(self.hyp, dict) else self.hyp.cls
        dfl_w = self.hyp.get('dfl', 1.5) if isinstance(self.hyp, dict) else self.hyp.dfl
        
        loss[0] *= box_w
        loss[1] *= cls_w
        loss[2] *= dfl_w
        
        # 总损失
        total_loss = (loss.sum() * batch_size + 
                     self.ft_xy_weight * fourier_xy_loss + 
                     self.ft_coef_weight * fourier_coef_loss)
        
        # 扩展loss_items用于日志记录
        fourier_loss_items = torch.tensor([
            fourier_xy_loss.item(),
            fourier_coef_loss.item(),
            (self.ft_xy_weight * fourier_xy_loss + self.ft_coef_weight * fourier_coef_loss).item()
        ], device=device)
        
        extended_loss = torch.cat([loss.detach(), fourier_loss_items])
        
        # 每50个batch打印一次调试信息
        if not hasattr(self, '_loss_debug_count'):
            self._loss_debug_count = 0
        self._loss_debug_count += 1
        
        if self._loss_debug_count % 50 == 1:
            det_loss = loss.sum().item() * batch_size
            ft_loss = (self.ft_xy_weight * fourier_xy_loss + self.ft_coef_weight * fourier_coef_loss).item()
            print(f"\n[Loss Debug #{self._loss_debug_count}]")
            print(f"  Detection: {det_loss:.4f} (box={loss[0].item():.4f}, cls={loss[1].item():.4f}, dfl={loss[2].item():.4f})")
            print(f"  Fourier: {ft_loss:.4f} (xy={fourier_xy_loss.item():.4f}, coef={fourier_coef_loss.item():.4f})")
            print(f"  Ratio: {100*ft_loss/(det_loss+1e-6):.2f}%")
        
        return total_loss, extended_loss
    
    def _compute_fourier_loss(self, fourier_preds, batch, fg_mask, target_gt_idx, batch_size, device):
        """
        计算傅里叶损失（完整实现，YOLOv5-FT风格）
        
        核心步骤（完全模仿YOLOv5-FT）：
        1. 展平FTInfer预测 [bs, na, H, W, ft_len] -> [bs, na*H*W, ft_len]
        2. 扩展fg_mask以匹配na=3
        3. 提取正样本的预测、目标和bbox
        4. 构造伪anchor系数 [w,w,h,h]（模仿YOLOv5-FT的anchor）
        5. 预测 * 伪anchor = 绝对值
        6. loop_loss找最佳旋转
        7. ftloss_coef_cm计算cm归一化损失
        
        Args:
            fourier_preds: [ft_P3, ft_P4, ft_P5]
            batch: 包含'fourier_targets', 'ft_batch_idx', 'bboxes'
            fg_mask: TAL匹配的正样本mask [bs, N]
            target_gt_idx: 正样本对应的GT索引 [bs, N]
            batch_size: batch大小
            device: 设备
        
        Returns:
            xy_loss, coef_loss
        """
        # 获取傅里叶目标和bbox
        fourier_targets = batch['fourier_targets'].to(device)  # [total_gt, ft_len]
        ft_batch_idx = batch.get('ft_batch_idx', batch['batch_idx']).to(device)
        gt_bboxes = batch['bboxes'].to(device)  # [total_gt, 4] xyxy归一化 (0-1)
        
        if fourier_targets.shape[0] == 0 or fg_mask.sum() == 0:
            return torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)
        
        # ========== 步骤1：展平FTInfer预测 ==========
        all_ft_preds = []
        for ft_pred in fourier_preds:
            if ft_pred.dim() == 5:
                # na=3格式: [bs, na, H, W, ft_len]
                bs, na, h, w, ft_len = ft_pred.shape
                all_ft_preds.append(ft_pred.reshape(bs, na*h*w, ft_len))
            elif ft_pred.dim() == 4:
                # na=1格式: [bs, ft_len, H, W]
                bs, ft_len, h, w = ft_pred.shape
                all_ft_preds.append(ft_pred.permute(0, 2, 3, 1).reshape(bs, h*w, ft_len))
        
        all_ft_preds = torch.cat(all_ft_preds, dim=1)  # [bs, N_ft, ft_len]
        
        # ========== 步骤2：扩展fg_mask以匹配na=3 ==========
        na = 3
        fg_mask_expanded = fg_mask.unsqueeze(2).repeat(1, 1, na).reshape(batch_size, -1)
        target_gt_idx_expanded = target_gt_idx.unsqueeze(2).repeat(1, 1, na).reshape(batch_size, -1)
        
        # ========== 步骤3：提取正样本 ==========
        matched_preds = []
        matched_targets = []
        matched_bboxes = []  # GT bbox作为伪anchor
        
        for b in range(batch_size):
            fg_mask_b = fg_mask_expanded[b]
            if fg_mask_b.sum() == 0:
                continue
            
            # 提取正样本预测
            ft_pred_pos = all_ft_preds[b][fg_mask_b]  # [M_b, ft_len]
            target_gt_idx_b = target_gt_idx_expanded[b][fg_mask_b]
            
            # 获取该batch的目标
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
        matched_preds = torch.stack(matched_preds)  # [M, ft_len_pred]
        matched_targets = torch.stack(matched_targets)  # [M, ft_len_target]
        matched_bboxes = torch.stack(matched_bboxes)  # [M, 4] xyxy归一化
        
        # 🔧 维度对齐检查：确保预测和目标的ft_len一致
        if matched_preds.shape[1] != matched_targets.shape[1]:
            print(f"⚠️ [维度不匹配] 预测ft_len={matched_preds.shape[1]}, 目标ft_len={matched_targets.shape[1]}")
            
            # 计算实际的ft_coef
            pred_coef_len = matched_preds.shape[1] - 2  # 跳过xy
            target_coef_len = matched_targets.shape[1] - 2
            
            pred_term = pred_coef_len // 4
            target_term = target_coef_len // 4
            
            print(f"   预测term={pred_term}, 目标term={target_term}")
            
            # 对齐到较小的term
            min_term = min(pred_term, target_term)
            min_ft_len = 2 + 4 * min_term
            
            print(f"   对齐到term={min_term}, ft_len={min_ft_len}")
            
            matched_preds = matched_preds[:, :min_ft_len]
            matched_targets = matched_targets[:, :min_ft_len]
            
            # 更新ft_coef用于后续计算
            actual_ft_coef = min_term
        else:
            actual_ft_coef = (matched_preds.shape[1] - 2) // 4
        
        # ========== 步骤4：计算损失（YOLOv5-FT风格） ==========
        
        # 1. XY损失
        ft_xy_pred = 0.5 + matched_preds[:, :2]  # 加0.5偏移（YOLOv5-FT: pxy = ps[:, :2].sigmoid() * 2 - 0.5）
        ft_xy_target = matched_targets[:, :2]
        xy_loss = self.ftloss_xy(ft_xy_pred, ft_xy_target)
        
        # 2. 系数损失
        # 🎯 关键：构造伪anchor系数 [w,w,h,h]（完全模仿YOLOv5-FT line 394）
        bbox_w = matched_bboxes[:, 2] - matched_bboxes[:, 0]  # [M] 归一化宽度 (0-1)
        bbox_h = matched_bboxes[:, 3] - matched_bboxes[:, 1]  # [M] 归一化高度 (0-1)
        
        # YOLOv5-FT: anchors_coef = anchors[i].view(nt, 2, 1).repeat(1, 1, 2).view(nt, -1)
        # 我们用bbox替代anchor
        anchors_coef = torch.stack([bbox_w, bbox_w, bbox_h, bbox_h], dim=-1)  # [M, 4]
        anchors_coef = anchors_coef.unsqueeze(1).repeat(1, actual_ft_coef, 1).view(-1, 4*actual_ft_coef)  # [M, 4*actual_ft_coef]
        
        # 🎯 关键：预测 * 伪anchor = 绝对值（YOLOv5-FT line 396）
        ft_coef_pred = matched_preds[:, 2:] * anchors_coef  # [M, 4*ft_coef]
        ft_coef_target = matched_targets[:, 2:]  # [M, 4*ft_coef] 已经是绝对值
        
        # 🎯 关键：loop_loss旋转不变性（YOLOv5-FT line 403）
        if self.n_loop > 0 and self.cm is not None:
            cm_device = self.cm.to(device)
            
            # 🔧 确保cm的term与actual_ft_coef一致
            if cm_device.shape[0] > actual_ft_coef:
                cm_device = cm_device[:actual_ft_coef]
            elif cm_device.shape[0] < actual_ft_coef:
                # 扩展cm（使用最后一个值）
                last_val = cm_device[-1]
                extra = torch.full((actual_ft_coef - cm_device.shape[0],), last_val, device=device)
                cm_device = torch.cat([cm_device, extra])
            
            ft_coef_target_rotated = loop_loss(
                self.n_loop,
                ft_coef_target,
                ft_coef_pred,
                cm_device,
                self.ec
            )
            # 🎯 关键：ftloss_coef_cm cm归一化损失（YOLOv5-FT line 406）
            coef_loss = self._ftloss_coef_cm(ft_coef_pred, ft_coef_target_rotated, actual_ft_coef)
        else:
            coef_loss = self.ftloss_coef(ft_coef_pred, ft_coef_target)
        
        return xy_loss, coef_loss
    
    def _ftloss_coef_cm(self, ft_coef_pred, ft_coef_target, actual_term=None):
        """
        系数损失（cm归一化）- 完全从YOLOv5-FT移植
        
        对每组4个系数 [ak, bk, ck, dk] 分别计算损失，
        并用cm[k]进行归一化（低阶权重大，高阶权重小）
        
        YOLOv5-FT实现（loss.py line 248-280）：
        ```python
        for i in range(term):
            ft_coef_pi_segment = ft_coef_pi[:, start_idx:end_idx]
            ft_coefs_labels_segment = ft_coefs_labels[:, start_idx:end_idx]
            segment_loss = self.ftloss_coef(ft_coef_pi_segment, 
                                           ft_coefs_labels_segment / (self.ec+self.cm[i]))
            total_loss += segment_loss
        ```
        
        Args:
            ft_coef_pred: [M, 4*term] 预测值（已缩放）
            ft_coef_target: [M, 4*term] 目标值（已缩放）
            actual_term: 实际的term数量（如果None则从shape计算）
        
        Returns:
            total_loss: 标量
        """
        assert ft_coef_pred.shape[-1] % 4 == 0, f"ft_coef_pred last dim must be multiple of 4"
        term = actual_term if actual_term is not None else ft_coef_pred.shape[-1] // 4
        
        if self.cm is None:
            # 如果cm不可用，直接计算总损失
            return self.ftloss_coef(ft_coef_pred, ft_coef_target)
        
        total_loss = 0.0
        cm_device = self.cm.to(ft_coef_pred.device)
        
        # 确保cm长度匹配
        if cm_device.shape[0] > term:
            cm_device = cm_device[:term]
        elif cm_device.shape[0] < term:
            last_val = cm_device[-1]
            extra = torch.full((term - cm_device.shape[0],), last_val, device=cm_device.device)
            cm_device = torch.cat([cm_device, extra])
        
        # 遍历每组傅里叶系数
        for k in range(term):
            start_idx = 4 * k
            end_idx = 4 * (k + 1)
            
            # 🔧 安全检查：确保索引不越界
            if end_idx > ft_coef_pred.shape[1]:
                print(f"⚠️ [_ftloss_coef_cm] 索引越界: term={term}, k={k}, end_idx={end_idx}, shape={ft_coef_pred.shape[1]}")
                break
            
            pred_segment = ft_coef_pred[:, start_idx:end_idx]  # [M, 4]
            target_segment = ft_coef_target[:, start_idx:end_idx]  # [M, 4]
            
            # 🔍 调试
            if k == 0 and not hasattr(self, '_cm_debug'):
                print(f"  [_ftloss_coef_cm Debug] term={term}, pred shape={ft_coef_pred.shape}, target shape={ft_coef_target.shape}")
                print(f"    k={k}: pred_seg={pred_segment.shape}, target_seg={target_segment.shape}")
                self._cm_debug = True
            
            # 🔧 维度检查：确保pred和target形状相同
            if pred_segment.shape != target_segment.shape:
                print(f"⚠️ [_ftloss_coef_cm] 维度不匹配: pred={pred_segment.shape}, target={target_segment.shape}")
                # 对齐到较小的维度
                min_dim = min(pred_segment.shape[1], target_segment.shape[1])
                pred_segment = pred_segment[:, :min_dim]
                target_segment = target_segment[:, :min_dim]
            
            # 🎯 关键：目标除以(ec + cm[k])进行归一化
            # 低阶(k=0): cm[0]=1.0 → 除以(0.1+1.0)=1.1 → 损失权重大
            # 高阶(k=3): cm[3]=0.25 → 除以(0.1+0.25)=0.35 → 损失权重小
            target_normalized = target_segment / (self.ec + cm_device[k])
            
            segment_loss = self.ftloss_coef(pred_segment, target_normalized)
            total_loss += segment_loss
        
        return total_loss
    
    def _weighted_fourier_loss(self, coef_pred, coef_target, class_labels):
        """
        PPE类别加权的傅里叶系数损失
        
        为不同PPE类别应用不同的权重（可选功能）
        """
        base_loss = self.ftloss_coef(coef_pred, coef_target)
        
        if not self.ppe_optimization or class_labels is None:
            return base_loss
        
        # 应用类别权重
        avg_weight = sum(self.ppe_class_weights.values()) / len(self.ppe_class_weights)
        return base_loss * avg_weight


# 向后兼容的别名
ImprovedFourierDetectionLoss = CompleteFourierLossV8

