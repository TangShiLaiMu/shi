# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
改进的端到端可微分傅里叶检测损失函数
基于YOLOv5-FT的关键改进：
1. loop_loss - 旋转不变性
2. cm归一化 - 高低频权重
3. 优化的超参数配置
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import math

from ultralytics.utils.loss import v8DetectionLoss

def loop_loss(n_loop, ft_coefs_labels, ft_coef_pi, cm=None, ec=0.3):
    """
    旋转不变性损失（从YOLOv5-FT移植）
    
    通过n_loop次旋转找到GT与预测的最佳匹配，避免旋转导致的高损失
    
    Args:
        n_loop (int): 旋转次数（建议8）
        ft_coefs_labels (torch.Tensor): GT傅里叶系数 [nt, 4*term]
        ft_coef_pi (torch.Tensor): 预测的傅里叶系数 [nt, 4*term]
        cm (torch.Tensor, optional): 系数权重 [term]，低阶权重大
        ec (float): 缩放因子，默认0.3
    
    Returns:
        torch.Tensor: 最优旋转后的GT [nt, 4*term]
    
    旋转变换公式：
        ak' = cos(k*θ) * ak + sin(k*θ) * bk
        bk' = -sin(k*θ) * ak + cos(k*θ) * bk
        ck' = cos(k*θ) * ck + sin(k*θ) * dk
        dk' = -sin(k*θ) * ck + cos(k*θ) * dk
    其中 θ = 2π*t/n_loop, t ∈ [0, n_loop)
    """
    if n_loop == 0:
        return ft_coefs_labels
    
    nt = ft_coefs_labels.shape[0]
    if nt == 0:
        return ft_coefs_labels
    
    # 分离系数: [nt, term*4] -> 4个[nt, term]
    # ft_coefs_labels格式: [a0, c0, a1, b1, c1, d1, ..., an, bn, cn, dn]
    # 提取: a_ft=[a1, a2, ..., an], b_ft=[b1, b2, ..., bn]
    a_ft, b_ft, c_ft, d_ft = [
        coef.squeeze(-1) 
        for coef in torch.split(ft_coefs_labels[:, 2:].view(nt, -1, 4), 1, dim=-1)
    ]
    
    # 存储所有旋转结果 [n_loop, nt, term*4]
    ft_coef_loop = torch.zeros([n_loop, nt, ft_coefs_labels.shape[1]], 
                               device=ft_coef_pi.device)
    
    # 保留a0, c0不变
    ft_coef_loop[:, :, :2] = ft_coefs_labels[:, :2]
    
    # 遍历所有旋转角度
    for t in range(n_loop):
        coef_num = a_ft.shape[-1]  # term数（不包括a0, c0）
        angle = torch.tensor(2 * math.pi * t / n_loop, device=ft_coef_pi.device)
        
        for k in range(coef_num):
            k_angle = (k + 1) * angle  # 第k+1阶（k从0开始，对应a1, b1等）
            t_cos = torch.cos(k_angle)
            t_sin = torch.sin(k_angle)
            
            # 旋转变换（存储到ft_coef_loop的对应位置）
            # 注意：前2维是a0, c0，所以从第2维开始
            ft_coef_loop[t, :, 2 + 4*k + 0] =  t_cos * a_ft[:, k] + t_sin * b_ft[:, k]
            ft_coef_loop[t, :, 2 + 4*k + 1] = -t_sin * a_ft[:, k] + t_cos * b_ft[:, k]
            ft_coef_loop[t, :, 2 + 4*k + 2] =  t_cos * c_ft[:, k] + t_sin * d_ft[:, k]
            ft_coef_loop[t, :, 2 + 4*k + 3] = -t_sin * c_ft[:, k] + t_cos * d_ft[:, k]
    
    # 计算每次旋转的损失
    loss_nt = torch.abs(ft_coef_loop - ft_coef_pi)  # [n_loop, nt, term*4]
    
    # 应用cm归一化（低阶系数权重大）
    if cm is not None and cm.numel() > 0:
        term = cm.shape[0]
        # 只对系数部分（跳过a0, c0）应用权重
        loss_coef = loss_nt[:, :, 2:].view(*loss_nt.shape[:2], term, 4)
        loss_coef = loss_coef / (ec + cm.view(1, 1, term, 1))
        loss_nt[:, :, 2:] = loss_coef.view(*loss_nt.shape[:2], term * 4)
    
    loss_nt = loss_nt.mean(-1)  # [n_loop, nt]
    
    # 选择损失最小的旋转
    nt_indices = torch.argmin(loss_nt.T, dim=-1)  # [nt]
    ft_coef_min = ft_coef_loop[nt_indices, torch.arange(nt)]  # [nt, term*4]
    
    return ft_coef_min


class ImprovedFourierDetectionLoss(v8DetectionLoss):
    """
    改进的端到端傅里叶检测损失
    
    关键改进：
    1. ✅ loop_loss - 旋转不变性匹配
    2. ✅ cm归一化 - 高低频权重调整
    3. ✅ 优化的超参数（ft_xy=0.25, ft_coef=0.01）
    4. ✅ 0.5归一化 - 中心点预测范围限制
    """
    
    def __init__(self, model, tal_topk=10, 
                ft_coef_weight=0.01,   # YOLOv5-FT默认值 (hyp.scratch-ft.yaml)
                ft_xy_weight=0.25,     # YOLOv5-FT默认值 (hyp.scratch-ft.yaml)
                n_loop=8,              # 旋转次数
                ec=0.1,                # 缩放因子 (YOLOv5-FT默认值)
                ppe_optimization=True,
                use_gradient_stop=False,  # 🔧 修改为False，让FTInfer真正学习
                use_simplified_matching=False):  # 🎯 方案C：禁用简化匹配，使用TAL同步！
        """
        初始化改进的傅里叶检测损失
        
        Args:
            model: 双头检测模型（Detect + FTInfer）
            tal_topk: TAL算法topk
            ft_coef_weight: 傅里叶系数损失权重（建议0.01）
            ft_xy_weight: 中心点损失权重（建议0.25）
            n_loop: 旋转次数（建议8）
            ec: 缩放因子（建议0.3）
            ppe_optimization: 是否启用PPE优化
            use_gradient_stop: 是否使用梯度停止（推荐True，消除梯度冲突）
        """
        # 调用父类初始化
        # 注意：v8DetectionLoss会自动查找Detect头，而不是使用model[-1]
        super().__init__(model, tal_topk)
        
        # 🔧 方案B：梯度停止开关
        self.use_gradient_stop = use_gradient_stop
        
        # 🎯 方案C：TAL匹配同步开关（禁用简化匹配）
        self.use_simplified_matching = use_simplified_matching
        
        # 傅里叶损失权重（使用YOLOv5-FT的优化值）
        self.ft_coef_weight = ft_coef_weight
        self.ft_xy_weight = ft_xy_weight
        self.n_loop = n_loop
        self.ec = ec
        self.ppe_optimization = ppe_optimization
        
        # 从模型获取傅里叶参数
        self._init_fourier_params(model)
        
        # 初始化损失函数（使用SmoothL1Loss，与YOLOv5-FT一致）
        self.fourier_xy_loss = nn.SmoothL1Loss(reduction='mean')
        self.fourier_coef_loss = nn.SmoothL1Loss(reduction='mean')
        
        # PPE检测配置
        if self.ppe_optimization:
            self._init_ppe_config()
        
        # 打印配置信息
        print(f"[ImprovedFourierLoss] ft_coef={self.ft_coef}, "
              f"ft_xy_weight={ft_xy_weight}, ft_coef_weight={ft_coef_weight}, "
              f"n_loop={n_loop}, cm={'启用' if self.cm is not None else '禁用'}")
    
    def _init_fourier_params(self, model):
        """初始化傅里叶参数（包括cm权重）"""
        fourier_head = None
        if hasattr(model, 'model') and len(model.model) > 0:
            for module in model.model:
                if hasattr(module, 'ft_coef'):
                    fourier_head = module
                    break
        
        if fourier_head:
            self.ft_coef = getattr(fourier_head, 'ft_coef', 6)
            self.ft_length = getattr(fourier_head, 'ft_length', 2 + 4 * 6)
            self.cm = getattr(fourier_head, 'cm', None)
            
            # 如果FTInfer头没有cm，创建默认值
            if self.cm is None:
                device = next(model.parameters()).device
                # 低阶权重大：cm[0]=1.0, cm[1]=0.5, cm[2]=0.33...
                self.cm = torch.tensor(
                    [1.0 / (i + 1) for i in range(self.ft_coef)],
                    device=device,
                    dtype=torch.float32
                )
                print(f"[ImprovedFourierLoss] 创建默认cm权重: {self.cm.tolist()}")
        else:
            # 默认配置
            self.ft_coef = 6
            self.ft_length = 2 + 4 * 6
            self.cm = None
            print("[ImprovedFourierLoss] 未找到FTInfer头，使用默认配置")
        
        # 打印梯度停止状态
        if self.use_gradient_stop:
            print("⚠️  [ImprovedFourierLoss] 梯度停止已启用 - Fourier无法帮助Detect分类")
        else:
            print("✅ [ImprovedFourierLoss] 梯度停止已禁用 - Fourier梯度可以优化Neck，帮助分类！")
        
        # 打印匹配策略
        if self.use_simplified_matching:
            print("⚠️  [ImprovedFourierLoss] 简化匹配已启用 - Detect和FTInfer匹配不同步！")
        else:
            print("✅ [ImprovedFourierLoss] 方案C：TAL匹配同步 - Detect和FTInfer使用相同grid位置！")
        
        # 打印归一化策略
        print("✅ [ImprovedFourierLoss] 使用[w,w,h,h]bbox归一化 - 完全模仿YOLOv5-FT的anchor缩放")
    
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
        self.occlusion_threshold = 0.3
    
    def __call__(self, preds, batch):
        """
        计算端到端可微分损失（统一匹配模式，完全模仿YOLOv5-FT）
        
        Args:
            preds: 双头模型预测
                  [detect_P3, detect_P4, detect_P5, ftinfer_P3, ftinfer_P4, ftinfer_P5]
            batch: 批次数据，包含'fourier_targets'
        
        Returns:
            total_loss: 总损失
            loss_items: [box, cls, dfl]
            
        🎯 关键改进：统一匹配（YOLOv5-FT模式）
        - ✅ 一次性TAL匹配
        - ✅ Detect和FTInfer在同一循环中使用相同的fg_mask
        - ✅ 完全同步，彻底消除匹配不一致
        """
        device = batch['img'].device
        loss = torch.zeros(3, device=device)  # box, cls, dfl
        
        # 分离Detect和FTInfer预测
        if len(preds) == 6:
            detection_feats = list(preds[:3])
            
            # Gradient Stop
            if self.use_gradient_stop:
                fourier_preds_detached = [pred.detach() for pred in preds[3:]]
                fourier_feats = [pred.requires_grad_(True) for pred in fourier_preds_detached]
            else:
                fourier_feats = list(preds[3:])
                
            has_fourier = True
        else:
            detection_feats = list(preds[:3]) if len(preds) >= 3 else list(preds)
            fourier_feats = []
            has_fourier = False
        
        # 🔍 调试信息（只打印一次）
        if not hasattr(self, '_unified_matching_printed'):
            print(f"\n🎯 [统一匹配模式 - YOLOv5-FT风格]:")
            print(f"   - Detect特征数: {len(detection_feats)}")
            print(f"   - FTInfer特征数: {len(fourier_feats)}")
            print(f"   - 使用统一TAL匹配 ✅")
            self._unified_matching_printed = True
        
        # ========== 统一TAL匹配 ==========
        # 1. 准备Detect预测
        pred_distri, pred_scores = torch.cat([xi.view(detection_feats[0].shape[0], self.no, -1) for xi in detection_feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        
        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(detection_feats[0].shape[2:], device=device, dtype=dtype) * self.stride[0]
        
        # 2. 生成anchor points
        from ultralytics.utils.tal import make_anchors
        anchor_points, stride_tensor = make_anchors(detection_feats, self.stride, 0.5)
        
        # 3. 准备targets
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        
        # 4. TAL匹配（统一的）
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
        
        # ========== 统一循环：计算Detect和Fourier损失 ==========
        fourier_xy_loss = torch.tensor(0.0, device=device)
        fourier_coef_loss = torch.tensor(0.0, device=device)
        
        # Cls loss（Detection）
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum
        
        # Bbox loss（Detection）
        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask
            )
        
        # Fourier loss（使用相同的fg_mask）
        if has_fourier and 'fourier_targets' in batch and fg_mask.sum() > 0:
            # 🔍 调试：确认pred_scores传递
            if not hasattr(self, '_pred_scores_pass_debug'):
                print(f"\n🔍 [Fourier Loss Call Debug]:")
                print(f"   - 准备调用_compute_fourier_loss_unified")
                print(f"   - pred_scores type: {type(pred_scores)}")
                print(f"   - pred_scores shape: {pred_scores.shape if pred_scores is not None else 'None'}")
                print(f"   - fg_mask.sum(): {fg_mask.sum()}")
                self._pred_scores_pass_debug = True
            
            # 🎯 传递pred_scores用于hard sample mining
            fourier_xy_loss, fourier_coef_loss = self._compute_fourier_loss_unified(
                fourier_feats, batch['fourier_targets'], batch, 
                fg_mask, target_gt_idx, anchor_points, stride_tensor, batch_size,
                pred_scores=pred_scores  # 🔧 新增：传递分类分数用于困难样本挖掘
            )
        
        # 🔍 调试：打印Fourier损失（每10次打印一次，更频繁）
        if not hasattr(self, '_fourier_loss_debug_count'):
            self._fourier_loss_debug_count = 0
        self._fourier_loss_debug_count += 1
        
        if self._fourier_loss_debug_count % 10 == 1:
            fourier_weighted = (self.ft_xy_weight * fourier_xy_loss + self.ft_coef_weight * fourier_coef_loss).item()
            detection_loss_total = loss.sum().item() * batch_size
            
            print(f"\n🔍 [Fourier Loss Debug - Batch {self._fourier_loss_debug_count}]:")
            print(f"   - has_fourier: {has_fourier}")
            print(f"   - 'fourier_targets' in batch: {'fourier_targets' in batch}")
            if 'fourier_targets' in batch:
                print(f"   - fourier_targets.shape: {batch['fourier_targets'].shape}")
                print(f"   - fourier_targets non-zero: {(batch['fourier_targets'].abs().sum(dim=1) > 1e-6).sum().item()}")
            print(f"   - fg_mask.sum(): {fg_mask.sum().item()}")
            print(f"   - fourier_xy_loss: {fourier_xy_loss.item():.6f}")
            print(f"   - fourier_coef_loss: {fourier_coef_loss.item():.6f}")
            print(f"   - ft_xy_weight: {self.ft_xy_weight}")
            print(f"   - ft_coef_weight: {self.ft_coef_weight}")
            print(f"   ⚡ Weighted Fourier Total: {fourier_weighted:.6f}")
            print(f"   📊 Detection loss total: {detection_loss_total:.6f}")
            print(f"   📈 Fourier / Detection ratio: {100 * fourier_weighted / (detection_loss_total + 1e-6):.2f}%")
            print(f"   - Detection loss: box={loss[0].item():.4f}, cls={loss[1].item():.4f}, dfl={loss[2].item():.4f}")
        
        # 应用权重（兼容dict和对象两种格式）
        loss[0] *= self.hyp.box if hasattr(self.hyp, 'box') else self.hyp.get('box', 7.5)
        loss[1] *= self.hyp.cls if hasattr(self.hyp, 'cls') else self.hyp.get('cls', 0.5)
        loss[2] *= self.hyp.dfl if hasattr(self.hyp, 'dfl') else self.hyp.get('dfl', 1.5)
        
        # 合并总损失
        total_loss = (loss.sum() * batch_size + 
                     self.ft_xy_weight * fourier_xy_loss + 
                     self.ft_coef_weight * fourier_coef_loss)
        
        # 🔍 扩展loss_items，包含傅里叶损失（用于日志记录）
        fourier_loss_items = torch.tensor([
            fourier_xy_loss.item(),
            fourier_coef_loss.item(),
            (self.ft_xy_weight * fourier_xy_loss + self.ft_coef_weight * fourier_coef_loss).item()
        ], device=loss.device)
        
        # 拼接: [box, cls, dfl, ft_xy, ft_coef, ft_total]
        extended_loss = torch.cat([loss.detach(), fourier_loss_items])
        
        return total_loss, extended_loss
    
    def _compute_fourier_loss_unified(self, fourier_feats, fourier_targets, batch, 
                                       fg_mask, target_gt_idx, anchor_points, stride_tensor, batch_size,
                                       pred_scores=None):
        """
        计算傅里叶损失（统一匹配模式 - YOLOv5-FT风格）
        
        🎯 新增：Hard Sample Mining - 只对困难样本施加Fourier loss
        
        Args:
            fourier_feats: FTInfer头预测 [nl][bs, na, H, W, ft_length]
            fourier_targets: 预计算的傅里叶GT [total_objs, ft_length]
            batch: 批次数据
            fg_mask: TAL匹配的前景mask [bs, N]
            pred_scores: 分类预测分数 [bs, N, nc]，用于困难样本挖掘
            target_gt_idx: 前景对应的GT索引 [bs, N]
            anchor_points: anchor点坐标 [N, 2]
            stride_tensor: stride [N, 1]
            batch_size: batch大小
        
        Returns:
            xy_loss, coef_loss
            
        🎯 关键：使用TAL的fg_mask，确保Detect和FTInfer完全同步
        """
        device = fourier_feats[0].device
        xy_loss = torch.tensor(0.0, device=device)
        coef_loss = torch.tensor(0.0, device=device)
        
        # 获取FTInfer模型信息
        ft_model = None
        for module in self.model.model:
            if hasattr(module, 'anchors_buffer') or module.__class__.__name__ == 'FTInfer':
                ft_model = module
                break
        
        if ft_model is None:
            return xy_loss, coef_loss
        
        # 确保fourier_targets在正确设备
        fourier_targets = fourier_targets.to(device)
        if fourier_targets.shape[0] == 0:
            return xy_loss, coef_loss
        
        # 获取batch_idx
        ft_batch_idx = batch.get('ft_batch_idx', batch.get('batch_idx', None))
        if ft_batch_idx is not None:
            ft_batch_idx = ft_batch_idx.to(device)
        
        # 🔍 调试信息
        if not hasattr(self, '_unified_fourier_debug'):
            print(f"\n🎯 [统一Fourier Loss]:")
            print(f"   - fg_mask shape: {fg_mask.shape}")
            print(f"   - fg_mask正样本数: {fg_mask.sum().item()}")
            print(f"   - fourier_targets shape: {fourier_targets.shape}")
            print(f"   - anchor_points shape: {anchor_points.shape}")
            self._unified_fourier_debug = True
        
        # 🎯 关键：将FTInfer预测reshape并处理na=3
        # FTInfer输出: [bs, na=3, ny, nx, ft_length]
        # Detect anchor_points: [N_detect, 2] 其中N_detect = H1*W1 + H2*W2 + H3*W3
        # FTInfer anchor_points: [N_ft, 2] 其中N_ft = na*(H1*W1 + H2*W2 + H3*W3) = na*N_detect
        
        # 将FTInfer预测展平
        all_ft_preds = []
        for ft_feat in fourier_feats:
            if ft_feat is None:
                continue
            bs, na, h, w, ft_len = ft_feat.shape
            # [bs, na, h, w, ft_length] -> [bs, na*h*w, ft_length]
            ft_feat_flat = ft_feat.reshape(bs, na*h*w, ft_len)
            all_ft_preds.append(ft_feat_flat)
        
        if len(all_ft_preds) == 0:
            return xy_loss, coef_loss
        
        all_ft_preds = torch.cat(all_ft_preds, dim=1)  # [bs, N_ft, ft_length], N_ft = na*N_detect
        
        # 🎯 关键修复：扩展fg_mask以匹配FTInfer的na=3
        # fg_mask: [bs, N_detect] -> [bs, na*N_detect]
        # 每个Detect的正样本对应FTInfer的na个anchor
        na = 3
        fg_mask_expanded = fg_mask.unsqueeze(2).repeat(1, 1, na).reshape(batch_size, -1)  # [bs, na*N_detect]
        
        # 同样扩展target_gt_idx
        target_gt_idx_expanded = target_gt_idx.unsqueeze(2).repeat(1, 1, na).reshape(batch_size, -1)  # [bs, na*N_detect]
        
        # 🔍 调试维度
        if not hasattr(self, '_dim_debug_printed'):
            print(f"\n🔍 [维度匹配调试]:")
            print(f"   - fg_mask原始: {fg_mask.shape}")
            print(f"   - fg_mask扩展后: {fg_mask_expanded.shape}")
            print(f"   - all_ft_preds: {all_ft_preds.shape}")
            print(f"   - ✅ 维度匹配: {fg_mask_expanded.shape[1]} == {all_ft_preds.shape[1]}")
            self._dim_debug_printed = True
        
        # 使用扩展后的mask提取正样本
        matched_ft_preds = []
        matched_ft_targets = []
        matched_scores_list = []  # 🔧 新增：收集对应的分类分数
        
        for b in range(batch_size):
            fg_mask_b = fg_mask_expanded[b]  # [N_ft]
            if fg_mask_b.sum() == 0:
                continue
            
            # 提取正样本的预测
            ft_pred_pos = all_ft_preds[b][fg_mask_b]  # [num_pos, ft_length]
            
            # 提取正样本对应的GT（使用扩展后的idx）
            target_gt_idx_b = target_gt_idx_expanded[b][fg_mask_b]  # [num_pos]
            
            # 🔧 提取对应的分类分数（如果有）
            scores_b_for_loop = None
            if pred_scores is not None:
                # 🔧 简化方案：直接使用fg_mask_expanded提取pred_scores
                # fg_mask_expanded: [bs, na*N_detect]
                # pred_scores: [bs, N_detect, nc]
                # 我们需要将pred_scores也扩展na次，然后用fg_mask_expanded提取
                # 但这里有个问题：fg_mask_expanded[b]已经展平了，长度是na*N_detect
                # 而pred_scores[b]的长度是N_detect
                # 解决方案：将fg_mask_b reshape回 [N_detect, na]，然后用any()压缩
                N_detect = pred_scores.shape[1]
                fg_mask_orig_b = fg_mask[b]  # [N_detect] 使用原始的fg_mask
                
                if fg_mask_orig_b.sum() > 0:
                    # 提取原始fg_mask对应的pred_scores
                    scores_orig_b = pred_scores[b][fg_mask_orig_b]  # [num_pos_orig, nc]
                    # 扩展na次
                    scores_b_for_loop = scores_orig_b.repeat_interleave(na, dim=0)  # [num_pos_orig*na, nc]
                    
                    # 🔍 调试：第一次打印长度信息
                    if not hasattr(self, '_scores_debug_printed'):
                        print(f"\n🔍 [Scores Debug - Batch {b}]:")
                        print(f"   - fg_mask_orig_b.sum(): {fg_mask_orig_b.sum()}")
                        print(f"   - scores_orig_b.shape: {scores_orig_b.shape}")
                        print(f"   - scores_b_for_loop.shape: {scores_b_for_loop.shape}")
                        print(f"   - fg_mask_b.sum(): {fg_mask_b.sum()}")
                        print(f"   - ft_pred_pos.shape: {ft_pred_pos.shape}")
                        print(f"   - target_gt_idx_b.shape: {target_gt_idx_b.shape}")
                        self._scores_debug_printed = True
            
            # 获取该batch的fourier targets
            ft_mask_b = (ft_batch_idx == b)
            ft_targets_b = fourier_targets[ft_mask_b]  # [num_gt_b, ft_length]
            
            if ft_targets_b.shape[0] == 0:
                continue
            
            # 使用target_gt_idx映射到fourier_targets
            for pos_idx in range(len(target_gt_idx_b)):
                gt_idx = target_gt_idx_b[pos_idx].item()
                if gt_idx >= ft_targets_b.shape[0]:
                    continue
                
                matched_ft_preds.append(ft_pred_pos[pos_idx])
                matched_ft_targets.append(ft_targets_b[gt_idx])
                
                # 添加对应的分类分数 - 使用pos_idx因为ft_pred_pos[pos_idx]用的是pos_idx
                if scores_b_for_loop is not None and pos_idx < len(scores_b_for_loop):
                    matched_scores_list.append(scores_b_for_loop[pos_idx])
        
        if len(matched_ft_preds) == 0:
            return xy_loss, coef_loss
        
        # 堆叠
        matched_ft_preds = torch.stack(matched_ft_preds, dim=0)  # [M, ft_length]
        matched_ft_targets = torch.stack(matched_ft_targets, dim=0)  # [M, ft_length]
        
        # 🔍 统计
        if not hasattr(self, '_unified_fourier_stats'):
            print(f"✅ [统一匹配] 匹配样本数: {len(matched_ft_preds)}")
            print(f"🔍 [Scores收集] matched_scores_list长度: {len(matched_scores_list)}")
            print(f"🔍 [Scores收集] pred_scores is None: {pred_scores is None}")
            self._unified_fourier_stats = True
        
        # 🎯 ========== Hard Sample Mining: 只对困难样本施加Fourier loss ==========
        if pred_scores is not None and len(matched_scores_list) > 0 and len(matched_scores_list) == len(matched_ft_preds):
            # 1. 堆叠收集到的分类分数
            matched_scores = torch.stack(matched_scores_list, dim=0)  # [M, nc]
            
            # 2. 取每个样本的最大类别置信度
            max_scores, _ = matched_scores.sigmoid().max(dim=1)  # [M]
            
            # 3. 定义困难样本阈值（动态调整）
            # 🔧 根据平均置信度动态调整阈值
            avg_confidence = max_scores.mean().item()
            if avg_confidence < 0.3:
                hard_threshold = 0.7  # 训练初期：阈值高，帮助更多样本
            elif avg_confidence < 0.5:
                hard_threshold = 0.6  # 训练中期：标准阈值
            else:
                hard_threshold = 0.5  # 训练后期：阈值低，只帮助真正困难的
            
            hard_mask = max_scores < hard_threshold
            
            # 4. 统计信息
            total_samples = len(max_scores)
            hard_samples = hard_mask.sum().item()
            hard_ratio = hard_samples / max(total_samples, 1) * 100
            
            # 打印调试信息（每50次）
            if not hasattr(self, '_hard_sample_debug_count'):
                self._hard_sample_debug_count = 0
            self._hard_sample_debug_count += 1
            
            if self._hard_sample_debug_count % 50 == 1:
                print(f"\n🎯 [Hard Sample Mining - Batch {self._hard_sample_debug_count}]:")
                print(f"   - 总正样本: {total_samples}")
                print(f"   - 困难样本 (score < {hard_threshold}): {hard_samples} ({hard_ratio:.1f}%)")
                print(f"   - 置信度范围: [{max_scores.min().item():.3f}, {max_scores.max().item():.3f}]")
                print(f"   - 平均置信度: {max_scores.mean().item():.3f}")
            
            # 5. 只对困难样本计算Fourier loss
            if hard_samples > 0:
                matched_ft_preds = matched_ft_preds[hard_mask]
                matched_ft_targets = matched_ft_targets[hard_mask]
                
                if self._hard_sample_debug_count % 50 == 1:
                    print(f"   ✅ Fourier loss只施加在 {hard_samples} 个困难样本上")
            else:
                # 所有样本都是高置信度，不需要Fourier辅助
                if self._hard_sample_debug_count % 50 == 1:
                    print(f"   ⚠️ 所有样本置信度都 ≥ {hard_threshold}，跳过Fourier loss")
                return torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)
        else:
            # 没有pred_scores或matched_scores收集失败，使用所有正样本（保持原有行为）
            if not hasattr(self, '_no_pred_scores_warned_pathA'):
                if pred_scores is None:
                    print("⚠️ [Hard Mining] pred_scores未传入，使用所有正样本")
                else:
                    print(f"⚠️ [Hard Mining] matched_scores收集失败 ({len(matched_scores_list)}/{len(matched_ft_preds)})，使用所有正样本")
                self._no_pred_scores_warned_pathA = True
        
        # ✅ 计算XY损失（不需要缩放，已经是归一化的）
        xy_loss = self.fourier_xy_loss(matched_ft_preds[:, :2], matched_ft_targets[:, :2])
        
        # ✅ 计算系数损失（YOLOv8 anchor-free: 不需要bbox缩放！）
        # 关键理解：
        # - YOLOv8的预测是归一化值 (0-1)
        # - 真实轮廓的傅里叶目标也是归一化值 (0-1)
        # - 直接比较即可，不需要anchor/bbox缩放！
        
        fourier_coef_pred = matched_ft_preds[:, 2:]  # [M, 4*ft_coef] 归一化
        fourier_coef_target = matched_ft_targets[:, 2:]  # [M, 4*ft_coef] 归一化
        
        # 🔍 调试：第一次打印数值范围
        if not hasattr(self, '_coef_range_debug'):
            print(f"\n✅ [系数对比] 直接比较归一化值:")
            print(f"   - 预测范围: [{fourier_coef_pred.min():.3f}, {fourier_coef_pred.max():.3f}]")
            print(f"   - 目标范围: [{fourier_coef_target.min():.3f}, {fourier_coef_target.max():.3f}]")
            print(f"   - 预测均值: {fourier_coef_pred.abs().mean():.4f}")
            print(f"   - 目标均值: {fourier_coef_target.abs().mean():.4f}")
            self._coef_range_debug = True
        
        # 系数损失（带loop_loss和cm归一化）
        if self.n_loop > 0 and self.cm is not None:
            # 🔧 计算actual_term（傅里叶项数）
            # fourier_coef_pred 是 [M, 4*ft_coef]，所以 actual_term = 4*ft_coef / 4 = ft_coef
            actual_term = fourier_coef_pred.shape[1] // 4
            
            # 🔧 确保cm在正确设备上
            cm_device = self.cm.to(matched_ft_preds.device)
            
            # 🔧 对齐cm长度
            if cm_device.shape[0] > actual_term:
                cm_device = cm_device[:actual_term]
            elif cm_device.shape[0] < actual_term:
                last_val = cm_device[-1]
                extra = torch.full((actual_term - cm_device.shape[0],), last_val.item(), device=cm_device.device)
                cm_device = torch.cat([cm_device, extra])
            
            # 构造完整的预测和目标（包括xy）
            fourier_pred_full = matched_ft_preds  # [M, ft_length]
            fourier_target_full = matched_ft_targets  # [M, ft_length]
            
            fourier_target_rotated = loop_loss(
                self.n_loop,
                fourier_target_full,
                fourier_pred_full,
                cm_device,
                self.ec
            )
            
            # 使用cm归一化损失
            coef_loss = self._ftloss_coef_cm(
                fourier_coef_pred,
                fourier_target_rotated[:, 2:],
                actual_term
            )
        else:
            coef_loss = self.fourier_coef_loss(fourier_coef_pred, fourier_coef_target)
        
        return xy_loss, coef_loss
    
    def _compute_fourier_loss(self, fourier_preds, fourier_targets, batch):
        """
        计算傅里叶损失（使用loop_loss改进）
        
        Args:
            fourier_preds: FTInfer头预测 [nl][bs, ft_length, H, W]
            fourier_targets: 预计算的傅里叶GT [total_objs, ft_length]
            batch: 批次数据（包含 ft_batch_idx, bboxes, cls等）
        
        Returns:
            xy_loss: 中心点损失
            coef_loss: 傅里叶系数损失
        
        🔧 关键改进：配合FTInfer的伪anchor机制
        - 网络输出相对系数（归一化的）
        - 使用伪anchor（stride）作为尺度参考
        - GT也用伪anchor归一化（而不是真实bbox）
        """
        device = fourier_preds[0].device
        xy_loss = torch.tensor(0.0, device=device)
        coef_loss = torch.tensor(0.0, device=device)
        
        # 🔧 获取FTInfer的anchor信息（na=3）
        ft_model = None
        for module in self.model.model:
            # 检查FTInfer特有属性
            if hasattr(module, 'anchors_buffer') or module.__class__.__name__ == 'FTInfer':
                ft_model = module
                break
        
        if ft_model is None:
            if not hasattr(self, '_no_ftinfer_warned'):
                print("⚠️ [傅里叶损失] 未找到FTInfer模块")
                self._no_ftinfer_warned = True
            return xy_loss, coef_loss
        
        # 🔧 新格式：fourier_targets 是 [total_objs, ft_length]
        if fourier_targets.shape[0] == 0:
            if not hasattr(self, '_zero_targets_warned'):
                print(f"⚠️ [傅里叶损失] 检测到空batch（无目标），返回零损失")
                self._zero_targets_warned = True
            return xy_loss, coef_loss
        
        # 🔧 确保fourier_targets在正确的设备上
        fourier_targets = fourier_targets.to(device)
        
        # 获取batch_idx
        ft_batch_idx = batch.get('ft_batch_idx', batch.get('batch_idx', None))
        if ft_batch_idx is not None:
            ft_batch_idx = ft_batch_idx.to(device)
        
        if ft_batch_idx is None or ft_batch_idx.shape[0] != fourier_targets.shape[0]:
            print(f"⚠️ [傅里叶损失] batch_idx不匹配：ft_targets={fourier_targets.shape[0]}, batch_idx={ft_batch_idx.shape[0] if ft_batch_idx is not None else 'None'}")
            return xy_loss, coef_loss
        
        # 🎯 方案C：匹配同步 + anchor保留
        # 使用TAL匹配的grid位置，但在每个位置从na=3中选择最佳anchor
        use_tal_matching = True
        
        if use_tal_matching:
            # 检查TAL匹配信息是否可用
            if not hasattr(self, 'last_fg_mask') or not hasattr(self, 'last_target_gt_idx'):
                if not hasattr(self, '_no_tal_matching_warned'):
                    print(f"⚠️ [傅里叶损失] TAL匹配信息不可用，回退到简化匹配")
                    self._no_tal_matching_warned = True
                use_tal_matching = False
            else:
                # 🔍 调试：确认TAL匹配已启用
                if not hasattr(self, '_tal_matching_confirmed'):
                    print(f"\n✅ [方案C启用] 使用TAL匹配同步 + na=3 anchor选择")
                    print(f"   - fg_mask shape: {self.last_fg_mask.shape}")
                    print(f"   - 正样本总数: {self.last_fg_mask.sum().item()}")
                    self._tal_matching_confirmed = True
        
        # 1. 将FTInfer预测展平并拼接所有尺度
        all_ft_preds = []
        for ft_pred in fourier_preds:
            if ft_pred is None:
                continue
            
            # 🔧 兼容na=3升级：支持4D和5D输入
            # 旧格式(na=1): [bs, ft_length, H, W] (4D)
            # 新格式(na=3): [bs, na, H, W, ft_length] (5D)
            
            if ft_pred.dim() == 5:
                # 新格式(na=3): [bs, na, H, W, ft_length]
                bs, na, h, w, ft_len = ft_pred.shape
                
                # 🔧 方案B：梯度停止（Gradient Stop）
                # 关键修复：让梯度只更新FTInfer头的参数，不回传到backbone/neck
                # 这样可以完全消除与Detect头的梯度冲突
                if self.use_gradient_stop:
                    # 停止梯度回传到backbone，但保持FTInfer头可学习
                    ft_pred = ft_pred.detach().requires_grad_(True)
                
                # Reshape: [bs, na, H, W, ft_length] -> [bs, na*H*W, ft_length]
                ft_pred_hw = ft_pred.reshape(bs, na*h*w, ft_len)
                all_ft_preds.append(ft_pred_hw)
                
            elif ft_pred.dim() == 4:
                # 旧格式(na=1): [bs, ft_length, H, W] (向后兼容)
                bs, ft_len, h, w = ft_pred.shape
                
                # 🔧 方案B：梯度停止（Gradient Stop）
                if self.use_gradient_stop:
                    ft_pred = ft_pred.detach().requires_grad_(True)
                
                ft_pred_hw = ft_pred.permute(0, 2, 3, 1).reshape(bs, h*w, ft_len)
                all_ft_preds.append(ft_pred_hw)
        
        if len(all_ft_preds) == 0:
            return xy_loss, coef_loss
        
        # 拼接所有尺度: [bs, N, ft_length]  N = H1*W1 + H2*W2 + H3*W3
        all_ft_preds = torch.cat(all_ft_preds, dim=1)
        
        # 🎯 方案C：使用TAL匹配 + Anchor选择
        if use_tal_matching:
            # Step 1: 获取TAL匹配结果
            fg_mask = self.last_fg_mask  # [bs, N_detect] TAL选择的正样本mask
            target_gt_idx = self.last_target_gt_idx  # [bs, N_detect] 对应的GT索引
            anchor_points_detect = self.last_anchor_points  # [N_detect, 2] Detect的anchor点
            
            # 🔍 调试信息
            if not hasattr(self, '_tal_matching_debug'):
                print(f"\n🎯 [方案C: TAL匹配同步]:")
                print(f"   - fg_mask shape: {fg_mask.shape}")
                print(f"   - target_gt_idx shape: {target_gt_idx.shape}")
                print(f"   - anchor_points shape: {anchor_points_detect.shape}")
                print(f"   - 正样本数量: {fg_mask.sum().item()}")
                self._tal_matching_debug = True
            
            # Step 2: 提取正样本
            batch_size = all_ft_preds.shape[0]
            matched_ft_preds = []
            matched_ft_targets = []
            
            for b in range(batch_size):
                # 获取该batch的正样本mask
                fg_mask_b = fg_mask[b]  # [N_detect]
                if fg_mask_b.sum() == 0:
                    continue  # 该batch无正样本
                
                # 获取正样本对应的GT索引
                target_gt_idx_b = target_gt_idx[b][fg_mask_b]  # [num_pos]
                
                # 获取正样本的anchor位置
                anchor_points_pos = anchor_points_detect[fg_mask_b]  # [num_pos, 2]
                
                # 获取该batch的Fourier targets
                ft_mask_b = (ft_batch_idx == b)
                ft_targets_b = fourier_targets[ft_mask_b]  # [num_gt_b, ft_length]
                
                if ft_targets_b.shape[0] == 0:
                    continue
                
                # Step 3: 将Detect的anchor位置映射到FTInfer的grid
                # FTInfer输出: all_ft_preds[b]  [N_ft, ft_length], N_ft = na*H1*W1 + na*H2*W2 + na*H3*W3
                
                # 计算每个正样本在FTInfer中的grid位置（需要考虑stride）
                # 然后从na=3个anchor中选择最佳的
                
                # 获取该batch的GT bboxes
                gt_bboxes_b = batch['bboxes'][batch['batch_idx'] == b].to(device)  # [num_gt_b, 4]
                
                # Step 4: 为每个正样本从na=3中选择最佳anchor
                # 计算GT bbox与FTInfer的na=3个anchor的IoU
                
                # 重建FTInfer的anchor points（带na维度）
                ft_anchor_points = []
                ft_pred_indices = []  # 记录每个anchor在all_ft_preds中的索引
                
                idx_offset = 0
                for i, ft_pred in enumerate(fourier_preds):
                    if ft_pred is None:
                        continue
                    
                    if ft_pred.dim() == 5:
                        _, na, h, w, _ = ft_pred.shape
                    elif ft_pred.dim() == 4:
                        _, _, h, w = ft_pred.shape
                        na = 1
                    else:
                        continue
                    
                    stride = self.stride[i].item() if i < len(self.stride) else 8.0
                    
                    # 生成grid points
                    yv, xv = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
                    grid = torch.stack([xv, yv], dim=-1).to(device).float()  # [H, W, 2]
                    grid_pts = (grid + 0.5) * stride  # [H, W, 2] 像素坐标
                    
                    # 为每个anchor重复
                    for a in range(na):
                        ft_anchor_points.append(grid_pts.reshape(-1, 2))  # [H*W, 2]
                        # 记录索引：[batch_idx, pred_idx_in_batch]
                        for hw_idx in range(h * w):
                            ft_pred_indices.append((i, a, hw_idx, idx_offset + a * h * w + hw_idx))
                    
                    idx_offset += na * h * w
                
                ft_anchor_points = torch.cat(ft_anchor_points, dim=0)  # [N_ft, 2]
                
                # 为每个正样本选择最佳anchor
                for pos_idx in range(len(target_gt_idx_b)):
                    gt_idx = target_gt_idx_b[pos_idx].item()
                    if gt_idx >= ft_targets_b.shape[0]:
                        continue
                    
                    # 获取GT target和bbox
                    ft_target = ft_targets_b[gt_idx]  # [ft_length]
                    gt_bbox = gt_bboxes_b[gt_idx]  # [4] xyxy格式，归一化坐标
                    
                    # 转换为像素坐标
                    imgsz = batch['img'].shape[2:]
                    gt_bbox_pixel = gt_bbox.clone()
                    gt_bbox_pixel[[0, 2]] *= imgsz[1]  # x * width
                    gt_bbox_pixel[[1, 3]] *= imgsz[0]  # y * height
                    
                    # 获取GT中心和尺寸
                    gt_center = (gt_bbox_pixel[:2] + gt_bbox_pixel[2:]) / 2  # [2]
                    gt_wh = gt_bbox_pixel[2:] - gt_bbox_pixel[:2]  # [2]
                    
                    # 获取TAL选择的anchor位置
                    anchor_pt = anchor_points_pos[pos_idx]  # [2] 像素坐标
                    
                    # 找到FTInfer中最接近该anchor点的grid位置
                    dist = torch.norm(ft_anchor_points - anchor_pt.unsqueeze(0), dim=1)  # [N_ft]
                    
                    # 获取该grid位置的所有na个预测（如果是na=3的话）
                    # 找到距离最近的几个点（对应同一grid的na个anchor）
                    topk_indices = torch.topk(dist, k=min(3, len(dist)), largest=False).indices
                    
                    # 计算GT bbox与每个anchor的IoU
                    best_iou = -1
                    best_pred = None
                    
                    for idx in topk_indices:
                        # 获取该位置的预测
                        pred_idx_in_batch = ft_pred_indices[idx.item()][3]
                        ft_pred_i = all_ft_preds[b, pred_idx_in_batch]  # [ft_length]
                        
                        # 获取该层的anchor尺寸
                        layer_idx, anchor_idx, hw_idx, _ = ft_pred_indices[idx.item()]
                        
                        if hasattr(ft_model, 'anchors_buffer'):
                            anchor_wh = ft_model.anchors_buffer[layer_idx, anchor_idx].to(device)  # [2] grid单位
                            stride_i = self.stride[layer_idx].item()
                            anchor_wh_pixel = anchor_wh * stride_i  # 转换为像素单位
                        else:
                            # 回退：使用GT的wh
                            anchor_wh_pixel = gt_wh
                        
                        # 计算IoU（简化：只比较wh，因为中心已经对齐）
                        inter_w = torch.min(gt_wh[0], anchor_wh_pixel[0])
                        inter_h = torch.min(gt_wh[1], anchor_wh_pixel[1])
                        inter_area = inter_w * inter_h
                        
                        gt_area = gt_wh[0] * gt_wh[1]
                        anchor_area = anchor_wh_pixel[0] * anchor_wh_pixel[1]
                        union_area = gt_area + anchor_area - inter_area
                        
                        iou = inter_area / (union_area + 1e-8)
                        
                        if iou > best_iou:
                            best_iou = iou
                            best_pred = ft_pred_i
                    
                    if best_pred is not None:
                        matched_ft_preds.append(best_pred)
                        matched_ft_targets.append(ft_target)
                
            # 如果没有匹配到任何样本，返回零损失
            if len(matched_ft_preds) == 0:
                if not hasattr(self, '_no_matches_warned'):
                    print(f"⚠️ [方案C] 未匹配到任何样本！TAL匹配可能失败")
                    self._no_matches_warned = True
                return xy_loss, coef_loss
            
            # 拼接所有匹配的预测和target
            matched_ft_preds = torch.stack(matched_ft_preds, dim=0)  # [M, ft_length]
            matched_ft_targets = torch.stack(matched_ft_targets, dim=0)  # [M, ft_length]
            
            # 🔍 调试：打印匹配统计
            if not hasattr(self, '_tal_matching_stats_printed'):
                print(f"\n✅ [方案C统计] TAL匹配成功:")
                print(f"   - 匹配样本数: {len(matched_ft_preds)}")
                print(f"   - 预测范围: xy=[{matched_ft_preds[:, :2].min():.2f}, {matched_ft_preds[:, :2].max():.2f}]")
                print(f"   - 目标范围: xy=[{matched_ft_targets[:, :2].min():.2f}, {matched_ft_targets[:, :2].max():.2f}]")
                self._tal_matching_stats_printed = True
            
            # 计算损失
            xy_loss = self.fourier_xy_loss(matched_ft_preds[:, :2], matched_ft_targets[:, :2])
            
            # 系数损失（应用loop_loss）
            # 🔧 维度对齐：确保预测和目标的ft_len一致
            if matched_ft_preds.shape[1] != matched_ft_targets.shape[1]:
                min_len = min(matched_ft_preds.shape[1], matched_ft_targets.shape[1])
                if not hasattr(self, '_dim_align_warned'):
                    print(f"⚠️ [维度对齐] pred={matched_ft_preds.shape[1]} vs target={matched_ft_targets.shape[1]}, 对齐到{min_len}")
                    self._dim_align_warned = True
                matched_ft_preds = matched_ft_preds[:, :min_len]
                matched_ft_targets = matched_ft_targets[:, :min_len]
            
            actual_term = (matched_ft_preds.shape[1] - 2) // 4
            
            if self.n_loop > 0 and self.cm is not None:
                # 🔧 确保cm在正确设备上
                cm_device = self.cm.to(matched_ft_preds.device)
                
                # 🔧 对齐cm长度
                if cm_device.shape[0] > actual_term:
                    cm_device = cm_device[:actual_term]
                elif cm_device.shape[0] < actual_term:
                    last_val = cm_device[-1]
                    extra = torch.full((actual_term - cm_device.shape[0],), last_val.item(), device=cm_device.device)
                    cm_device = torch.cat([cm_device, extra])
                
                matched_ft_targets_rotated = loop_loss(
                    self.n_loop,
                    matched_ft_targets,
                    matched_ft_preds,
                    cm_device,
                    self.ec
                )
                # 🔧 添加：使用cm归一化损失（YOLOv5-FT风格）
                coef_loss = self._ftloss_coef_cm(
                    matched_ft_preds[:, 2:],
                    matched_ft_targets_rotated[:, 2:],
                    actual_term
                )
            else:
                coef_loss = self.fourier_coef_loss(matched_ft_preds[:, 2:], matched_ft_targets[:, 2:])
            
            return xy_loss, coef_loss
        
        # 使用简化匹配 (回退方案)
        elif not use_tal_matching:
            # 🔧 方案C：简化匹配 - 直接匹配GT中心点到最近的预测点
            # 不依赖TAL，让傅里叶任务独立学习
            
            # 计算所有anchor points (跨所有尺度)
            # 🔧 na=3升级：每个grid位置有na个anchor
            anchor_points = []
            stride_tensor = []
            for i, ft_pred in enumerate(fourier_preds):
                if ft_pred is None:
                    continue
                
                # 🔧 兼容4D和5D输入
                if ft_pred.dim() == 5:
                    # 新格式(na=3): [bs, na, H, W, ft_length]
                    _, na, h, w, _ = ft_pred.shape
                elif ft_pred.dim() == 4:
                    # 旧格式(na=1): [bs, ft_length, H, W]
                    _, _, h, w = ft_pred.shape
                    na = 1
                else:
                    continue
                
                stride = self.stride[i] if i < len(self.stride) else self.stride[-1]
                
                # 生成网格点
                yv, xv = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
                grid = torch.stack([xv, yv], dim=-1).to(device)  # [H, W, 2]
                anchor_pts = (grid + 0.5) * stride  # 转换到图像坐标
                
                # 🔧 na=3: 每个grid位置重复na次
                # [H, W, 2] -> [H*W, 2] -> [na, H*W, 2] -> [na*H*W, 2]
                anchor_pts_flat = anchor_pts.reshape(-1, 2)  # [H*W, 2]
                anchor_pts_repeated = anchor_pts_flat.unsqueeze(0).repeat(na, 1, 1).reshape(-1, 2)  # [na*H*W, 2]
                
                anchor_points.append(anchor_pts_repeated)
                stride_tensor.append(torch.full((na*h*w,), stride, device=device))
            
            anchor_points = torch.cat(anchor_points, dim=0)  # [N, 2], N = na×(H1×W1 + H2×W2 + H3×W3)
            stride_tensor = torch.cat(stride_tensor, dim=0)  # [N]
            
            # 获取GT bboxes和batch索引
            gt_bboxes = batch['bboxes'].to(device)  # [total_gt_det, 4] - 检测目标的bbox
            
            # 🔍 调试：检查数据一致性（只打印一次）
            if not hasattr(self, '_data_consistency_checked'):
                print(f"\n🔍 [数据一致性检查]:")
                print(f"   - gt_bboxes.shape: {gt_bboxes.shape}")
                print(f"   - fourier_targets.shape: {fourier_targets.shape}")
                print(f"   - ft_batch_idx.shape: {ft_batch_idx.shape}")
                print(f"   - ft_batch_idx 唯一值: {torch.unique(ft_batch_idx).tolist()}")
                print(f"   - batch_size: {all_ft_preds.shape[0]}")
                
                # 检查每个batch的GT数量
                for bid in range(all_ft_preds.shape[0]):
                    ft_count = (ft_batch_idx == bid).sum().item()
                    if 'batch_idx' in batch:
                        det_count = (batch['batch_idx'].to(device) == bid).sum().item()
                        print(f"   - Batch {bid}: fourier={ft_count}, detection={det_count}")
                    else:
                        print(f"   - Batch {bid}: fourier={ft_count}")
                
                self._data_consistency_checked = True
            
            # 🔧 关键假设：fourier_targets和gt_bboxes是一一对应的
            # 如果长度匹配，直接使用索引；否则需要通过batch_idx映射
            if gt_bboxes.shape[0] == fourier_targets.shape[0]:
                # 理想情况：长度相同，直接对应
                pass
            else:
                # 长度不同，需要通过batch_idx建立映射
                if not hasattr(self, '_length_mismatch_warned'):
                    print(f"⚠️ [数据不匹配] gt_bboxes({gt_bboxes.shape[0]}) != fourier_targets({fourier_targets.shape[0]})")
                    self._length_mismatch_warned = True
            
            # 🔧 关键修复：batch['bboxes'] 是归一化坐标 (0-1)，需要转换为像素坐标
            # 以便与 anchor_points (像素坐标) 进行距离计算
            imgsz = batch['img'].shape[2:]  # (H, W) = (640, 640)
            gt_bboxes_pixel = gt_bboxes.clone()
            gt_bboxes_pixel[:, [0, 2]] *= imgsz[1]  # x1, x2 * width
            gt_bboxes_pixel[:, [1, 3]] *= imgsz[0]  # y1, y2 * height
            
            # 🔧 关键修复：按batch分组处理
            ft_pred_list = []
            ft_target_list = []
            gt_indices_list = []
            
            # 获取batch数量
            batch_size = all_ft_preds.shape[0]
            
            for batch_id in range(batch_size):
                # 找到当前batch的所有傅里叶GT（而不是检测GT）
                batch_mask = (ft_batch_idx == batch_id)
                if not batch_mask.any():
                    continue
                
                # 当前batch的GT索引（在fourier_targets中的索引）
                batch_gt_indices = torch.where(batch_mask)[0]  # [n_gt_in_batch]
                
                # 🔧 关键修复：确保索引在有效范围内
                max_gt_idx = gt_bboxes.shape[0] - 1
                if (batch_gt_indices > max_gt_idx).any():
                    print(f"⚠️ [索引越界警告] batch_id={batch_id}, batch_gt_indices范围=[{batch_gt_indices.min()}, {batch_gt_indices.max()}], gt_bboxes大小={gt_bboxes.shape[0]}")
                    # 过滤掉越界的索引
                    batch_gt_indices = batch_gt_indices[batch_gt_indices <= max_gt_idx]
                    if len(batch_gt_indices) == 0:
                        continue
                
                # 🔧 从fourier_targets中获取对应的中心点
                # fourier_targets的前2维就是中心点 (已归一化到图像坐标)
                batch_ft_targets = fourier_targets[batch_gt_indices]  # [n_gt_in_batch, ft_length]
                batch_ft_centers = batch_ft_targets[:, :2]  # [n_gt_in_batch, 2]
                
                # 🔧 如果fourier中心点是归一化的(0-1)，转换为像素坐标
                if batch_ft_centers.max() <= 1.0:
                    batch_ft_centers_pixel = batch_ft_centers.clone()
                    batch_ft_centers_pixel[:, 0] *= imgsz[1]  # x * width
                    batch_ft_centers_pixel[:, 1] *= imgsz[0]  # y * height
                else:
                    batch_ft_centers_pixel = batch_ft_centers
                
                # 转到CPU进行距离计算（避免CUDA assert）
                batch_ft_centers_cpu = batch_ft_centers_pixel.cpu()  # [n_gt_in_batch, 2]
                
                # 🔍 调试：检查数据有效性
                if not hasattr(self, '_cdist_debug_printed'):
                    print(f"\n🔍 [简化匹配 - Batch {batch_id} 数据检查]:")
                    print(f"   - batch_ft_centers_cpu.shape: {batch_ft_centers_cpu.shape}")
                    print(f"   - batch_ft_centers_cpu 有NaN: {torch.isnan(batch_ft_centers_cpu).any()}")
                    print(f"   - batch_ft_centers_cpu 有Inf: {torch.isinf(batch_ft_centers_cpu).any()}")
                    if batch_ft_centers_cpu.numel() > 0:
                        print(f"   - batch_ft_centers_cpu 范围: [{batch_ft_centers_cpu.min():.2f}, {batch_ft_centers_cpu.max():.2f}]")
                    print(f"   - anchor_points.shape: {anchor_points.shape}")
                    print(f"   - anchor_points 有NaN: {torch.isnan(anchor_points).any()}")
                    print(f"   - anchor_points 有Inf: {torch.isinf(anchor_points).any()}")
                    if anchor_points.numel() > 0:
                        print(f"   - anchor_points 范围: [{anchor_points.min():.2f}, {anchor_points.max():.2f}]")
                    self._cdist_debug_printed = True
                
                # batch_ft_centers_cpu 已经在CPU上了，anchor_points需要转到CPU
                anchor_points_cpu = anchor_points.cpu()
                
                # 计算距离矩阵 [n_gt_in_batch, N] (在CPU上)
                dist = torch.cdist(batch_ft_centers_cpu, anchor_points_cpu)
                
                # 🔧 方案F：降低k值，减少anchor选择的随机性和不均匀性
                # YOLOv5-FT使用anchor-based，每个GT只对应1个anchor（更稳定）
                # 这里降低k值以减少na=3带来的随机性
                k = min(3, anchor_points_cpu.shape[0])  # 从9降到3
                _, topk_indices_cpu = torch.topk(dist, k, dim=1, largest=False)  # [n_gt_in_batch, k]
                max_anchor_idx = all_ft_preds.shape[1] - 1
                
                # 裁剪超出范围的索引
                topk_indices_clipped = torch.clamp(topk_indices_cpu, 0, max_anchor_idx)
                
                # 检查是否有越界（仅第一次警告）
                if not hasattr(self, '_anchor_idx_warning_printed'):
                    if (topk_indices_cpu != topk_indices_clipped).any():
                        invalid_count = (topk_indices_cpu != topk_indices_clipped).sum().item()
                        print(f"⚠️ [简化匹配] 检测到{invalid_count}个越界索引")
                        print(f"   - batch_id: {batch_id}")
                        print(f"   - all_ft_preds.shape: {all_ft_preds.shape}")
                        print(f"   - anchor_points.shape: {anchor_points.shape}")
                        print(f"   - topk_indices范围: [{topk_indices_cpu.min()}, {topk_indices_cpu.max()}]")
                        print(f"   - 允许范围: [0, {max_anchor_idx}]")
                        self._anchor_idx_warning_printed = True
                
                # 转回GPU
                topk_indices_safe = topk_indices_clipped.to(device)
                
                # 提取正样本
                for local_gt_idx, global_gt_idx in enumerate(batch_gt_indices):
                    anchor_indices = topk_indices_safe[local_gt_idx]  # [k]
                    
                    for anchor_idx in anchor_indices:
                        # 🔧 关键修复：确保anchor_idx是Python int而不是tensor
                        anchor_idx_int = int(anchor_idx.item()) if isinstance(anchor_idx, torch.Tensor) else int(anchor_idx)
                        
                        # 🔍 额外安全检查：确保索引在有效范围内
                        if not (0 <= anchor_idx_int < all_ft_preds.shape[1]):
                            if not hasattr(self, '_idx_error_printed'):
                                print(f"⚠️ [索引越界] anchor_idx={anchor_idx_int}, all_ft_preds.shape[1]={all_ft_preds.shape[1]}")
                                self._idx_error_printed = True
                            continue  # 跳过这个无效的anchor
                        
                        pred = all_ft_preds[batch_id, anchor_idx_int]  # [ft_length]
                        ft_pred_list.append(pred)
                        ft_target_list.append(fourier_targets[global_gt_idx])
                        gt_indices_list.append(global_gt_idx.item())
            
            if len(ft_pred_list) == 0:
                return xy_loss, coef_loss
            
            ft_pred_fg = torch.stack(ft_pred_list, dim=0)  # [M, ft_length]
            ft_target_fg = torch.stack(ft_target_list, dim=0)  # [M, ft_length]
            gt_indices = torch.tensor(gt_indices_list, device=device, dtype=torch.long)  # [M]
            
        else:
            # 原始方案：使用TAL匹配
            fg_mask = self.last_fg_mask  # [bs, N]
            target_gt_idx = self.last_target_gt_idx  # [bs, N]
            
            # 提取前景预测
            ft_pred_fg = all_ft_preds[fg_mask]  # [M, ft_length]  M = 前景总数
            
            if ft_pred_fg.shape[0] == 0:
                if not hasattr(self, '_zero_fg_warned'):
                    print(f"⚠️ [傅里叶损失] 前景mask为空，无正样本")
                    self._zero_fg_warned = True
                return xy_loss, coef_loss
            
            # 提取对应的GT（使用target_gt_idx）
            gt_indices = target_gt_idx[fg_mask].long()  # [M]
            ft_target_fg = fourier_targets[gt_indices]  # [M, ft_length]
        
        # 4. 过滤有效目标（系数和不为0）
        valid_mask = (ft_target_fg.abs().sum(-1) > 1e-6)
        if not valid_mask.any():
            if not hasattr(self, '_zero_valid_warned'):
                print(f"⚠️ [傅里叶损失] 有效目标为0（系数和≤1e-6）")
                self._zero_valid_warned = True
            return xy_loss, coef_loss
        
        ft_pred_valid = ft_pred_fg[valid_mask]
        ft_target_valid = ft_target_fg[valid_mask]
        gt_indices_valid = gt_indices[valid_mask]  # 🔧 关键：过滤后的GT索引
        
        # 🎯 ========== Hard Sample Mining: 只对困难样本施加Fourier loss ==========
        # 🔍 调试：确认pred_scores状态
        if not hasattr(self, '_pred_scores_debug_printed'):
            print(f"\n🔍 [Hard Mining Debug]:")
            print(f"   - pred_scores type: {type(pred_scores)}")
            print(f"   - pred_scores is None: {pred_scores is None}")
            if pred_scores is not None:
                print(f"   - pred_scores shape: {pred_scores.shape}")
            print(f"   - valid_mask exists: {valid_mask is not None}")
            print(f"   - fg_mask exists: {hasattr(self, 'last_fg_mask')}")
            self._pred_scores_debug_printed = True
        
        if pred_scores is not None:
            # 1. 提取前景样本的分类分数（最大类别概率）
            # pred_scores: [bs, N, nc] → 提取前景 → [M, nc] → 取最大值 → [M]
            pred_scores_fg = pred_scores.sigmoid()  # [bs, N, nc]
            pred_scores_fg_flat = pred_scores_fg[fg_mask]  # [M, nc] M=前景总数
            
            if valid_mask is not None:
                pred_scores_valid = pred_scores_fg_flat[valid_mask]  # [M', nc] M'=有效前景数
            else:
                pred_scores_valid = pred_scores_fg_flat
            
            # 取每个样本的最大类别置信度
            max_scores, _ = pred_scores_valid.max(dim=1)  # [M']
            
            # 2. 定义困难样本阈值
            hard_threshold = 0.6  # 🎛️ 可调参数：低于此置信度的为困难样本
            hard_mask = max_scores < hard_threshold
            
            # 3. 统计信息
            total_samples = len(max_scores)
            hard_samples = hard_mask.sum().item()
            hard_ratio = hard_samples / max(total_samples, 1) * 100
            
            # 打印调试信息（每50次）
            if not hasattr(self, '_hard_sample_debug_count'):
                self._hard_sample_debug_count = 0
            self._hard_sample_debug_count += 1
            
            if self._hard_sample_debug_count % 50 == 1:
                print(f"\n🎯 [Hard Sample Mining - Batch {self._hard_sample_debug_count}]:")
                print(f"   - 总正样本: {total_samples}")
                print(f"   - 困难样本 (score < {hard_threshold}): {hard_samples} ({hard_ratio:.1f}%)")
                print(f"   - 置信度范围: [{max_scores.min().item():.3f}, {max_scores.max().item():.3f}]")
                print(f"   - 平均置信度: {max_scores.mean().item():.3f}")
            
            # 4. 只对困难样本计算Fourier loss
            if hard_samples > 0:
                ft_pred_valid = ft_pred_valid[hard_mask]
                ft_target_valid = ft_target_valid[hard_mask]
                gt_indices_valid = gt_indices_valid[hard_mask]
                
                if self._hard_sample_debug_count % 50 == 1:
                    print(f"   ✅ Fourier loss只施加在 {hard_samples} 个困难样本上")
            else:
                # 所有样本都是高置信度，不需要Fourier辅助
                if self._hard_sample_debug_count % 50 == 1:
                    print(f"   ⚠️ 所有样本置信度都 ≥ {hard_threshold}，跳过Fourier loss")
                return torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)
        else:
            # 没有pred_scores，使用所有正样本（保持原有行为）
            if not hasattr(self, '_no_pred_scores_warned'):
                print("⚠️ [Hard Sample Mining] pred_scores未传入，使用所有正样本")
                self._no_pred_scores_warned = True
        
        # 🔧 方案D升级：使用真实Anchor归一化（na=3，完全模仿YOLOv5-FT）
        # 原因：网络输出的是相对于Anchor的系数，GT也应该用Anchor归一化
        # 这样网络学习的目标是一致的（都是相对于Anchor的）
        
        # 获取每个pred对应的层索引和anchor索引
        # all_ft_preds是拼接后的，需要反推每个pred来自哪个层的哪个anchor
        layer_indices = []
        anchor_indices = []  # 新增：记录每个pred来自哪个anchor (0,1,2)
        cumsum = 0
        for i, ft_pred in enumerate(fourier_preds):
            if ft_pred is None:
                continue
            
            # 🔧 兼容4D和5D输入
            if ft_pred.dim() == 5:
                # 新格式(na=3): [bs, na, H, W, ft_length]
                _, na, h, w, _ = ft_pred.shape
                n_points = na * h * w
                # 记录每个点的层索引和anchor索引
                for a in range(na):
                    layer_indices.extend([i] * (h * w))
                    anchor_indices.extend([a] * (h * w))
            elif ft_pred.dim() == 4:
                # 旧格式(na=1): [bs, ft_length, H, W]
                _, _, h, w = ft_pred.shape
                n_points = h * w
                layer_indices.extend([i] * n_points)
                anchor_indices.extend([0] * n_points)  # 只有1个anchor
            cumsum += n_points
        
        # 为每个有效预测点获取对应的Anchor
        pred_layer_indices = torch.tensor([layer_indices[idx] for idx in range(len(layer_indices))], device=device)
        pred_anchor_indices = torch.tensor([anchor_indices[idx] for idx in range(len(anchor_indices))], device=device)
        
        # 🔧 关键升级：使用真实Anchor代替伪anchor
        # Anchor来自FTInfer.anchors: [nl, na*2] 或 [nl, na, 2]
        
        # 🔧 安全检查：如果stride长度不匹配nl，使用默认值
        if len(ft_model.stride) != ft_model.nl:
            if not hasattr(self, '_stride_warning_printed'):
                print(f"\n⚠️ [Anchor] FTInfer stride未正确初始化")
                print(f"   - 期望: {ft_model.nl} 个元素")
                print(f"   - 实际: {len(ft_model.stride)} 个元素 {ft_model.stride}")
                print(f"   - 解决: 使用默认stride [8.0, 16.0, 32.0]")
                self._stride_warning_printed = True
            default_strides = torch.tensor([8.0, 16.0, 32.0], device=device)[:ft_model.nl]
        else:
            default_strides = None
        
        # 🔧 na=3: 获取每个层的每个anchor的[w,h]
        # ft_model.anchors: [nl, na*2] → reshape → [nl, na, 2]
        anchors = ft_model.anchors_buffer.to(device)  # [nl, na, 2] (网格单位)
        
        # 转换为像素单位: anchors × stride
        anchors_pixel = []
        for i in range(ft_model.nl):
            stride_i = default_strides[i].item() if default_strides is not None else ft_model.stride[i].item()
            anchors_pixel.append(anchors[i] * stride_i)  # [na, 2]
        anchors_pixel = torch.stack(anchors_pixel, dim=0)  # [nl, na, 2]
        
        # 🔧 na=3升级：为每个有效目标分配正确的Anchor
        # 目标可能来自不同的层和不同的anchor
        
        # 获取GT bbox用于匹配最佳Anchor（YOLOv5-FT风格）
        gt_bboxes = batch['bboxes'].to(device)  # [total_gt_det, 4] xyxy格式
        gt_indices_valid_list = gt_indices[valid_mask].cpu().tolist() if use_simplified_matching else gt_indices_valid.cpu().tolist()
        
        # 🔧 简化方案1：根据GT bbox尺寸分配到合适的层，然后在该层选择最佳anchor
        # 小目标 → P3, 中目标 → P4, 大目标 → P5
        target_bboxes = gt_bboxes[gt_indices_valid] if gt_bboxes.shape[0] > max(gt_indices_valid).item() else gt_bboxes[gt_indices_valid.clamp(0, gt_bboxes.shape[0]-1)]
        bbox_wh_real = target_bboxes[:, 2:] - target_bboxes[:, :2]  # [M, 2]
        bbox_area = (bbox_wh_real[:, 0] * bbox_wh_real[:, 1]).clamp(min=1.0)
        
        # 根据面积分配层（stride=8,16,32 → 面积阈值约为64^2和128^2）
        layer_assignment = torch.zeros(len(bbox_area), dtype=torch.long, device=device)
        layer_assignment[bbox_area < 64*64] = 0  # P3/8: 小目标
        layer_assignment[(bbox_area >= 64*64) & (bbox_area < 128*128)] = 1  # P4/16: 中目标
        layer_assignment[bbox_area >= 128*128] = min(2, ft_model.nl-1)  # P5/32: 大目标
        
        # 🔧 na=3：在分配的层中选择最佳anchor（基于wh IoU）
        # 为每个目标找到最佳anchor
        best_anchors = []
        for i, layer_idx in enumerate(layer_assignment):
            layer_idx = layer_idx.item()
            gt_wh = bbox_wh_real[i]  # [2]
            layer_anchors = anchors_pixel[layer_idx]  # [na, 2]
            
            # 计算IoU（简化版：只比较wh，不考虑中心点）
            # IoU = intersection / union
            inter = torch.min(gt_wh.unsqueeze(0), layer_anchors).prod(dim=1)  # [na]
            union = gt_wh.prod() + layer_anchors.prod(dim=1) - inter  # [na]
            iou = inter / union.clamp(min=1e-6)  # [na]
            
            # 选择IoU最高的anchor
            best_anchor_idx = iou.argmax().item()
            best_anchor_wh = layer_anchors[best_anchor_idx]  # [2]
            best_anchors.append(best_anchor_wh)
        
        bbox_anchor = torch.stack(best_anchors, dim=0)  # [M, 2]
        bbox_anchor = bbox_anchor.clamp(min=1.0)  # 防止除零
        
        # 🔧 构造[w,w,h,h]系数矩阵（使用匹配的Anchor）
        bbox_coef = bbox_anchor.view(-1, 2, 1).repeat(1, 1, 2).view(-1, 4)  # [M, 2] → [M, 4]
        # 结果: [[anchor_w, anchor_w, anchor_h, anchor_h], ...]
        
        # 扩展到所有傅里叶阶数
        bbox_coef_full = bbox_coef.repeat(1, self.ft_coef)  # [M, 4*ft_coef]
        
        # 1. 中心点损失（添加0.5归一化，与YOLOv5-FT一致）
        xy_pred = 0.5 + ft_pred_valid[:, :2]
        xy_target = ft_target_valid[:, :2]
        xy_loss = self.fourier_xy_loss(xy_pred, xy_target)
        
        # 2. 傅里叶系数损失（使用loop_loss + 伪anchor的[w,w,h,h]归一化）
        if self.n_loop > 0 and ft_pred_valid.shape[0] > 0:
            # 🔧 方案D改进：使用伪anchor归一化（而不是真实bbox）
            # 原因：网络输出的是相对于伪anchor的系数，GT也应该用伪anchor归一化
            # 这样网络学习的目标是一致的（都是相对于伪anchor的）
            
            # 🔧 关键：预测已经是相对系数（网络输出），直接使用
            ft_pred_norm = ft_pred_valid.clone()
            # 不需要再除以任何东西，因为网络已经输出相对系数
            
            # 🔧 关键：GT需要用伪anchor归一化（绝对→相对）
            ft_target_norm = ft_target_valid.clone()
            ft_target_norm[:, 2:] = ft_target_norm[:, 2:] / bbox_coef_full  # 绝对系数 / 伪anchor = 相对系数
            
            # ✅ 使用loop_loss找最佳旋转（在归一化/相对系数空间）
            # 🔧 确保cm在正确设备上
            cm_device = self.cm.to(ft_pred_norm.device) if self.cm is not None else None
            ft_target_optimal_norm = loop_loss(
                self.n_loop, 
                ft_target_norm,  # 归一化后的目标（相对系数）
                ft_pred_norm,    # 预测（已经是相对系数）
                cm_device, 
                self.ec
            )
            
            # 提取系数部分计算损失（已归一化）
            coef_pred_norm = ft_pred_norm[:, 2:]
            coef_target_optimal_norm = ft_target_optimal_norm[:, 2:]
            coef_loss = self.fourier_coef_loss(coef_pred_norm, coef_target_optimal_norm)
        else:
            # 不使用loop_loss（也需要归一化）
            # 🔧 使用Anchor归一化
            coef_pred = ft_pred_valid[:, 2:]  # 预测已经是相对系数
            coef_target = ft_target_valid[:, 2:] / bbox_coef_full  # GT需要归一化
            coef_loss = self.fourier_coef_loss(coef_pred, coef_target)
        
        return xy_loss, coef_loss
    
    def _ftloss_coef_cm(self, ft_coef_pred, ft_coef_target, actual_term):
        """
        ✅ cm归一化损失（从YOLOv5-FT移植）
        
        对每组4个系数分别计算损失并用cm归一化
        低阶权重大，高阶权重小
        
        Args:
            ft_coef_pred: [M, 4*term] 预测值
            ft_coef_target: [M, 4*term] 目标值
            actual_term: 实际的term数量
        
        Returns:
            total_loss: 标量
        """
        if ft_coef_pred.shape[-1] % 4 != 0:
            print(f"⚠️ [_ftloss_coef_cm] 系数长度不是4的倍数: {ft_coef_pred.shape[-1]}")
            return self.fourier_coef_loss(ft_coef_pred, ft_coef_target)
        
        term = actual_term if actual_term is not None else ft_coef_pred.shape[-1] // 4
        
        if self.cm is None:
            return self.fourier_coef_loss(ft_coef_pred, ft_coef_target)
        
        total_loss = 0.0
        cm_device = self.cm.to(ft_coef_pred.device)
        
        # 对齐cm长度
        if cm_device.shape[0] > term:
            cm_device = cm_device[:term]
        elif cm_device.shape[0] < term:
            last_val = cm_device[-1]
            extra = torch.full((term - cm_device.shape[0],), last_val.item(), device=cm_device.device)
            cm_device = torch.cat([cm_device, extra])
        
        # 遍历每组傅里叶系数
        for k in range(term):
            start_idx = 4 * k
            end_idx = 4 * (k + 1)
            
            # 安全检查
            if end_idx > ft_coef_pred.shape[1]:
                break
            
            pred_segment = ft_coef_pred[:, start_idx:end_idx]  # [M, 4]
            target_segment = ft_coef_target[:, start_idx:end_idx]  # [M, 4]
            
            # 🎯 关键：目标除以(ec + cm[k])进行归一化
            # 低阶: cm[0]=1.0 → 权重大
            # 高阶: cm[3]=0.25 → 权重小
            target_normalized = target_segment / (self.ec + cm_device[k])
            
            segment_loss = self.fourier_coef_loss(pred_segment, target_normalized)
            total_loss += segment_loss
        
        return total_loss
    
    def ftloss_coef_cm(self, ft_coef_pred, ft_coef_target):
        """向后兼容的方法名"""
        term = ft_coef_pred.shape[-1] // 4
        return self._ftloss_coef_cm(ft_coef_pred, ft_coef_target, term)
    
    def _weighted_fourier_loss(self, coef_pred, coef_target, class_labels):
        """PPE类别加权的傅里叶系数损失"""
        base_loss = self.fourier_coef_loss(coef_pred, coef_target)
        
        if class_labels is not None and len(self.ppe_class_weights) > 0:
            avg_weight = sum(self.ppe_class_weights.values()) / len(self.ppe_class_weights)
            return base_loss * avg_weight
        
        return base_loss

