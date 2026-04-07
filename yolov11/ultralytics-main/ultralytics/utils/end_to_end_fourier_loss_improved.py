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
                use_gradient_stop=False,
                use_simplified_matching=False,
                use_router=False,      # 默认关闭树形路由（v5：na=1 统一 4 阶）
                fourier_start_epoch=0):   # 从第0轮即开启Fourier，全程参与训练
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
        
        # ⏱ Fourier 延迟启动：检测稳定后再开启形状学习
        # 全新训练前 50 轮：backbone 特征变化剧烈 + TAL 分配不稳定 → FTInfer 无法学习
        # 50 轮后检测收敛，Fourier 目标位置固定，FTInfer 可以有效学习轮廓
        self.fourier_start_epoch = fourier_start_epoch
        self.current_epoch = 0    # 由 Trainer 的 on_train_epoch_start 回调更新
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
        
        # 🌲 MSDNet风格边界复杂度路由器
        # use_router 由构造参数直接传入（tasks.py 从 FTInfer.use_router 读取），
        # 默认 False，避免依赖懒加载时机问题。
        if use_router:
            try:
                from ultralytics.nn.modules.network.tree_router import BoundaryComplexityRouter
                self.tree_router = BoundaryComplexityRouter(
                    threshold    = 0.25,
                    simple_coef  = 2,
                    complex_coef = self.ft_coef,
                )
                print(f"✅ [ImprovedFourierLoss] BoundaryComplexityRouter 已初始化 "
                      f"(简单=2阶/10维, 复杂={self.ft_coef}阶/{2+4*self.ft_coef}维, 阈值=0.25)")
            except Exception as _e:
                self.tree_router = None
                print(f"⚠️  [ImprovedFourierLoss] BoundaryComplexityRouter 加载失败: {_e}")
        else:
            self.tree_router = None
            print(f"✅ [ImprovedFourierLoss] 树形路由已禁用（use_router=False）"
                  f"，所有样本统一使用 {self.ft_coef} 阶/{2+4*self.ft_coef} 维预测")
        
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
            self.ft_model = fourier_head  # 缓存 FTInfer 模块引用，供 loss 计算时使用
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
            self.ft_model = None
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

        # 验证时 _predict_once 返回 (inference_out, training_feats) 元组
        # 与 v8DetectionLoss 保持一致：取 preds[1] 获取原始训练特征
        if isinstance(preds, tuple):
            preds = preds[1]

        # ── 诊断日志（每次 forward 只打印一次，区分训练/验证模式）──────────────
        _is_training_mode = (self.current_epoch >= 0)  # 占位，下面用 torch.is_grad_enabled
        _mode_tag = "TRAIN" if torch.is_grad_enabled() else "VAL"
        _dbg_key = f"_preds_debug_{_mode_tag}"
        if not hasattr(self, _dbg_key):
            setattr(self, _dbg_key, True)
            def _shape(t):
                if isinstance(t, torch.Tensor): return tuple(t.shape)
                if isinstance(t, (list, tuple)): return f"[{len(t)}]→{type(t[0]).__name__ if t else 'empty'}"
                return type(t).__name__
            print(f"\n[FourierLoss][{_mode_tag}] preds 结构诊断:")
            print(f"  type(preds)={type(preds).__name__}, len={len(preds) if hasattr(preds,'__len__') else 'N/A'}")
            for _i, _p in enumerate(preds[:4]):
                print(f"  preds[{_i}] = {_shape(_p)}")
        # ─────────────────────────────────────────────────────────────────────

        # eval 模式修复：FTInfer 在 eval 时返回 (inference, raw_preds) 元组
        # 导致 preds[1] = (det_feats_list, (ft_inference, ft_raw)) 嵌套结构
        # 需要展开成 [det_p3, det_p4, det_p5, ft_p3, ft_p4, ft_p5] 6个张量
        if isinstance(preds, (list, tuple)) and len(preds) == 2:
            first, second = preds[0], preds[1]
            # 判断是否是 (det_feats_list, ft_tuple) 形式
            if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
                # second 可能是 (ft_inference, ft_raw_preds) 元组
                ft_part = second[1] if (len(second) == 2 and isinstance(second[0], list)
                                        and isinstance(second[1], list)) else second
                preds = list(first) + list(ft_part)
                if not hasattr(self, f"_preds_unpack_{_mode_tag}"):
                    setattr(self, f"_preds_unpack_{_mode_tag}", True)
                    print(f"  [FourierLoss][{_mode_tag}] 嵌套展开后 len(preds)={len(preds)}")

        # 分离Detect和FTInfer预测
        if len(preds) == 6:
            detection_feats = list(preds[:3])
            
            # ⏱ Fourier 延迟启动：检测稳定前跳过 Fourier 计算
            # 全新训练前期：TAL分配剧烈变化 → Fourier目标不稳定 → FTInfer无法收敛
            fourier_active = (self.current_epoch >= self.fourier_start_epoch)
            if not fourier_active and not hasattr(self, '_fourier_delay_printed'):
                print(f"\n⏱ [FourierLoss] Fourier 延迟启动中（当前 epoch={self.current_epoch}，"
                      f"将在 epoch={self.fourier_start_epoch} 后开启）")
                self._fourier_delay_printed = True
            if fourier_active and hasattr(self, '_fourier_delay_printed'):
                print(f"\n✅ [FourierLoss] Fourier 已激活（epoch={self.current_epoch}）")
                del self._fourier_delay_printed

            fourier_feats = list(preds[3:]) if fourier_active else []
            has_fourier = fourier_active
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
        # 防止标签越界触发 CUDA device-side assert（label >= nc 或 < 0）
        gt_labels = gt_labels.clamp(0, self.nc - 1).long()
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
            fourier_xy_loss, fourier_coef_loss = self._compute_fourier_loss_unified(
                fourier_feats, batch['fourier_targets'], batch, 
                fg_mask, target_gt_idx, anchor_points, stride_tensor, batch_size
            )
        
        # 🔍 调试：打印Fourier损失（每10次打印一次，更频繁）
        if not hasattr(self, '_fourier_loss_debug_count'):
            self._fourier_loss_debug_count = 0
        self._fourier_loss_debug_count += 1
        
        if self._fourier_loss_debug_count % 10 == 1:
            # 用 per-image 值做比较（都不乘 batch_size），反映真实梯度占比
            ft_weighted_per_img = (self.ft_xy_weight * fourier_xy_loss +
                                   self.ft_coef_weight * fourier_coef_loss).item()
            det_per_img = loss.sum().item()   # hyp 权重在此之后才乘，这里是 raw sum

            print(f"\n🔍 [Fourier Loss Debug - Batch {self._fourier_loss_debug_count}]:")
            print(f"   - fg_mask.sum(): {fg_mask.sum().item()}")
            print(f"   - fourier_xy_loss:   {fourier_xy_loss.item():.6f}  (×ft_xy_weight={self.ft_xy_weight})")
            print(f"   - fourier_coef_loss: {fourier_coef_loss.item():.6f}  (×ft_coef_weight={self.ft_coef_weight})")
            print(f"   ⚡ Weighted Fourier (per-img): {ft_weighted_per_img:.6f}")
            print(f"   📊 Detection sum   (per-img): {det_per_img:.6f}  "
                  f"[box={loss[0].item():.4f} cls={loss[1].item():.4f} dfl={loss[2].item():.4f}]")
            ratio = 100 * ft_weighted_per_img / (det_per_img + ft_weighted_per_img + 1e-6)
            print(f"   📈 Fourier / Total ratio (per-img): {ratio:.2f}%  "
                  f"[目标 4-6%，两者均已 ×batch_size={batch_size}]")
        
        # 应用权重（兼容dict和对象两种格式）
        loss[0] *= self.hyp.box if hasattr(self.hyp, 'box') else self.hyp.get('box', 7.5)
        loss[1] *= self.hyp.cls if hasattr(self.hyp, 'cls') else self.hyp.get('cls', 0.5)
        loss[2] *= self.hyp.dfl if hasattr(self.hyp, 'dfl') else self.hyp.get('dfl', 1.5)
        
        # 合并总损失
        # ⚠️ 关键：Fourier 损失必须也乘以 batch_size，与检测损失保持相同梯度量级。
        #    检测损失在 v8DetectionLoss 内已归一化为 per-image 均值后 × batch_size；
        #    Fourier 损失同样是 per-image 均值，不乘 batch_size 会导致梯度贡献缩小 16 倍
        #    → Fourier 实际占比仅 ~0.5%（目标 4-6%）。
        total_loss = (loss.sum() +
                     self.ft_xy_weight * fourier_xy_loss +
                     self.ft_coef_weight * fourier_coef_loss) * batch_size
        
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
                                       fg_mask, target_gt_idx, anchor_points, stride_tensor, batch_size):
        """
        计算傅里叶损失（统一匹配模式，对照 v8 CompleteFourierLossV8._compute_fourier_loss）

        fourier_targets: [total_objs, ft_length]（不含 batch_idx 列）
        ft_batch_idx  : 由 batch['ft_batch_idx'] 单独提供，[total_objs]

        TAL 产生的 fg_mask / target_gt_idx 是针对 Detect（anchor-free, N=8400）的；
        FTInfer 有 na=3 个 anchor，展平后 N_ft = na * 8400 = 25200。
        """
        device = fourier_feats[0].device
        xy_loss   = torch.tensor(0.0, device=device)
        coef_loss = torch.tensor(0.0, device=device)

        ft_model = getattr(self, 'ft_model', None)
        if ft_model is None:
            return xy_loss, coef_loss

        fourier_targets = fourier_targets.to(device)
        if fourier_targets.shape[0] == 0:
            return xy_loss, coef_loss

        # ── 对照 v8：ft_batch_idx 独立字段，fourier_targets 为纯 ft 数据 ──────
        ft_batch_idx = batch.get('ft_batch_idx', batch['batch_idx']).to(device).long()
        ft_data      = fourier_targets.float()   # [total_ft_objs, ft_length=18]

        # 对齐：如果 ft_batch_idx 与 ft_data 行数不同（安全保护）
        if ft_batch_idx.shape[0] != ft_data.shape[0]:
            min_n = min(ft_batch_idx.shape[0], ft_data.shape[0])
            ft_batch_idx = ft_batch_idx[:min_n]
            ft_data      = ft_data[:min_n]

        # ── 将 FTInfer 多尺度预测展平为 [bs, N_ft, ft_length] ─────────────────
        # FTInfer 输出: [bs, na, H, W, ft_length]
        # 展平顺序: 对每个位置 (h, w) 先遍历 na，与 fg_mask 扩展顺序一致
        ft_preds_list = []
        for ft_feat in fourier_feats:
            if ft_feat is None:
                continue
            bs, na, h, w, ft_len = ft_feat.shape
            # [bs, na, H, W, ft_len] -> [bs, H, W, na, ft_len] -> [bs, H*W*na, ft_len]
            ft_preds_list.append(
                ft_feat.permute(0, 2, 3, 1, 4).reshape(bs, h * w * na, ft_len)
            )

        if not ft_preds_list:
            return xy_loss, coef_loss

        all_ft_preds = torch.cat(ft_preds_list, dim=1)  # [bs, N_ft, ft_len]

        na = ft_model.na  # = 1（anchor-free v5）
        # ── 将 Detect 的 fg_mask / gt_idx 扩展 na 倍以对齐 FTInfer ─────────────
        # fg_mask: [bs, N_det=8400] -> [bs, N_det, na] -> [bs, N_ft]
        # na=1 时 N_ft = N_det，expand 等价于 no-op
        fg_mask_ft  = fg_mask.unsqueeze(2).expand(-1, -1, na).reshape(batch_size, -1)
        gt_idx_ft   = target_gt_idx.unsqueeze(2).expand(-1, -1, na).reshape(batch_size, -1)

        # ── 预计算 gain_ft（完全参照 yolov5-ft build_targets_whole 的方式）─────────
        # 原版: gain_ft[0:2] = [W, H]; gain_ft[2:] = [W,W,H,H,...] per level
        # 从特征图形状直接读取 W/H，不依赖 stride_tensor（make_anchors 返回的
        # stride_tensor 是 [N_det, 1]，用布尔索引后保留尾维会引发 3D 广播 bug）
        # 对方形图像 W=H=grid_size，所以所有分量 gain 相同，用标量即可
        ft_length_val  = fourier_feats[0].shape[-1]  # ft_length = 2 + 4*ft_coef

        # 为每个 FT 预测位置预构建 gain 向量 [N_ft, ft_length]
        # 仅对系数维 [2:] 放大（xy 维保持归一化，anchor-free 与原版 anchor 空间不同）
        gain_ft_list = []
        for ft_feat in fourier_feats:
            if ft_feat is None:
                continue
            _, na_i, h_i, w_i, _ = ft_feat.shape   # pF[i].shape 对应 [bs, na, H, W, ft_len]
            # 原版: gain_ft[2:] = [W,W,H,H,...]; 方形图像 W=H=grid_size 时等价于全部乘 grid_size
            g = torch.ones(ft_length_val, device=device)
            g[2:] = float(w_i)  # 系数维 × grid_size（W = img_size / stride）
            gain_ft_list.append(g.unsqueeze(0).expand(h_i * w_i * na_i, -1))  # [H*W*na, ft_len]

        gain_ft_per_pos = torch.cat(gain_ft_list, dim=0)  # [N_ft, ft_length]

        # N_det = stride_tensor 行数（仅用于截断 pos_mask，不做值索引）
        N_det = stride_tensor.shape[0]

        # ── 逐图向量化匹配 ────────────────────────────────────────────────────
        all_pred_list   = []
        all_target_list = []

        for b in range(batch_size):
            pos_mask = fg_mask_ft[b]          # [N_ft] bool
            if pos_mask.sum() == 0:
                continue

            img_mask = (ft_batch_idx == b)    # [total_ft_objs] bool
            if img_mask.sum() == 0:
                continue

            ft_gt_b  = ft_data[img_mask]      # [n_gt_b, ft_length]
            pos_pred = all_ft_preds[b][pos_mask]   # [num_pos, ft_length]
            pos_idx  = gt_idx_ft[b][pos_mask]      # [num_pos]  (局部 GT 索引)

            # 过滤越界索引（PAD 填充的 GT）
            valid    = pos_idx < ft_gt_b.shape[0]
            if valid.sum() == 0:
                continue

            pos_pred = pos_pred[valid]
            pos_idx  = pos_idx[valid]
            pos_gt   = ft_gt_b[pos_idx].clone()   # [M, ft_length]

            # ── gain_ft 放大（对齐 yolov5-ft: t_ft = ft_targets * gain_ft）──────
            # 从预构建的 per-position gain 向量中取出正样本的 gain
            pos_gain = gain_ft_per_pos[pos_mask[:N_det]][valid]  # [M, ft_length]
            # xy 维 gain 设为 1（anchor-free 预测空间已归一化，不需要转 grid 坐标）
            pos_gain[:, :2] = 1.0
            pos_gt = pos_gt * pos_gain   # [M, ft_length] 逐元素放大

            all_pred_list.append(pos_pred)
            all_target_list.append(pos_gt)

        if not all_pred_list:
            return xy_loss, coef_loss

        matched_pred   = torch.cat(all_pred_list,   dim=0)  # [M, ft_length]
        matched_target = torch.cat(all_target_list, dim=0)  # [M, ft_length]

        # ── XY 损失（参照 v5-ft: ft_xy_pi = 0.5 + pred_xy）───────────────────
        xy_loss = self.fourier_xy_loss(0.5 + matched_pred[:, :2], matched_target[:, :2])

        # ── 系数损失（带 loop_loss 旋转不变性 + cm 归一化）────────────────────
        coef_pred   = matched_pred[:, 2:]    # [M, 4*ft_coef]
        coef_target = matched_target[:, 2:]  # [M, 4*ft_coef]

        cm = self.cm
        if cm is not None:
            cm = cm.to(device)
            # 对齐 cm 长度与实际 ft_coef
            term = coef_pred.shape[1] // 4
            if cm.shape[0] != term:
                cm = cm[:term] if cm.shape[0] > term else \
                     torch.cat([cm, cm[-1].expand(term - cm.shape[0])])

        if self.n_loop > 0:
            # loop_loss 接受完整 ft_length 格式（含 a0,c0），返回最优旋转后的 GT
            coef_target_opt = loop_loss(
                self.n_loop, matched_target, matched_pred, cm, self.ec
            )[:, 2:]  # 取系数部分
        else:
            coef_target_opt = coef_target

        # cm 分段加权 SmoothL1（与 v5-ft ftloss_coef_cm 等价）
        if cm is not None:
            loss_sum = torch.tensor(0.0, device=device)
            for k in range(term):
                s = 4 * k
                loss_sum += self.fourier_coef_loss(
                    coef_pred[:, s:s+4],
                    coef_target_opt[:, s:s+4] / (self.ec + cm[k])
                )
            coef_loss = loss_sum / term
        else:
            coef_loss = self.fourier_coef_loss(coef_pred, coef_target_opt)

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
        
        # 获取FTInfer的anchor信息（初始化时已缓存在 self.ft_model）
        ft_model = getattr(self, 'ft_model', None)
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
                
                # 梯度停止已在 FTInfer.forward() 输入端正确处理，此处不再 detach
                # Reshape: [bs, na, H, W, ft_length] -> [bs, na*H*W, ft_length]
                ft_pred_hw = ft_pred.reshape(bs, na*h*w, ft_len)
                all_ft_preds.append(ft_pred_hw)
                
            elif ft_pred.dim() == 4:
                # 旧格式(na=1): [bs, ft_length, H, W] (向后兼容)
                bs, ft_len, h, w = ft_pred.shape
                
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
            
            # 🌲 MSDNet风格路由截断：基于GT傅里叶系数高频能量占比（不依赖类别标签）
            if self.tree_router is not None:
                # Oracle路由：用GT系数计算高频能量占比，超阈值=复杂边界
                is_complex = self.tree_router.compute_gt_complexity(matched_ft_targets)  # [M] bool
                ft_coefs_per_obj = self.tree_router.get_ft_coef(is_complex)              # [M] long
                matched_ft_targets = self.tree_router.truncate_targets(matched_ft_targets, ft_coefs_per_obj)
                matched_ft_preds   = self.tree_router.truncate_preds(matched_ft_preds,   ft_coefs_per_obj)
                if not hasattr(self, '_tree_route_printed'):
                    print(f"\n🌲 [BoundaryComplexityRouter] 对 {matched_ft_preds.shape[0]} 个正样本路由:")
                    self.tree_router.print_batch_stats(is_complex, prefix="")
                    self._tree_route_printed = True
            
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

