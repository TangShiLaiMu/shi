"""
🎯 Fourier Recall Boost 实现方案

修改ultralytics/utils/end_to_end_fourier_loss_improved.py
让Fourier head只关注困难样本，提升Recall
"""

# ========== 修改1: 在 __call__ 方法中传递 pred_scores ==========
# 位置：line 318-323

# 修改前：
"""
if has_fourier and 'fourier_targets' in batch and fg_mask.sum() > 0:
    fourier_xy_loss, fourier_coef_loss = self._compute_fourier_loss_unified(
        fourier_feats, batch['fourier_targets'], batch, 
        fg_mask, target_gt_idx, anchor_points, stride_tensor, batch_size
    )
"""

# 修改后：
"""
if has_fourier and 'fourier_targets' in batch and fg_mask.sum() > 0:
    # 🎯 传递pred_scores用于hard sample mining
    fourier_xy_loss, fourier_coef_loss = self._compute_fourier_loss_unified(
        fourier_feats, batch['fourier_targets'], batch, 
        fg_mask, target_gt_idx, anchor_points, stride_tensor, batch_size,
        pred_scores=pred_scores  # 🔧 新增：传递分类分数
    )
"""


# ========== 修改2: 修改 _compute_fourier_loss_unified 函数签名 ==========
# 位置：找到 _compute_fourier_loss_unified 的定义

# 修改前：
"""
def _compute_fourier_loss_unified(self, fourier_preds, fourier_targets, batch, 
                                   fg_mask, target_gt_idx, anchor_points, stride_tensor, batch_size):
"""

# 修改后：
"""
def _compute_fourier_loss_unified(self, fourier_preds, fourier_targets, batch, 
                                   fg_mask, target_gt_idx, anchor_points, stride_tensor, batch_size,
                                   pred_scores=None):  # 🔧 新增参数
"""


# ========== 修改3: 在 _compute_fourier_loss_unified 中实现Hard Sample Mining ==========
# 位置：在提取ft_pred_valid和ft_target_valid之后（约line 1127-1129）

# 找到这段代码：
"""
ft_pred_valid = ft_pred_fg[valid_mask]
ft_target_valid = ft_target_fg[valid_mask]
gt_indices_valid = gt_indices[valid_mask]
"""

# 在它之后添加：
"""
# 🎯 ========== Hard Sample Mining: 只对困难样本施加Fourier loss ==========
if pred_scores is not None:
    # 1. 提取前景样本的分类分数（最大类别概率）
    # pred_scores: [bs, N, nc] → 提取前景 → [M, nc] → 取最大值 → [M]
    pred_scores_fg = pred_scores.sigmoid()  # [bs, N, nc]
    pred_scores_fg = pred_scores_fg[fg_mask]  # [M, nc] M=前景总数
    
    if valid_mask is not None:
        pred_scores_valid = pred_scores_fg[valid_mask]  # [M', nc] M'=有效前景数
    else:
        pred_scores_valid = pred_scores_fg
    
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

# 继续原有的Fourier loss计算...
"""


# ========== 修改4: 添加可配置参数（可选） ==========
# 位置：在 __init__ 方法中

# 添加到 __init__ 中（找到 self.ft_xy_weight 附近）:
"""
# 🎯 Hard Sample Mining 参数
self.use_hard_sample_mining = True  # 是否启用困难样本挖掘
self.hard_sample_threshold = 0.6    # 困难样本阈值（可调）
self.hard_sample_mode = 'threshold'  # 模式: 'threshold' 或 'focal'
"""


# ========== 高级版本：Focal Loss权重（可选） ==========
# 如果想要更平滑的权重而不是硬阈值，可以改用focal权重

"""
# 在计算Fourier loss时，不是过滤样本，而是加权
if pred_scores is not None and self.hard_sample_mode == 'focal':
    # Focal权重：置信度越低，权重越大
    gamma = 2.0  # focal参数
    focal_weights = (1 - max_scores).pow(gamma)  # [M']
    
    # 计算逐样本loss
    ft_xy_diff = (ft_pred_valid[:, :2] - ft_target_valid[:, :2]).pow(2).mean(dim=1)  # [M']
    ft_coef_diff = (ft_pred_valid[:, 2:] - ft_target_valid[:, 2:]).pow(2).mean(dim=1)  # [M']
    
    # 应用focal权重
    xy_loss = (ft_xy_diff * focal_weights).mean()
    coef_loss = (ft_coef_diff * focal_weights).mean()
    
    print(f"   📊 Focal权重范围: [{focal_weights.min():.3f}, {focal_weights.max():.3f}]")
    print(f"   📊 Focal权重均值: {focal_weights.mean():.3f}")
else:
    # 原有的MSE loss计算（对hard samples）
    ...
"""


# ========== 完整修改总结 ==========
"""
修改点：
1. __call__ 中传递 pred_scores
2. _compute_fourier_loss_unified 添加 pred_scores 参数
3. 在 ft_pred_valid 提取后，添加hard sample mining逻辑
4. 可选：在 __init__ 中添加可配置参数

预期效果：
- Fourier loss只施加在低置信度样本（困难样本）
- 高置信度样本不受Fourier影响，保持precision
- 困难样本得到Fourier轮廓信息辅助，提升recall
- mAP50 预期提升 2-4%
"""


# ========== 快速实施步骤 ==========
"""
步骤1: 备份文件
cp ultralytics/utils/end_to_end_fourier_loss_improved.py ultralytics/utils/end_to_end_fourier_loss_improved.py.backup

步骤2: 应用修改1-3（核心功能）

步骤3: 清除缓存
find . -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
find . -type f -name '*.pyc' -delete 2>/dev/null || true

步骤4: 测试训练
python train_yolov8n_fourier_NORMALIZED.py

步骤5: 观察日志
- 查看 "Hard Sample Mining" 的打印
- 确认困难样本占比（预期20-40%）
- 观察Fourier loss是否只施加在困难样本上
"""



