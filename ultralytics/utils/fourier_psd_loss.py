"""
Fourier功率谱密度（PSD）Loss

用途：
1. 约束Fourier系数的频谱分布符合物理意义
2. 利用类别的典型频谱特征辅助训练
3. 提升对困难样本（频谱异常）的检测能力（Recall）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path


class FourierPSDLoss(nn.Module):
    """
    Fourier功率谱密度Loss
    
    核心思想：
    - 规整物体（矩形、圆形）→ 低频主导（80%+）
    - 复杂物体（人、动物）→ 高频显著（40%+）
    - 通过频谱一致性约束，帮助网络学习物理上合理的轮廓
    """
    
    def __init__(self, ft_coef=4, num_classes=5, 
                 use_class_prior=True,
                 psd_weight=0.5,
                 entropy_weight=0.3,
                 freq_ratio_weight=0.2):
        """
        Args:
            ft_coef: Fourier系数阶数
            num_classes: 类别数
            use_class_prior: 是否使用类别先验PSD分布
            psd_weight: PSD一致性loss权重
            entropy_weight: 频谱熵loss权重
            freq_ratio_weight: 频率比loss权重
        """
        super().__init__()
        
        self.ft_coef = ft_coef
        self.num_classes = num_classes
        self.use_class_prior = use_class_prior
        
        # Loss权重
        self.psd_weight = psd_weight
        self.entropy_weight = entropy_weight
        self.freq_ratio_weight = freq_ratio_weight
        
        # 类别PSD先验（从统计文件加载）
        self.class_psd_mean = nn.Parameter(
            torch.zeros(num_classes, ft_coef), 
            requires_grad=False
        )
        self.class_psd_std = nn.Parameter(
            torch.ones(num_classes, ft_coef), 
            requires_grad=False
        )
        
        # 尝试加载统计量
        if use_class_prior:
            self._load_class_statistics()
    
    def _load_class_statistics(self):
        """加载类别PSD统计量"""
        stat_file = Path('class_psd_statistics.pth')
        
        if stat_file.exists():
            try:
                stats = torch.load(stat_file)
                self.class_psd_mean.data = stats['class_psd_mean']
                self.class_psd_std.data = stats['class_psd_std']
                print(f"✅ [PSD Loss] 加载类别统计量: {stat_file}")
                print(f"   - 类别数: {stats['num_classes']}")
                print(f"   - Fourier阶数: {stats['ft_coef']}")
            except Exception as e:
                print(f"⚠️  [PSD Loss] 加载统计量失败: {e}")
                print(f"   - 将不使用类别先验")
                self.use_class_prior = False
        else:
            print(f"⚠️  [PSD Loss] 统计文件不存在: {stat_file}")
            print(f"   - 请先运行: python compute_class_psd_statistics.py")
            self.use_class_prior = False
    
    def compute_psd(self, ft_coeffs):
        """
        计算功率谱密度
        
        Args:
            ft_coeffs: [N, 2+4*ft_coef] 格式 [a0, c0, a1,b1,c1,d1, ...]
        
        Returns:
            psd: [N, ft_coef] 每个频率分量的功率
        """
        # 提取系数（跳过中心点a0, c0）
        coeffs = ft_coeffs[:, 2:]  # [N, 4*ft_coef]
        
        # 重塑为 [N, ft_coef, 4] (每个频率有4个系数: a,b,c,d)
        N = coeffs.shape[0]
        coeffs = coeffs.reshape(N, self.ft_coef, 4)  # [N, ft_coef, 4]
        
        # 计算功率: PSD[k] = sqrt(ak² + bk² + ck² + dk²)
        psd = torch.sqrt((coeffs ** 2).sum(dim=2) + 1e-8)  # [N, ft_coef]
        
        return psd
    
    def compute_spectral_entropy(self, psd):
        """
        计算频谱熵
        
        Args:
            psd: [N, ft_coef]
        
        Returns:
            entropy: [N] 每个样本的频谱熵
        """
        # 归一化为概率分布
        psd_norm = psd / (psd.sum(dim=1, keepdim=True) + 1e-8)  # [N, ft_coef]
        
        # 计算熵: H = -Σ(p*log(p))
        entropy = -(psd_norm * torch.log(psd_norm + 1e-8)).sum(dim=1)  # [N]
        
        return entropy
    
    def compute_frequency_ratio(self, psd):
        """
        计算低频/高频能量占比
        
        Args:
            psd: [N, ft_coef]
        
        Returns:
            low_freq_ratio: [N] 低频（1-2阶）能量占比
            high_freq_ratio: [N] 高频（3-ft_coef阶）能量占比
        """
        total_energy = psd.sum(dim=1, keepdim=True) + 1e-8  # [N, 1]
        
        # 低频：1-2阶
        low_freq_energy = psd[:, :2].sum(dim=1, keepdim=True)  # [N, 1]
        low_freq_ratio = (low_freq_energy / total_energy).squeeze(1)  # [N]
        
        # 高频：3阶以上
        if self.ft_coef > 2:
            high_freq_energy = psd[:, 2:].sum(dim=1, keepdim=True)  # [N, 1]
            high_freq_ratio = (high_freq_energy / total_energy).squeeze(1)  # [N]
        else:
            high_freq_ratio = torch.zeros_like(low_freq_ratio)
        
        return low_freq_ratio, high_freq_ratio
    
    def forward(self, ft_pred, ft_target, cls_ids=None):
        """
        计算频谱一致性损失
        
        Args:
            ft_pred: [N, 2+4*ft_coef] 预测的Fourier系数
            ft_target: [N, 2+4*ft_coef] GT Fourier系数
            cls_ids: [N] 类别ID（可选，用于类别先验）
        
        Returns:
            psd_loss: 频谱一致性损失（标量）
            spectral_features: dict，包含频谱特征（用于分析）
        """
        device = ft_pred.device
        N = ft_pred.shape[0]
        
        if N == 0:
            return torch.tensor(0.0, device=device), {}
        
        # 1. 计算预测和GT的PSD
        psd_pred = self.compute_psd(ft_pred)  # [N, ft_coef]
        psd_target = self.compute_psd(ft_target)  # [N, ft_coef]
        
        # 2. PSD一致性loss（预测的PSD应该接近GT的PSD）
        psd_consistency_loss = F.mse_loss(psd_pred, psd_target)
        
        # 3. 类别PSD一致性loss（预测的PSD应该符合该类别的典型分布）
        class_psd_loss = torch.tensor(0.0, device=device)
        
        if self.use_class_prior and cls_ids is not None and self.class_psd_mean.sum() > 0:
            # 批量获取每个样本的期望PSD
            cls_ids_long = cls_ids.long().clamp(0, self.num_classes - 1)
            expected_psd = self.class_psd_mean[cls_ids_long].to(device)  # [N, ft_coef]
            psd_std = self.class_psd_std[cls_ids_long].to(device)  # [N, ft_coef]
            
            # Z-score loss（归一化的距离）
            z_score = (psd_pred - expected_psd) / (psd_std + 1e-6)
            class_psd_loss = (z_score ** 2).mean()
        
        # 4. 频谱熵约束（防止过拟合，鼓励合理的能量分布）
        entropy_pred = self.compute_spectral_entropy(psd_pred)
        entropy_target = self.compute_spectral_entropy(psd_target)
        entropy_loss = F.mse_loss(entropy_pred, entropy_target)
        
        # 5. 频率比约束（低频/高频占比）
        low_pred, high_pred = self.compute_frequency_ratio(psd_pred)
        low_target, high_target = self.compute_frequency_ratio(psd_target)
        freq_ratio_loss = F.mse_loss(low_pred, low_target) + F.mse_loss(high_pred, high_target)
        
        # 6. 总PSD loss（加权组合）
        psd_loss = (
            self.psd_weight * psd_consistency_loss +
            0.5 * class_psd_loss +  # 类别先验loss权重较小
            self.entropy_weight * entropy_loss +
            self.freq_ratio_weight * freq_ratio_loss
        )
        
        # 返回特征用于分析和调试
        spectral_features = {
            'psd_pred': psd_pred.detach(),
            'psd_target': psd_target.detach(),
            'psd_consistency_loss': psd_consistency_loss.detach(),
            'class_psd_loss': class_psd_loss.detach(),
            'entropy_pred': entropy_pred.detach(),
            'entropy_target': entropy_target.detach(),
            'entropy_loss': entropy_loss.detach(),
            'low_freq_ratio_pred': low_pred.detach(),
            'high_freq_ratio_pred': high_pred.detach(),
            'freq_ratio_loss': freq_ratio_loss.detach(),
        }
        
        return psd_loss, spectral_features


class FourierSpectralHardSampleMining:
    """
    基于频谱异常度的困难样本挖掘
    
    结合置信度和频谱异常度来识别困难样本：
    - 低置信度样本 → 困难（检测困难）
    - 高频谱异常度样本 → 困难（轮廓预测困难）
    """
    
    def __init__(self, 
                 confidence_threshold=0.6,
                 spectral_anomaly_threshold=2.0,
                 hard_sample_weight=2.0):
        """
        Args:
            confidence_threshold: 置信度阈值（低于此值为困难样本）
            spectral_anomaly_threshold: 频谱异常度阈值（高于此值为困难样本）
            hard_sample_weight: 困难样本权重倍数
        """
        self.confidence_threshold = confidence_threshold
        self.spectral_anomaly_threshold = spectral_anomaly_threshold
        self.hard_sample_weight = hard_sample_weight
        
        self.psd_computer = FourierPSDLoss()  # 复用PSD计算
    
    def identify_hard_samples(self, ft_pred, ft_target, pred_scores):
        """
        识别困难样本
        
        Args:
            ft_pred: [N, 2+4*ft_coef] 预测的Fourier系数
            ft_target: [N, 2+4*ft_coef] GT Fourier系数
            pred_scores: [N, nc] 分类分数
        
        Returns:
            hard_mask: [N] bool，True表示困难样本
            sample_weights: [N] 样本权重
            metrics: dict，调试信息
        """
        N = ft_pred.shape[0]
        device = ft_pred.device
        
        # 1. 置信度困难样本（低置信度）
        max_scores, _ = pred_scores.sigmoid().max(dim=1)  # [N]
        confidence_hard = max_scores < self.confidence_threshold
        
        # 2. 频谱异常度困难样本（PSD差异大）
        psd_pred = self.psd_computer.compute_psd(ft_pred)
        psd_target = self.psd_computer.compute_psd(ft_target)
        
        # 计算PSD差异（L2距离）
        psd_diff = torch.norm(psd_pred - psd_target, dim=1)  # [N]
        
        # 归一化为异常度分数
        psd_diff_mean = psd_diff.mean()
        spectral_anomaly = psd_diff / (psd_diff_mean + 1e-6)  # [N]
        
        spectral_hard = spectral_anomaly > self.spectral_anomaly_threshold
        
        # 3. 综合困难样本（置信度低 OR 频谱异常）
        hard_mask = confidence_hard | spectral_hard
        
        # 4. 计算样本权重
        sample_weights = torch.ones(N, device=device)
        sample_weights[hard_mask] = self.hard_sample_weight
        
        # 5. 调试信息
        metrics = {
            'total_samples': N,
            'confidence_hard': confidence_hard.sum().item(),
            'spectral_hard': spectral_hard.sum().item(),
            'total_hard': hard_mask.sum().item(),
            'hard_ratio': hard_mask.sum().item() / N,
            'confidence_range': (max_scores.min().item(), max_scores.max().item()),
            'confidence_mean': max_scores.mean().item(),
            'spectral_anomaly_mean': spectral_anomaly.mean().item(),
            'spectral_anomaly_max': spectral_anomaly.max().item(),
        }
        
        return hard_mask, sample_weights, metrics


# ========== 使用示例 ==========
if __name__ == '__main__':
    print("="*80)
    print("🧪 测试 Fourier PSD Loss")
    print("="*80)
    
    # 模拟数据
    batch_size = 16
    ft_coef = 4
    num_classes = 5
    ft_length = 2 + 4 * ft_coef  # a0, c0, + 4 coeffs per order
    
    # 随机Fourier系数
    ft_pred = torch.randn(batch_size, ft_length)
    ft_target = torch.randn(batch_size, ft_length)
    cls_ids = torch.randint(0, num_classes, (batch_size,))
    
    # 测试PSD Loss
    psd_loss_fn = FourierPSDLoss(ft_coef=ft_coef, num_classes=num_classes, use_class_prior=False)
    psd_loss, features = psd_loss_fn(ft_pred, ft_target, cls_ids)
    
    print(f"\n✅ PSD Loss: {psd_loss.item():.6f}")
    print(f"   - PSD一致性: {features['psd_consistency_loss'].item():.6f}")
    print(f"   - 熵loss: {features['entropy_loss'].item():.6f}")
    print(f"   - 频率比loss: {features['freq_ratio_loss'].item():.6f}")
    
    # 测试Hard Sample Mining
    pred_scores = torch.randn(batch_size, num_classes)
    hsm = FourierSpectralHardSampleMining()
    hard_mask, weights, metrics = hsm.identify_hard_samples(ft_pred, ft_target, pred_scores)
    
    print(f"\n✅ Hard Sample Mining:")
    print(f"   - 总样本: {metrics['total_samples']}")
    print(f"   - 困难样本: {metrics['total_hard']} ({metrics['hard_ratio']*100:.1f}%)")
    print(f"   - 置信度困难: {metrics['confidence_hard']}")
    print(f"   - 频谱困难: {metrics['spectral_hard']}")
    
    print("\n" + "="*80)
    print("✅ 测试完成！")

