# 🌟 Fourier功率谱密度（PSD）辅助检测

## 核心思路

### 物理意义
```
Fourier系数: [a0, c0, a1, b1, c1, d1, a2, b2, c2, d2, ...]
                ↓
重建轮廓: x(t) = a0 + Σ(an*cos(nt) + bn*sin(nt))
         y(t) = c0 + Σ(cn*cos(nt) + dn*sin(nt))
                ↓
功率谱密度: PSD[k] = sqrt(ak² + bk² + ck² + dk²)
                ↓
频率特征:
  - 低频能量占比 = Σ(PSD[1:3]) / Σ(PSD)
  - 高频能量占比 = Σ(PSD[4:]) / Σ(PSD)
  - 频谱熵 = -Σ(p*log(p)), p = PSD/Σ(PSD)
```

### 类别特征
```
规整物体（helmet, vest）:
  PSD分布: [0.8, 0.15, 0.03, 0.01, 0.01]
  低频占比: 95%
  频谱熵: 0.5

复杂物体（person, gloves）:
  PSD分布: [0.4, 0.25, 0.15, 0.10, 0.10]
  低频占比: 65%
  频谱熵: 1.5
```

---

## 🎯 实现方案

### 方案1: **频谱一致性Loss** ⭐⭐⭐⭐⭐ (推荐)

在训练时添加频谱一致性约束：

```python
# 核心思想：
# 1. 对每个类别，统计GT Fourier的典型PSD分布
# 2. 训练时，预测的Fourier系数的PSD应该接近该类别的典型分布
# 3. 这样可以：
#    - 约束网络学习物理上合理的轮廓
#    - 帮助困难样本（PSD异常的样本）
#    - 提升Recall（因为频谱特征提供额外线索）

class FourierPSDLoss:
    def __init__(self, num_classes=5, ft_coef=4):
        self.num_classes = num_classes
        self.ft_coef = ft_coef
        
        # 预计算每个类别的典型PSD分布（从训练集统计）
        self.class_psd_mean = torch.zeros(num_classes, ft_coef)  # [nc, ft_coef]
        self.class_psd_std = torch.ones(num_classes, ft_coef)
        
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
        coeffs = coeffs.reshape(-1, self.ft_coef, 4)  # [N, ft_coef, 4]
        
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
    
    def __call__(self, ft_pred, ft_target, cls_ids):
        """
        计算频谱一致性损失
        
        Args:
            ft_pred: [N, 2+4*ft_coef] 预测的Fourier系数
            ft_target: [N, 2+4*ft_coef] GT Fourier系数
            cls_ids: [N] 类别ID
        
        Returns:
            psd_loss: 频谱一致性损失
            spectral_features: dict，包含频谱特征（用于分析）
        """
        device = ft_pred.device
        
        # 1. 计算预测和GT的PSD
        psd_pred = self.compute_psd(ft_pred)  # [N, ft_coef]
        psd_target = self.compute_psd(ft_target)  # [N, ft_coef]
        
        # 2. PSD一致性loss（预测的PSD应该接近GT的PSD）
        psd_consistency_loss = F.mse_loss(psd_pred, psd_target)
        
        # 3. 类别PSD一致性loss（预测的PSD应该符合该类别的典型分布）
        # 如果已经统计了类别PSD分布
        if self.class_psd_mean.sum() > 0:
            class_psd_loss = 0.0
            for i in range(len(cls_ids)):
                cls_id = cls_ids[i].long()
                expected_psd = self.class_psd_mean[cls_id].to(device)
                psd_std = self.class_psd_std[cls_id].to(device)
                
                # Z-score loss
                z_score = (psd_pred[i] - expected_psd) / (psd_std + 1e-6)
                class_psd_loss += (z_score ** 2).mean()
            
            class_psd_loss /= len(cls_ids)
        else:
            class_psd_loss = 0.0
        
        # 4. 频谱熵约束（防止过拟合）
        entropy_pred = self.compute_spectral_entropy(psd_pred)
        entropy_target = self.compute_spectral_entropy(psd_target)
        entropy_loss = F.mse_loss(entropy_pred, entropy_target)
        
        # 5. 频率比约束
        low_pred, high_pred = self.compute_frequency_ratio(psd_pred)
        low_target, high_target = self.compute_frequency_ratio(psd_target)
        freq_ratio_loss = F.mse_loss(low_pred, low_target) + F.mse_loss(high_pred, high_target)
        
        # 总PSD loss
        psd_loss = (
            1.0 * psd_consistency_loss +
            0.5 * class_psd_loss +
            0.3 * entropy_loss +
            0.2 * freq_ratio_loss
        )
        
        # 返回特征用于分析
        spectral_features = {
            'psd_pred': psd_pred.detach(),
            'psd_target': psd_target.detach(),
            'entropy_pred': entropy_pred.detach(),
            'entropy_target': entropy_target.detach(),
            'low_freq_ratio_pred': low_pred.detach(),
            'high_freq_ratio_pred': high_pred.detach(),
        }
        
        return psd_loss, spectral_features
```

---

### 方案2: **频谱引导的困难样本挖掘** ⭐⭐⭐⭐

结合Hard Sample Mining，用频谱异常度定义困难样本：

```python
# 在 _compute_fourier_loss_unified 中

# 计算PSD
psd_pred = compute_psd(ft_pred_valid)  # [M', ft_coef]
psd_target = compute_psd(ft_target_valid)  # [M', ft_coef]

# 计算频谱异常度（预测PSD与GT PSD的差异）
psd_diff = torch.norm(psd_pred - psd_target, dim=1)  # [M']

# 结合置信度和频谱异常度定义困难样本
max_scores = pred_scores.sigmoid()[fg_mask][valid_mask].max(dim=1)[0]
spectral_anomaly = psd_diff / (psd_diff.mean() + 1e-6)  # 归一化

# 困难样本：低置信度 OR 高频谱异常
hard_mask = (max_scores < 0.6) | (spectral_anomaly > 2.0)

# 对困难样本施加更高权重的Fourier loss
hard_weights = torch.ones_like(max_scores)
hard_weights[hard_mask] = 2.0  # 困难样本权重x2

# 加权loss
ft_xy_diff = (ft_pred_valid[:, :2] - ft_target_valid[:, :2]).pow(2).mean(dim=1)
ft_coef_diff = (ft_pred_valid[:, 2:] - ft_target_valid[:, 2:]).pow(2).mean(dim=1)

xy_loss = (ft_xy_diff * hard_weights).mean()
coef_loss = (ft_coef_diff * hard_weights).mean()
```

---

### 方案3: **推理时频谱置信度调整** ⭐⭐⭐

在推理时，用频谱特征调整置信度：

```python
# 在 postprocess 中

for i, det in enumerate(detections):
    if len(det) == 0:
        continue
    
    boxes = det[:, :4]
    scores = det[:, 4]
    classes = det[:, 5]
    
    # 提取Fourier预测
    ft_preds = extract_fourier_at_boxes(fourier_outputs[i], boxes)
    
    # 计算PSD
    psd = compute_psd(ft_preds)  # [N, ft_coef]
    
    # 计算频谱特征
    low_freq_ratio, high_freq_ratio = compute_frequency_ratio(psd)
    spectral_entropy = compute_spectral_entropy(psd)
    
    # 根据类别调整置信度
    for j in range(len(det)):
        cls = int(classes[j])
        
        # 不同类别的频谱特征期望
        if cls in [0, 1]:  # helmet, vest（规整物体）
            # 期望低频主导
            expected_low_freq = 0.8
            freq_confidence = 1.0 - abs(low_freq_ratio[j] - expected_low_freq)
        else:  # 复杂物体
            # 期望高频占比高
            expected_high_freq = 0.4
            freq_confidence = 1.0 - abs(high_freq_ratio[j] - expected_high_freq)
        
        # 调整置信度
        scores[j] = scores[j] * (0.7 + 0.3 * freq_confidence)
    
    # 重新NMS
    keep = nms(boxes, scores, iou_threshold=0.5)
    detections[i] = det[keep]
```

---

## 📊 方案对比

| 方案 | 训练影响 | 推理影响 | Recall提升 | 实现难度 |
|------|---------|---------|-----------|---------|
| 频谱一致性Loss | ✅ 是 | ❌ 否 | ++++ | ⭐⭐⭐ |
| 频谱引导挖掘 | ✅ 是 | ❌ 否 | +++++ | ⭐⭐⭐⭐ |
| 推理时调整 | ❌ 否 | ✅ 是 | +++ | ⭐⭐ |

---

## 🚀 推荐实施顺序

### 第1步: 统计类别PSD分布（准备工作）
在训练前，统计每个类别的典型频谱：

```python
# compute_class_psd_statistics.py
```

### 第2步: 集成频谱一致性Loss（训练时）
修改 `end_to_end_fourier_loss_improved.py`

### 第3步: 叠加频谱引导挖掘（进阶）
结合Hard Sample Mining + 频谱异常度

---

**你想先实现哪个方案？我倾向于先实现方案1（频谱一致性Loss），因为它最简单且效果好！** 🌟



