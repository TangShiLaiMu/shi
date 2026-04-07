# 代码时间线分析报告

## 关键发现：**权重配置错误 + Hard Mining 导致精度下降**

---

## 时间线

| 时间 | 事件 | 权重配置 | Hard Mining | 状态 |
|------|------|---------|------------|------|
| **1月24日 17:38** | 最后正常版本 | `ft_coef=0.01, ft_xy=0.25` | ❌ 无 | ✅ 正常 |
| **1月25日 全天** | 未修改损失函数 | （沿用1月24日） | ❌ 无 | ✅ 正常 |
| **1月25日 20:57** | results28 训练完成 | `ft_coef=0.01, ft_xy=0.25` | ❌ 无 | ✅ **正常** |
| **1月26日 15:37** | 引入 Hard Mining | `ft_coef=0.01, ft_xy=0.25` | ⚠️ 有（错误实现） | ❌ **开始变差** |
| **1月26日 后续** | 多次修改后移除 Hard Mining | （未知） | ✅ 已移除 | ❓ 待确认 |
| **当前版本** | 使用 results29 配置 | `ft_coef=1.0, ft_xy=25.0` | ❌ 无 | ❌ **权重过大** |

---

## 核心问题

### 问题 1：Hard Sample Mining 错误实现（1月26日引入，已移除）

```python
# 错误逻辑（1月26日 15:37版本）
hard_threshold = 0.6
hard_mask = max_scores < hard_threshold

if hard_samples > 0:
    ft_pred_valid = ft_pred_valid[hard_mask]  # 只用困难样本
else:
    return torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)
    # ⚠️ 高置信度时直接返回0，Fourier停止学习！
```

**后果**：训练后期置信度高 → 无困难样本 → Fourier Loss = 0 → 检测失去辅助。

### 问题 2：当前权重配置错误（主要问题）

| 配置 | results28（正常） | 当前代码 | 倍数差异 |
|------|------------------|---------|---------|
| `ft_coef_weight` | 0.01 | 1.0 | **100倍** |
| `ft_xy_weight` | 0.25 | 25.0 | **100倍** |

**后果**：傅里叶损失权重过大，压制检测头的梯度，导致精度/回归变差（见之前分析）。

---

## 文件哈希对比

```
1月24日版本（正常）：  1B7EF1F6E3334CCF254EDFD124068DA6
当前版本：            860617EF5BFB78F95645490B510BC212
```

**结论**：两版本不同，当前版本不是正常版本。

---

## 1月25日修改的其他文件

| 文件 | 修改次数 | 影响 |
|------|---------|------|
| `augment.py` | 30次 | 数据增强，影响不大 |
| `dataset.py` | 5次 | 数据集处理，影响不大 |
| `Filter.py` | 8次 | FTInfer 模块，可能有影响 |
| `end_to_end_fourier_loss_improved.py` | **0次** | **未修改** |

---

## 立即修复方案

### 方案 A：恢复 1 月 24 日正常配置（推荐）

修改当前文件第 112-113 行：

```python
# 当前（错误）
ft_coef_weight=1.0,   # 🔧 results29配置：高权重，全部辅助
ft_xy_weight=25.0,    # 🔧 results29配置：Fourier占比16.6%

# 改为（正确）
ft_coef_weight=0.01,   # YOLOv5-FT默认值 (hyp.scratch-ft.yaml)
ft_xy_weight=0.25,     # YOLOv5-FT默认值 (hyp.scratch-ft.yaml)
```

### 方案 B：直接复制 1 月 24 日版本

```bash
cp ".history/ultralytics/utils/end_to_end_fourier_loss_improved_20260124173855.py" \
   "ultralytics/utils/end_to_end_fourier_loss_improved.py"
```

### 方案 C：同时检查 tasks.py 配置

确保 `tasks.py` 中传入损失函数的权重也是 0.01/0.25：

```python
# ultralytics/nn/tasks.py 约 698-705 行
ft_xy_weight = getattr(ftinfer_head, 'ft_xy_weight', 0.25)  # 应为 0.25
ft_coef_weight = getattr(ftinfer_head, 'ft_coef_weight', 0.01)  # 应为 0.01
```

---

## 验证步骤

1. **修改权重后重新训练**
   ```bash
   yolo train data=your_data.yaml model=your_model.yaml epochs=100
   ```

2. **监控 Fourier Loss**
   - 确保 `fourier_xy_loss` 和 `fourier_coef_loss` 不为 0
   - Fourier / Detection ratio 应在 1-5% 左右

3. **对比结果**
   - 应恢复到 results28 的水平
   - mAP50 应达到 0.4+ （results28 最高 0.612）

---

## 总结

**根本原因**：
1. 当前代码使用了错误的权重配置（100倍过大）
2. 1月26日曾引入错误的 Hard Mining（已移除，但模型可能已学坏）

**解决方案**：
1. 立即恢复 0.01/0.25 的正常权重
2. 用正确配置重新训练
3. 丢弃 1月26日后训练的模型

**预期效果**：
- 恢复到 results28 的精度水平
- Fourier 正常辅助检测，不会主导梯度
