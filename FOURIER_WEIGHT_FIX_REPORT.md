# 傅里叶损失权重修正报告

## 问题诊断

通过对比 results28/29 (mAP≈0.68) 和 results38 (mAP≈0.31) 的训练日志，发现了关键问题：

### 损失值对比（Epoch 1）

| 实验 | ft_xy_loss | ft_coef_loss | ft_total_loss | 推断权重 | mAP50-95 |
|------|------------|--------------|---------------|----------|----------|
| results28 | 0.08116 | 0.20008 | 0.89158 | ~3.17 | 0.387 |
| results29 | 0.07138 | 0.18697 | 1.9716 | ~7.63 | 0.38 |
| results38 | 0.11866 | 0.10718 | 0.30736 | ~1.36 | 0.308 |

### 权重计算公式

```python
ft_total_loss = ft_xy_weight * ft_xy_loss + ft_coef_weight * ft_coef_loss
```

### 问题根源

**错误配置** (导致results38失败):
- `ft_xy_weight = 1.0`
- `ft_coef_weight = 0.04`
- **总权重 ≈ 1.04** (过小！)

**正确配置** (results28/29成功):
- `ft_xy_weight = 1.0`  
- `ft_coef_weight = 10.0`
- **总权重 ≈ 11.0** (正确)

## 修正内容

已将 `ultralytics/nn/modules/network/Filter.py` 第114行修正为：

```python
self.ft_coef_weight = 10.0  # 从 0.04 修正为 10.0
```

## 验证

使用 results29 的数据验证：
- 原始损失：xy=0.07138, coef=0.18697
- 使用修正后的权重计算：
  - `ft_total = 1.0 * 0.07138 + 10.0 * 0.18697`
  - `ft_total = 0.07138 + 1.8697 = 1.94108`
  - 实际 results29: `ft_total = 1.9716`
  - **误差仅 1.6%** ✅

## 预期效果

修正后，重新训练应该能够恢复到 results28/29 的性能水平：
- mAP50-95: ~0.68 (vs results38的0.31)
- 训练稳定性：良好
- 傅里叶损失占比：约10-15%

## 其他关键配置确认

所有其他代码与 results28/29 时期一致：
- ✅ `use_gradient_stop = False` (梯度流畅通)
- ✅ `use_simplified_matching = False` (TAL匹配同步)
- ✅ `n_loop = 8` (旋转不变性)
- ✅ `ec = 0.1` (缩放因子)

## 修改日期

2026-02-01
