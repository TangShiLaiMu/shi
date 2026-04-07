# 🔧 傅里叶系数归一化修复

## 问题诊断

### 现象
```
fourier_targets non-zero: 0        ❌ 所有目标都是0
fourier_xy_loss: 40.062710         📈 损失爆炸
fourier_coef_loss: nan             ❌ NaN
```

### 根本原因
**`ft_coeffs`在数据增强后从未重新归一化**

```python
# ❌ 错误流程:
1. 加载.ft文件 → ft_coeffs归一化 [0, 1]
2. Mosaic._update_labels → 反归一化到像素坐标 [0, 640]
3. RandomPerspective.apply_ft_coeffs → 仍然是像素坐标 [0, 640]
4. 传给模型 → 像素坐标 vs 归一化预测 [0, 1]
   💥 损失爆炸！
```

---

## 🔧 修复方案

### 1. 在`RandomPerspective.__call__`末尾添加归一化

```python
# ultralytics/data/augment.py:1491-1502
# 🔧 归一化ft_coeffs回[0, 1]（从像素坐标 → 归一化坐标）
if len(labels["ft_coeffs"]) > 0:
    h, w = img.shape[:2]
    labels["ft_coeffs"][:, 0] /= w  # a0: x中心归一化
    labels["ft_coeffs"][:, 1] /= h  # c0: y中心归一化
    
    # 系数部分归一化
    if labels["ft_coeffs"].shape[1] > 2:
        n_coef = (labels["ft_coeffs"].shape[1] - 2) // 4
        scale_pattern = np.array([1/w, 1/w, 1/h, 1/h])
        scale_array = np.tile(scale_pattern, n_coef)
        labels["ft_coeffs"][:, 2:] *= scale_array
```

### 2. 添加调试信息

```python
# Mosaic._update_labels: 反归一化调试
# RandomPerspective.apply_ft_coeffs: 变换调试  
# RandomPerspective.__call__: 归一化调试
```

---

## ✅ 正确流程

```
1. 加载.ft → 归一化 [0, 1]
             ↓
2. Mosaic → 反归一化到像素 [0, 640]
             ↓
3. apply_ft_coeffs(M) → 仿射变换（像素）
             ↓
4. 归一化回[0, 1] ✅ ← 新增！
             ↓
5. 传给模型 → 归一化 [0, 1] 
             ↓
6. 损失计算 → ✅ 正常
```

---

## 🚀 下一步

1. **停止当前训练** (使用旧权重)
2. **重新开始训练** (使用新归一化逻辑)
3. **观察调试输出**:
   - `fourier_targets non-zero` 应该 > 0
   - `ft_xy_loss` 应该在 0.1-1.0 范围
   - `ft_coef_loss` 应该在 0.01-0.1 范围

### 预期结果
- ✅ `fourier_targets` 非零
- ✅ 损失正常范围
- ✅ mAP50: 0.70-0.82+

---

## 📊 对比

| 阶段 | 归一化前 | 归一化后 |
|------|---------|---------|
| Mosaic输出 | 像素 [0, 640] | 像素 [0, 640] |
| apply_ft_coeffs | 像素 [0, 640] | 像素 [0, 640] |
| **RandomPerspective输出** | ❌ 像素 [0, 640] | ✅ 归一化 [0, 1] |
| 模型预测 | 归一化 [0, 1] | 归一化 [0, 1] |
| **损失计算** | ❌ 爆炸 | ✅ 正常 |

---

## 代码变更

### 修改文件
1. `ultralytics/data/augment.py`:
   - `RandomPerspective.__call__` (line 1491-1535)
   - `Mosaic._update_labels` (line 813-845) - 添加调试
   - `RandomPerspective.apply_ft_coeffs` (line 1366-1399) - 添加调试

### 调试输出示例
```
🔍 [Mosaic._update_labels] 反归一化前:
   ft_coeffs范围: [0.0010, 0.9990]
   非零: 180/180

   反归一化后范围: [0.64, 639.36]
   非零: 180/180

🔍 [apply_ft_coeffs]:
   输入范围: [0.64, 639.36]
   输入非零: 180/180
   输出范围: [1.23, 638.77]
   输出非零: 180/180

🔍 [RandomPerspective] 归一化前:
   ft_coeffs范围: [1.23, 638.77]
   图像尺寸: 640x640
   过滤: 10 → 10
   归一化后范围: [0.0019, 0.9981]
   非零元素: 180/180
```




