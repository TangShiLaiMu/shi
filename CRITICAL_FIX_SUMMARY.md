# 🚨 CRITICAL FIX: FT_COEFFS数值爆炸问题

## 问题根源

### 1. **重复乘法导致指数爆炸**
- **旧代码**: `Mosaic._update_labels` 每次调用都将 `ft_coeffs` 乘以图像尺寸
- **Mosaic调用4次**: 4个子图 × 每次乘以640 = `原值 × 640^4 = 原值 × 1.677亿`
- **结果**: `ft_coeffs` 从 `[0, 1]` → `千万级别` → `nan`/`inf`

### 2. **归一化代码的错误假设**
```python
# 旧的Mosaic._update_labels (第830行)
ft_coeffs[:, 2:] = ft_coeffs[:, 2:] * scale_array  # ❌ 重复执行4次！
```

每个Mosaic子图都会执行一次，导致：
- 1st call: `coef × 640`
- 2nd call: `(coef × 640) × 640 = coef × 640²`
- 3rd call: `coef × 640³`
- 4th call: `coef × 640⁴ = coef × 167,772,160,000`

---

## 解决方案

### 核心原则
**`ft_coeffs` 在整个数据增强pipeline中始终保持归一化状态 `[0, 1]`，只在应用几何变换时临时转换到像素空间**

### 数据流图
```
[数据加载] → ft_coeffs ∈ [0,1]
    ↓
[Mosaic] → ft_coeffs ∈ [0,1] (不做任何变换！)
    ↓
[RandomPerspective] → 
    ① 进入: ft_coeffs ∈ [0,1]
    ② apply_ft_coeffs:
        - 反归一化 → 像素坐标
        - 应用 M 矩阵
        - 输出像素坐标
    ③ 退出前: 归一化回 [0,1]
    ↓
[loss计算] → ft_coeffs ∈ [0,1] ✅
```

---

## 代码修改

### 修改1: 删除Mosaic中的ft_coeffs变换

**文件**: `ultralytics/data/augment.py`, `Mosaic._update_labels`

**旧代码** (第813-832行):
```python
# 🔧 同步处理ft_coeffs：反归一化 + 添加padding
if "ft_coeffs" in labels and labels["ft_coeffs"] is not None and len(labels["ft_coeffs"]) > 0:
    ft_coeffs = labels["ft_coeffs"]
    ft_coeffs[:, 0] = nw * ft_coeffs[:, 0] + padw  # ❌ 重复执行
    ft_coeffs[:, 1] = nh * ft_coeffs[:, 1] + padh
    if ft_coeffs.shape[1] > 2:
        n_coef = (ft_coeffs.shape[1] - 2) // 4
        scale_pattern = np.array([nw, nw, nh, nh])
        scale_array = np.tile(scale_pattern, n_coef)
        ft_coeffs[:, 2:] = ft_coeffs[:, 2:] * scale_array  # ❌ 爆炸！
    labels["ft_coeffs"] = ft_coeffs
```

**新代码**:
```python
# ✅ ft_coeffs保持归一化状态[0,1]，不做任何变换！
# 所有几何变换统一在RandomPerspective中处理
```

### 修改2: apply_ft_coeffs添加反归一化

**文件**: `ultralytics/data/augment.py`, `RandomPerspective.apply_ft_coeffs`

**新增代码** (第1266行开始):
```python
# 🔧 Step 0: 反归一化 [0,1] → 像素坐标
h, w = self.size[1], self.size[0]
ft_coeffs = ft_coeffs.copy()

ft_coeffs[:, 0] *= w  # a0: x中心
ft_coeffs[:, 1] *= h  # c0: y中心

# 系数部分
if ft_length > 2:
    n_coef = (ft_length - 2) // 4
    scale_pattern = np.array([w, w, h, h])
    scale_array = np.tile(scale_pattern, n_coef)
    ft_coeffs[:, 2:] *= scale_array
```

### 修改3: RandomPerspective.__call__归一化逻辑保持不变

**文件**: `ultralytics/data/augment.py`, `RandomPerspective.__call__`

**现有代码** (第1498-1516行) - **保持不变**:
```python
# 🔧 归一化ft_coeffs回[0, 1]（从像素坐标 → 归一化坐标）
if len(labels["ft_coeffs"]) > 0:
    h, w = img.shape[:2]
    labels["ft_coeffs"][:, 0] /= w
    labels["ft_coeffs"][:, 1] /= h
    if labels["ft_coeffs"].shape[1] > 2:
        n_coef = (labels["ft_coeffs"].shape[1] - 2) // 4
        scale_pattern = np.array([1/w, 1/w, 1/h, 1/h])
        scale_array = np.tile(scale_pattern, n_coef)
        labels["ft_coeffs"][:, 2:] *= scale_array
```

---

## 验证预期

### 训练开始后应该看到:

```bash
✅ [归一化执行] ft_coeffs范围: [0.02, 638.77] → 归一化中...
✅ [归一化完成] 结果范围: [0.0001, 0.9981], 非零: 180/180
                         ⬆️⬆️⬆️ 应该在 [0, 1] 范围内！

🔍 [Fourier Loss Debug - Batch 1]:
   - fourier_targets non-zero: 76      ✅
   - ft_xy_weight: 2.5                 ✅ (不是10.0!)
   - fourier_xy_loss: 0.4xx            ✅ (不是百万!)
   - fourier_coef_loss: 0.02xx         ✅
```

### 如果还是看到巨大的数字:
1. 检查是否清除了Python缓存
2. 确认运行的是正确的代码版本
3. 检查 `Filter.py` 中的权重是否正确

---

## 下一步行动

1. **立即停止当前训练**
   ```bash
   pkill -f "train_yolov8n_fourier"
   ```

2. **清除Python缓存**
   ```bash
   find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null
   find . -name "*.pyc" -delete 2>/dev/null
   ```

3. **确认权重设置**
   ```bash
   grep "ft_xy_weight\|ft_coef_weight" ultralytics/nn/modules/network/Filter.py
   ```
   应该显示:
   ```python
   self.ft_xy_weight = 2.5
   self.ft_coef_weight = 0.1
   ```

4. **启动新训练**
   ```bash
   python train_yolov8n_fourier_NORMALIZED.py
   ```

5. **观察前10个batch的输出**
   - 归一化范围应该在 `[0, 1]`
   - `ft_xy_loss` 应该在个位数
   - `ft_xy_weight` 应该是 `2.5`

---

## 时间戳
修复完成时间: 2026-01-25

**状态: ✅ READY FOR TESTING**



