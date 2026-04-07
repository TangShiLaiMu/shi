# Results29 配置回滚检查清单

## 📋 已发现的需要修改的地方：

### ✅ 1. Filter.py 傅里叶权重配置
**文件**: `ultralytics\nn\modules\network\Filter.py` (第116-117行)

**当前配置** (results36):
```python
self.ft_xy_weight = 12.0   # XY损失权重 (降低到12)
self.ft_coef_weight = 0.4  # 系数损失权重 (降低到0.4)
```

**results29配置**:
```python
self.ft_xy_weight = 25.0   # XY损失权重 (results29配置)
self.ft_coef_weight = 1.0  # 系数损失权重 (results29配置)
```

**状态**: ✅ 已修改

---

### ⚠️ 2. 训练脚本数据增强配置
**文件**: `train_yolov8n_fourier_SEPARATED.py`

**当前配置** (results36):
```python
epochs=50,         # 减少到50 epoch
mosaic=1.0,
mixup=0.1,         # 轻度Mixup
translate=0.1,
scale=0.2,         # 尺度变化
degrees=5.0,       # 旋转±5度
```

**results29配置** (参考 train_yolov8n_fourier_WITH_AUGMENT.py):
```python
epochs=100,        # results29使用100 epochs
mosaic=1.0,
mixup=0.0,         # 禁用MixUp
translate=0.1,
scale=0.5,         # 更大的缩放
degrees=0.0,       # 禁用旋转（ft_coeffs旋转变换问题）
```

**状态**: ❌ 需要修改

---

### ✅ 3. tasks.py 默认权重配置
**文件**: `ultralytics\nn\tasks.py` (第703-705行)

**当前配置**:
```python
ft_xy_weight = getattr(self.args, "ft_xy_weight", 25.0)  # results29: 25.0
ft_coef_weight = getattr(self.args, "ft_coef_weight", 1.0)  # results29: 1.0
```

**状态**: ✅ 已是results29配置

---

### ✅ 4. end_to_end_fourier_loss_improved.py 默认权重
**文件**: `ultralytics\utils\end_to_end_fourier_loss_improved.py` (第112-113行)

**当前配置**:
```python
ft_coef_weight=1.0,   # 🔧 results29配置：高权重，全部辅助
ft_xy_weight=25.0,    # 🔧 results29配置：Fourier占比16.6%
```

**状态**: ✅ 已是results29配置

---

## 🔍 其他检查项：

### 5. CSV文件命名问题
- 当前生成: `runs/results36.csv`
- 期望生成: `runs/results29.csv`

**问题原因**: 
- Ultralytics默认将CSV保存为 `save_dir/results.csv`
- `results36.csv` 可能是手动复制或通过其他脚本生成的
- 需要检查是否有自定义的结果保存逻辑

**检查命令**:
```bash
grep -r "results36" . --include="*.py"
grep -r "shutil.copy.*csv" . --include="*.py"
```

---

## ✅ 立即需要修改的代码：

### 修改 train_yolov8n_fourier_SEPARATED.py

将第54行和第77-81行修改为：

```python
epochs=100,  # 🔧 results29配置：使用100 epochs

# 🔧 results29数据增强配置
mosaic=1.0,        # 启用Mosaic增强
mixup=0.0,         # 禁用Mixup (results29配置)
translate=0.1,     # 平移增强
scale=0.5,         # 尺度变化 (results29配置：更大缩放)
degrees=0.0,       # 禁用旋转 (results29配置：ft_coeffs旋转问题)
```

---

## 📊 Results29 配置完整特征：

1. **傅里叶权重**: ft_xy=25.0, ft_coef=1.0 (占比16.6%)
2. **训练轮数**: 100 epochs
3. **数据增强**: 
   - Mosaic: 1.0 ✅
   - Mixup: 0.0 ❌
   - Scale: 0.5 ✅
   - Degrees: 0.0 ❌ (旋转禁用)
   - Translate: 0.1 ✅
   - FlipLR: 0.5 ✅

4. **其他参数** (与标准YOLOv8一致):
   - lr0=0.01
   - lrf=0.01
   - momentum=0.937
   - weight_decay=0.0005
   - box=7.5, cls=0.5, dfl=1.5

---

## 🎯 问题分析：

当前实验results36与results29的主要差异：

1. ✅ **Filter.py权重**: 已修改回results29 (25.0/1.0)
2. ❌ **训练epochs**: 50 → 需改为100
3. ❌ **Mixup**: 0.1 → 需改为0.0
4. ❌ **Scale**: 0.2 → 需改为0.5
5. ❌ **Degrees**: 5.0 → 需改为0.0

这些差异可能导致实验结果与results29不一致！
