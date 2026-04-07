# ft_coeffs与cls数量不一致的原因分析

## 🔍 问题现象

训练时出现大量警告：
```
⚠️ [Mosaic] ft_coeffs维度不匹配: 9 vs 7, 跳过ft_coeffs
⚠️ [Mosaic] ft_coeffs维度不匹配: 19 vs 13, 跳过ft_coeffs
...
```

## 📊 可能的原因

### 1. **数据加载阶段的不一致**
某些图片的`.ft`文件可能缺失或损坏，导致：
- `cls`: 有3个实例
- `ft_coeffs`: 只加载了2个（第3个缺失）

### 2. **之前的数据增强过滤了实例**
在到达Mosaic之前，其他数据增强可能已经过滤了一些bbox：
- `RandomPerspective`: 过滤掉超出边界或太小的bbox
- `CopyPaste`: 可能添加或删除实例
- **但没有同步更新ft_coeffs**

### 3. **_update_labels中的坐标变换问题**
在Mosaic拼接时，每个patch经过padding和坐标变换后：
- `instances`: 正确更新
- `cls`: 数组长度不变
- `ft_coeffs`: 可能在某些条件下被截断或未正确处理

### 4. **RandomPerspective过滤实例时ft_coeffs未同步**
`RandomPerspective.__call__`中（line 1453-1473）：
```python
# 过滤bbox
i = self.box_candidates(box1=instances.bboxes.T, box2=new_instances.bboxes.T, ...)

# 同步过滤
labels["instances"] = new_instances[i]
labels["cls"] = cls[i]

# ⚠️ 问题：如果ft_coeffs长度与cls不一致，过滤后会进一步错位
if "ft_coeffs" in labels:
    labels["ft_coeffs"] = labels["ft_coeffs"][i]  # 可能IndexError
```

---

## 🎯 根本原因

**核心问题**: 在数据流的某个环节，`ft_coeffs`的数量与`cls/instances`的数量失去同步。

最可能的场景：
1. **RandomPerspective之前**已经有不一致
2. RandomPerspective尝试用`i`掩码过滤时，进一步暴露问题
3. 到达Mosaic时，4张图片中的部分图片ft_coeffs数量已经不对

---

## ✅ 当前的修复策略

### 修复1: Mosaic拼接时强制对齐
```python
# 在_cat_labels中
for labels in mosaic_labels:
    n_instances = len(labels["cls"])
    
    if len(labels["ft_coeffs"]) != n_instances:
        if len(labels["ft_coeffs"]) < n_instances:
            # 补零
            padding = np.zeros((n_instances - len(labels["ft_coeffs"]), ft_dim))
            ft_coeffs_list.append(np.concatenate([labels["ft_coeffs"], padding], 0))
        else:
            # 截断
            ft_coeffs_list.append(labels["ft_coeffs"][:n_instances])
```

### 修复2: 添加调试信息
```python
# 记录每个图片的cls和ft_coeffs数量
debug_info = []
for idx, labels in enumerate(mosaic_labels):
    n_cls = len(labels["cls"])
    n_ft = len(labels.get("ft_coeffs", []))
    debug_info.append(f"img{idx}: cls={n_cls}, ft={n_ft}")
```

---

## 🔧 需要进一步检查的地方

### 1. RandomPerspective中的ft_coeffs过滤
**文件**: `ultralytics/data/augment.py:1456-1473`

当前代码：
```python
if "ft_coeffs" in labels and labels["ft_coeffs"] is not None:
    if len(labels["ft_coeffs"]) != len(cls):
        # 修正ft_coeffs长度
        ...
```

**问题**: 这个修正应该在**应用`i`掩码之前**，而不是之后！

### 2. 数据加载阶段
**文件**: `ultralytics/data/dataset.py`

检查`load_image`或`get_labels`方法，确保：
- ft_coeffs的数量始终与bbox数量一致
- 如果.ft文件缺失，应该创建对应数量的零填充

### 3. CopyPaste增强
**文件**: `ultralytics/data/augment.py:1909-1945`

检查CopyPaste是否正确处理ft_coeffs。

---

## 🚀 建议的彻底修复

### 方案A: 在数据加载阶段强制一致性

修改`ultralytics/data/dataset.py`的`get_labels`或`__getitem__`方法：

```python
def __getitem__(self, index):
    # ... 加载labels和ft_coeffs ...
    
    # 🔧 强制一致性检查
    n_instances = len(labels["cls"])
    if "ft_coeffs" in labels and labels["ft_coeffs"] is not None:
        if len(labels["ft_coeffs"]) != n_instances:
            print(f"⚠️ [Dataset] 修正ft_coeffs: {len(labels['ft_coeffs'])} → {n_instances}")
            if len(labels["ft_coeffs"]) < n_instances:
                padding = np.zeros((n_instances - len(labels["ft_coeffs"]), 18))
                labels["ft_coeffs"] = np.concatenate([labels["ft_coeffs"], padding], 0)
            else:
                labels["ft_coeffs"] = labels["ft_coeffs"][:n_instances]
    
    return labels
```

### 方案B: 在每次过滤后强制同步

在`RandomPerspective.__call__`中：

```python
# 应用过滤
labels["instances"] = new_instances[i]
labels["cls"] = cls[i]

# 🔧 同步过滤ft_coeffs，并处理长度不一致
if "ft_coeffs" in labels and labels["ft_coeffs"] is not None:
    # 先对齐长度
    if len(labels["ft_coeffs"]) > len(i):
        labels["ft_coeffs"] = labels["ft_coeffs"][:len(i)]
    elif len(labels["ft_coeffs"]) < len(i):
        padding = np.zeros((len(i) - len(labels["ft_coeffs"]), 18))
        labels["ft_coeffs"] = np.concatenate([labels["ft_coeffs"], padding], 0)
    
    # 再应用过滤
    labels["ft_coeffs"] = labels["ft_coeffs"][i]
```

---

## 📊 当前状态

1. ✅ Mosaic拼接时会自动对齐（补零或截断）
2. ✅ 添加了详细的调试信息
3. ⚠️ 但警告信息仍然表明上游已经有不一致

**下一步**: 
- 观察新增的调试信息（"⚠️ [Mosaic img{idx}] ft_coeffs少于cls"）
- 确定不一致发生在哪个阶段
- 然后在源头修复

---

**日期**: 2026-01-25  
**状态**: 🔍 调试中，等待详细日志




