# 🔧 手动修复清单

## 需要回滚的关键修改

### 1. ultralytics/utils/tal.py

#### ❌ 错误修改1: TaskAlignedAssigner参数
```python
# 修改版（错误）
self.topk = 50
self.alpha = 0.2
self.beta = 2.5

# 应该改回（纯净版）
self.topk = 13
self.alpha = 1.0
self.beta = 6.0
```

**位置**: `TaskAlignedAssigner.__init__` 方法

---

#### ❌ 错误修改2: select_candidates_in_gts激进扩展
```python
# 修改版（错误）
return bbox_deltas.amin(3).gt_(-32.0)  # 扩大到bbox外32像素

# 应该改回（纯净版）
return (bbox_deltas.min(3)[0] > eps).to(gt_bboxes.dtype)
# 或者
return bbox_deltas.amin(3).gt_(eps)
```

**位置**: `TaskAlignedAssigner.select_candidates_in_gts` 静态方法

---

### 2. ultralytics/utils/loss.py

#### ❌ 错误修改3: v8DetectionLoss中的Assigner参数
```python
# 修改版（错误）
self.assigner = TaskAlignedAssigner(topk=50, num_classes=self.nc, alpha=0.2, beta=2.5)

# 应该改回（纯净版）
self.assigner = TaskAlignedAssigner(topk=13, num_classes=self.nc, alpha=1.0, beta=6.0)
```

**位置**: `v8DetectionLoss.__init__` 方法

---

#### ✅ 需要保留的修改: 双检测头过滤
```python
# 这个修改需要保留（如果使用EdgeAware）
def __call__(self, preds, batch):
    feats = preds[1] if isinstance(preds, tuple) else preds
    
    # ✅ 保留这个过滤逻辑
    if isinstance(feats, list) and len(feats) == 6:
        feats = feats[:3]  # 只取Detect头的P3, P4, P5
    
    ...
```

**但是**: 如果直接替换官方版本，这个逻辑需要移到 `tasks.py` 中！

---

### 3. ultralytics/nn/tasks.py

#### ✅ 需要添加的修改: DetectionModel.loss中的过滤
```python
def loss(self, batch, preds=None):
    if getattr(self, "criterion", None) is None:
        self.criterion = self.init_criterion()
    
    preds = self.forward(batch["img"]) if preds is None else preds
    
    # ✅ 添加这个过滤逻辑（如果使用EdgeAware双检测头）
    if isinstance(preds, list) and len(preds) == 6:
        preds = preds[:3]  # 只取Detect头的P3, P4, P5
    
    return self.criterion(preds, batch)
```

---

## 修复优先级

### 🔥 高优先级（必须修复）
1. ✅ `tal.py` 中的 `gt_(-32.0)` → 改回 `gt_(eps)`
2. ✅ `tal.py` 中的 `topk/alpha/beta` → 改回默认值
3. ✅ `loss.py` 中的 Assigner参数 → 改回默认值

### ⚠️ 中优先级（EdgeAware需要）
4. ✅ `tasks.py` 中添加双检测头过滤逻辑（仅在使用EdgeAware时）

---

## 快速修复方案

### 方案A: 自动替换（推荐）
```bash
python restore_official_utils_complete.py
```

### 方案B: 手动修改
1. 打开 `ultralytics/utils/tal.py`
2. 搜索 `gt_(-32.0)` → 改为 `gt_(eps)`
3. 搜索 `self.topk` → 改为 `13`
4. 搜索 `self.alpha` → 改为 `1.0`
5. 搜索 `self.beta` → 改为 `6.0`
6. 打开 `ultralytics/utils/loss.py`
7. 搜索 `TaskAlignedAssigner(topk=` → 改为默认参数或删除参数

### 方案C: 使用纯净代码（最简单）
```bash
cd YOLOv8-main
python train_full.py
```

---

## 验证修复
```bash
# 删除cache
rm /root/autodl-tmp/calibration_dataset/*/labels.cache

# 测试训练
python train_yolov8n_pure_fixed.py

# 预期结果
# Instances: > 50
# mAP50: > 0.1 (10 epochs)
# cls_loss初始: < 5000
```



## 需要回滚的关键修改

### 1. ultralytics/utils/tal.py

#### ❌ 错误修改1: TaskAlignedAssigner参数
```python
# 修改版（错误）
self.topk = 50
self.alpha = 0.2
self.beta = 2.5

# 应该改回（纯净版）
self.topk = 13
self.alpha = 1.0
self.beta = 6.0
```

**位置**: `TaskAlignedAssigner.__init__` 方法

---

#### ❌ 错误修改2: select_candidates_in_gts激进扩展
```python
# 修改版（错误）
return bbox_deltas.amin(3).gt_(-32.0)  # 扩大到bbox外32像素

# 应该改回（纯净版）
return (bbox_deltas.min(3)[0] > eps).to(gt_bboxes.dtype)
# 或者
return bbox_deltas.amin(3).gt_(eps)
```

**位置**: `TaskAlignedAssigner.select_candidates_in_gts` 静态方法

---

### 2. ultralytics/utils/loss.py

#### ❌ 错误修改3: v8DetectionLoss中的Assigner参数
```python
# 修改版（错误）
self.assigner = TaskAlignedAssigner(topk=50, num_classes=self.nc, alpha=0.2, beta=2.5)

# 应该改回（纯净版）
self.assigner = TaskAlignedAssigner(topk=13, num_classes=self.nc, alpha=1.0, beta=6.0)
```

**位置**: `v8DetectionLoss.__init__` 方法

---

#### ✅ 需要保留的修改: 双检测头过滤
```python
# 这个修改需要保留（如果使用EdgeAware）
def __call__(self, preds, batch):
    feats = preds[1] if isinstance(preds, tuple) else preds
    
    # ✅ 保留这个过滤逻辑
    if isinstance(feats, list) and len(feats) == 6:
        feats = feats[:3]  # 只取Detect头的P3, P4, P5
    
    ...
```

**但是**: 如果直接替换官方版本，这个逻辑需要移到 `tasks.py` 中！

---

### 3. ultralytics/nn/tasks.py

#### ✅ 需要添加的修改: DetectionModel.loss中的过滤
```python
def loss(self, batch, preds=None):
    if getattr(self, "criterion", None) is None:
        self.criterion = self.init_criterion()
    
    preds = self.forward(batch["img"]) if preds is None else preds
    
    # ✅ 添加这个过滤逻辑（如果使用EdgeAware双检测头）
    if isinstance(preds, list) and len(preds) == 6:
        preds = preds[:3]  # 只取Detect头的P3, P4, P5
    
    return self.criterion(preds, batch)
```

---

## 修复优先级

### 🔥 高优先级（必须修复）
1. ✅ `tal.py` 中的 `gt_(-32.0)` → 改回 `gt_(eps)`
2. ✅ `tal.py` 中的 `topk/alpha/beta` → 改回默认值
3. ✅ `loss.py` 中的 Assigner参数 → 改回默认值

### ⚠️ 中优先级（EdgeAware需要）
4. ✅ `tasks.py` 中添加双检测头过滤逻辑（仅在使用EdgeAware时）

---

## 快速修复方案

### 方案A: 自动替换（推荐）
```bash
python restore_official_utils_complete.py
```

### 方案B: 手动修改
1. 打开 `ultralytics/utils/tal.py`
2. 搜索 `gt_(-32.0)` → 改为 `gt_(eps)`
3. 搜索 `self.topk` → 改为 `13`
4. 搜索 `self.alpha` → 改为 `1.0`
5. 搜索 `self.beta` → 改为 `6.0`
6. 打开 `ultralytics/utils/loss.py`
7. 搜索 `TaskAlignedAssigner(topk=` → 改为默认参数或删除参数

### 方案C: 使用纯净代码（最简单）
```bash
cd YOLOv8-main
python train_full.py
```

---

## 验证修复
```bash
# 删除cache
rm /root/autodl-tmp/calibration_dataset/*/labels.cache

# 测试训练
python train_yolov8n_pure_fixed.py

# 预期结果
# Instances: > 50
# mAP50: > 0.1 (10 epochs)
# cls_loss初始: < 5000
```

