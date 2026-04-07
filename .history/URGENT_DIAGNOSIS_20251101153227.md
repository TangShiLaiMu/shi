# 🚨 紧急诊断：共用代码问题

## 📊 **关键发现**

用户发现：**EdgeAware和YOLOv8-CBAM训练效果都一样差**

```
EdgeAware-Full:
  Epoch 1: Instances=16, cls_loss=37,300

YOLOv8-CBAM (标准架构，3M参数):
  Epoch 1: Instances=1, cls_loss=34,850
  Epoch 2: Instances=6, cls_loss=10,450
  Epoch 5: Instances=1, cls_loss=14.93
```

**结论：问题不在模型结构，在共用代码！**

---

## 🔍 **可疑的共用代码修改**

我们修改了以下影响所有模型的代码：

### 1. **`ultralytics/utils/tal.py` L234**
```python
# 我们的修改（激进）
return bbox_deltas.amin(3).gt_(-32.0)  # 扩大到bbox外32像素

# YOLOv8原版（保守）
return bbox_deltas.amin(3).gt_(eps)  # 只选择bbox内部
```

### 2. **`ultralytics/utils/loss.py` L200-203**
```python
# 我们的修改（宽松）
self.assigner = TaskAlignedAssigner(topk=50, alpha=0.2, beta=2.5)

# YOLOv8原版（默认）
self.assigner = TaskAlignedAssigner(topk=13, alpha=1.0, beta=6.0)
```

### 3. **`ultralytics/nn/modules/head.py` L114-117**
```python
# 我们的修改（设备修复）
anchors = self.anchors.to(box.device).unsqueeze(0)
strides = self.strides.to(box.device)
dbox = self.decode_bboxes(self.dfl(box), anchors) * strides
```

---

## 🧪 **诊断方案**

### **测试1：纯净YOLOv8n（回滚所有修改）**

```bash
cd /root/autodl-tmp/ultralytics-main
python train_yolov8n_vanilla.py
```

**这个脚本会：**
1. 临时回滚`tal.py`的`gt_(-32.0)` → `gt_(eps)`
2. 临时回滚`loss.py`的Assigner参数 → YOLOv8默认值
3. 使用纯净YOLOv8n训练

**观察前3个epoch的Instances：**

#### ✅ 情况A：纯净YOLOv8n的Instances>20
→ **我们的修改有问题**  
→ `gt_(-32.0)`或Assigner参数太激进
→ 需要调整为更合理的值

#### ❌ 情况B：纯净YOLOv8n的Instances也<10
→ **数据集本身有问题**  
→ bbox太小、标注质量差、或其他数据问题
→ 需要分析数据集

---

## 💡 **如果是情况A（我们的修改有问题）**

### **问题分析**

**`gt_(-32.0)`太激进：**
- 扩大到bbox外32像素，可能包含太多背景
- 对于小目标（如5x5像素），32像素是巨大的扩展
- 导致大量低质量正样本，反而降低训练效果

**Assigner参数太宽松：**
- `topk=50/100`：每个GT考虑50-100个候选
- `alpha=0.2/0.1`：几乎只看IoU，忽略分类
- `beta=2.5/2.0`：对分类置信度要求极低
- 可能分配了太多低质量正样本

### **建议修正**

#### **修正1：保守的gt_()扩展**
```python
# 原版：gt_(eps) - 只选bbox内部
# 激进版：gt_(-32.0) - 扩大32像素
# 建议：gt_(-8.0) - 温和扩大8像素
return bbox_deltas.amin(3).gt_(-8.0)
```

#### **修正2：平衡的Assigner参数**
```python
# 原版：topk=13, alpha=1.0, beta=6.0
# 激进版：topk=50, alpha=0.2, beta=2.5
# 建议：topk=20, alpha=0.5, beta=4.0
self.assigner = TaskAlignedAssigner(topk=20, alpha=0.5, beta=4.0)
```

---

## 💡 **如果是情况B（数据集有问题）**

### **数据集诊断脚本**

```python
import numpy as np
from pathlib import Path

labels_dir = Path('/root/autodl-tmp/calibration_dataset/train/labels')
bbox_areas = []
bbox_widths = []
bbox_heights = []

for label_file in labels_dir.glob('*.txt'):
    with open(label_file) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                w, h = float(parts[3]), float(parts[4])
                bbox_areas.append(w * h)
                bbox_widths.append(w)
                bbox_heights.append(h)

bbox_areas = np.array(bbox_areas)
bbox_widths = np.array(bbox_widths)
bbox_heights = np.array(bbox_heights)

print(f"Bbox统计（归一化坐标）:")
print(f"  面积 - 最小: {bbox_areas.min():.6f}, 平均: {bbox_areas.mean():.6f}, 最大: {bbox_areas.max():.6f}")
print(f"  宽度 - 最小: {bbox_widths.min():.6f}, 平均: {bbox_widths.mean():.6f}, 最大: {bbox_widths.max():.6f}")
print(f"  高度 - 最小: {bbox_heights.min():.6f}, 平均: {bbox_heights.mean():.6f}, 最大: {bbox_heights.max():.6f}")
print(f"\n面积分布:")
print(f"  <0.001 (极小): {(bbox_areas < 0.001).mean()*100:.2f}%")
print(f"  0.001-0.01 (小): {((bbox_areas >= 0.001) & (bbox_areas < 0.01)).mean()*100:.2f}%")
print(f"  0.01-0.1 (中): {((bbox_areas >= 0.01) & (bbox_areas < 0.1)).mean()*100:.2f}%")
print(f"  >0.1 (大): {(bbox_areas >= 0.1).mean()*100:.2f}%")
```

---

## 🚀 **立即行动**

### **步骤1：运行纯净YOLOv8n测试**

```bash
cd /root/autodl-tmp/ultralytics-main
python train_yolov8n_vanilla.py
```

**只看前3个epoch的Instances！**

### **步骤2：根据结果判断**

- **Instances>20** → 告诉我，我会修正我们的修改参数
- **Instances<10** → 告诉我，我会分析数据集问题

---

## 📊 **预期对比**

| 测试 | gt_()设置 | Assigner参数 | 预期Instances |
|------|----------|-------------|--------------|
| **纯净YOLOv8n** | `gt_(eps)` | topk=13, α=1.0, β=6.0 | 20-60? |
| **我们的修改** | `gt_(-32.0)` | topk=50, α=0.2, β=2.5 | 1-16 |

---

**请立即运行`train_yolov8n_vanilla.py`，把前3个epoch的Instances告诉我！** 🎯

这个测试会告诉我们问题根源：
- ✅ **如果纯净版正常** → 我们的修改太激进，需要调整
- ❌ **如果纯净版也差** → 数据集有问题，需要分析数据



## 📊 **关键发现**

用户发现：**EdgeAware和YOLOv8-CBAM训练效果都一样差**

```
EdgeAware-Full:
  Epoch 1: Instances=16, cls_loss=37,300

YOLOv8-CBAM (标准架构，3M参数):
  Epoch 1: Instances=1, cls_loss=34,850
  Epoch 2: Instances=6, cls_loss=10,450
  Epoch 5: Instances=1, cls_loss=14.93
```

**结论：问题不在模型结构，在共用代码！**

---

## 🔍 **可疑的共用代码修改**

我们修改了以下影响所有模型的代码：

### 1. **`ultralytics/utils/tal.py` L234**
```python
# 我们的修改（激进）
return bbox_deltas.amin(3).gt_(-32.0)  # 扩大到bbox外32像素

# YOLOv8原版（保守）
return bbox_deltas.amin(3).gt_(eps)  # 只选择bbox内部
```

### 2. **`ultralytics/utils/loss.py` L200-203**
```python
# 我们的修改（宽松）
self.assigner = TaskAlignedAssigner(topk=50, alpha=0.2, beta=2.5)

# YOLOv8原版（默认）
self.assigner = TaskAlignedAssigner(topk=13, alpha=1.0, beta=6.0)
```

### 3. **`ultralytics/nn/modules/head.py` L114-117**
```python
# 我们的修改（设备修复）
anchors = self.anchors.to(box.device).unsqueeze(0)
strides = self.strides.to(box.device)
dbox = self.decode_bboxes(self.dfl(box), anchors) * strides
```

---

## 🧪 **诊断方案**

### **测试1：纯净YOLOv8n（回滚所有修改）**

```bash
cd /root/autodl-tmp/ultralytics-main
python train_yolov8n_vanilla.py
```

**这个脚本会：**
1. 临时回滚`tal.py`的`gt_(-32.0)` → `gt_(eps)`
2. 临时回滚`loss.py`的Assigner参数 → YOLOv8默认值
3. 使用纯净YOLOv8n训练

**观察前3个epoch的Instances：**

#### ✅ 情况A：纯净YOLOv8n的Instances>20
→ **我们的修改有问题**  
→ `gt_(-32.0)`或Assigner参数太激进
→ 需要调整为更合理的值

#### ❌ 情况B：纯净YOLOv8n的Instances也<10
→ **数据集本身有问题**  
→ bbox太小、标注质量差、或其他数据问题
→ 需要分析数据集

---

## 💡 **如果是情况A（我们的修改有问题）**

### **问题分析**

**`gt_(-32.0)`太激进：**
- 扩大到bbox外32像素，可能包含太多背景
- 对于小目标（如5x5像素），32像素是巨大的扩展
- 导致大量低质量正样本，反而降低训练效果

**Assigner参数太宽松：**
- `topk=50/100`：每个GT考虑50-100个候选
- `alpha=0.2/0.1`：几乎只看IoU，忽略分类
- `beta=2.5/2.0`：对分类置信度要求极低
- 可能分配了太多低质量正样本

### **建议修正**

#### **修正1：保守的gt_()扩展**
```python
# 原版：gt_(eps) - 只选bbox内部
# 激进版：gt_(-32.0) - 扩大32像素
# 建议：gt_(-8.0) - 温和扩大8像素
return bbox_deltas.amin(3).gt_(-8.0)
```

#### **修正2：平衡的Assigner参数**
```python
# 原版：topk=13, alpha=1.0, beta=6.0
# 激进版：topk=50, alpha=0.2, beta=2.5
# 建议：topk=20, alpha=0.5, beta=4.0
self.assigner = TaskAlignedAssigner(topk=20, alpha=0.5, beta=4.0)
```

---

## 💡 **如果是情况B（数据集有问题）**

### **数据集诊断脚本**

```python
import numpy as np
from pathlib import Path

labels_dir = Path('/root/autodl-tmp/calibration_dataset/train/labels')
bbox_areas = []
bbox_widths = []
bbox_heights = []

for label_file in labels_dir.glob('*.txt'):
    with open(label_file) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                w, h = float(parts[3]), float(parts[4])
                bbox_areas.append(w * h)
                bbox_widths.append(w)
                bbox_heights.append(h)

bbox_areas = np.array(bbox_areas)
bbox_widths = np.array(bbox_widths)
bbox_heights = np.array(bbox_heights)

print(f"Bbox统计（归一化坐标）:")
print(f"  面积 - 最小: {bbox_areas.min():.6f}, 平均: {bbox_areas.mean():.6f}, 最大: {bbox_areas.max():.6f}")
print(f"  宽度 - 最小: {bbox_widths.min():.6f}, 平均: {bbox_widths.mean():.6f}, 最大: {bbox_widths.max():.6f}")
print(f"  高度 - 最小: {bbox_heights.min():.6f}, 平均: {bbox_heights.mean():.6f}, 最大: {bbox_heights.max():.6f}")
print(f"\n面积分布:")
print(f"  <0.001 (极小): {(bbox_areas < 0.001).mean()*100:.2f}%")
print(f"  0.001-0.01 (小): {((bbox_areas >= 0.001) & (bbox_areas < 0.01)).mean()*100:.2f}%")
print(f"  0.01-0.1 (中): {((bbox_areas >= 0.01) & (bbox_areas < 0.1)).mean()*100:.2f}%")
print(f"  >0.1 (大): {(bbox_areas >= 0.1).mean()*100:.2f}%")
```

---

## 🚀 **立即行动**

### **步骤1：运行纯净YOLOv8n测试**

```bash
cd /root/autodl-tmp/ultralytics-main
python train_yolov8n_vanilla.py
```

**只看前3个epoch的Instances！**

### **步骤2：根据结果判断**

- **Instances>20** → 告诉我，我会修正我们的修改参数
- **Instances<10** → 告诉我，我会分析数据集问题

---

## 📊 **预期对比**

| 测试 | gt_()设置 | Assigner参数 | 预期Instances |
|------|----------|-------------|--------------|
| **纯净YOLOv8n** | `gt_(eps)` | topk=13, α=1.0, β=6.0 | 20-60? |
| **我们的修改** | `gt_(-32.0)` | topk=50, α=0.2, β=2.5 | 1-16 |

---

**请立即运行`train_yolov8n_vanilla.py`，把前3个epoch的Instances告诉我！** 🎯

这个测试会告诉我们问题根源：
- ✅ **如果纯净版正常** → 我们的修改太激进，需要调整
- ❌ **如果纯净版也差** → 数据集有问题，需要分析数据

