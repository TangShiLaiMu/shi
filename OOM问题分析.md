# OOM问题分析

## 🔍 用户观察

> "很奇怪，在之前没出现过内存溢出的情况"

这是一个非常重要的观察！

---

## 🚨 OOM根本原因

### 当前内存占用

```
GPU总容量: 23.52 GiB
已分配: 22.36 GiB (95%)
剩余: 0.15 GiB (5%)
```

### OOM发生位置

```python
File "model3.py", line 270, in forward
  gate, shape_feat = self.shape_stream(reg_feat, res2, res3, res4, grad)
  
File "model.py", line 160, in forward (ShapeStream)
  gate2 = self.gate2(self.res2_pre(self.res2(gate1)), res3)
```

**根源**：`OptimizedGSCNN_edge`的`ShapeStream`模块（ResNet50）

---

## 🔍 为什么之前没有OOM？

### 可能原因1：之前GSCNN被禁用

查看`model3.py`第17行：
```python
ENABLE_EDGE_PIPELINE = True
```

**推测**：
- 之前可能是`False`（GSCNN完全跳过）
- 现在是`True`（GSCNN运行ResNet50）
- ResNet50消耗22GB内存 → OOM

### 可能原因2：之前用了不同的yaml

之前可能用的yaml没有`OptimizedGSCNN_edge`：
- 可能用的是标准`yolov8n.yaml`
- 或者GSCNN层被注释掉了

### 可能原因3：之前batch_size更小

之前可能是`batch=4`，现在是`batch=8`：
- ResNet50在batch=8时需要更多内存
- 超过GPU限制 → OOM

---

## ✅ 解决方案

### 方案1：完全移除GSCNN（推荐）

从yaml移除`OptimizedGSCNN_edge`：
```yaml
# 修改前
- [-1, 1, OptimizedGSCNN_edge, [64, 6, 2]]  # 0

# 修改后（纯YOLOv8n）
- [-1, 1, Conv, [64, 3, 2]]  # 0（标准YOLOv8）
```

**优势**：
- 无OOM
- 回到纯YOLOv8n基线
- 验证基线性能是否正常
- 证明边缘模块是否是问题根源

### 方案2：降低batch_size

保留GSCNN，但降低batch：
```python
'batch': 4,  # 从8降到4
```

或者
```python
'batch': 2,  # 最保守
```

---

## 📊 修改已完成

我已经将yaml修改为**纯YOLOv8n**：
- ✅ 移除`OptimizedGSCNN_edge`
- ✅ 添加标准`Conv`层
- ✅ 更新所有层号
- ✅ 保持标准YOLOv8n架构

---

## 🚀 立即测试

```bash
python TRAIN_BASELINE_TEST.py
```

或

```bash
python TRAIN_EDGE_BN_FIXED.py
```

### 预期结果

**无OOM**：
- 内存占用：~10-12GB（vs 之前22GB）
- 训练流畅，无错误

**性能恢复**：
- Epoch 1 mAP: >0.20
- Epoch 15 mAP: >0.60（基线水平）

如果达到预期 → 证明**边缘模块（GSCNN + EdgeFusion）是导致性能下降和OOM的根源**！
