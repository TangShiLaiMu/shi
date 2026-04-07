# YAML配置：纯YOLOv8n基线

## ✅ 修改完成

### 目的
完全回到标准YOLOv8n，验证基线性能

---

## 📝 修改对比

### 修改前（边缘增强版）

```yaml
backbone:
  - [-1, 1, OptimizedGSCNN_edge, [64, 6, 2]]  # 0 ← ResNet50（22GB内存）
  - [-1, 1, Conv, [128, 3, 2]]  # 1
  ...
  - [8, 1, EdgeFusion, [1024, 128, False]]  # 9 ← 边缘融合
  - [-1, 1, SPPF, [1024, 5]]  # 10
```

**问题**：
- ResNet50消耗22GB → OOM
- EdgeFusion污染特征 → mAP低（0.16）

### 修改后（纯YOLOv8n）

```yaml
backbone:
  - [-1, 1, Conv, [64, 3, 2]]   # 0 ← 标准YOLOv8（轻量级）
  - [-1, 1, Conv, [128, 3, 2]]  # 1
  ...
  - [-1, 1, SPPF, [1024, 5]]  # 9 ← 直接SPPF，无污染
```

**优势**：
- 无ResNet50 → 内存~10GB
- 无EdgeFusion → 特征纯净
- 预期mAP ~0.60-0.68（基线）

---

## 📊 架构对比

### 边缘增强版（之前）

```
输入 → OptimizedGSCNN_edge (ResNet50) → Conv → ... → C2f
           ↓                                        ↓
      边缘特征（global_state）                       ↓
                                                   P5
                                                    ↓
                                            EdgeFusion
                                              ↓
                                          0.2*fused + 0.8*x
                                              ↓
                                            SPPF → Head

内存: 22GB
mAP: 0.16
```

### 纯YOLOv8n（现在）

```
输入 → Conv → Conv → ... → C2f → P5 → SPPF → Head
                               ↓
                          纯净特征

内存: 10GB
mAP: 0.60+ (预期)
```

---

## 🎯 为什么之前没有OOM？

### 推测1：ENABLE_EDGE_PIPELINE之前是False

```python
# model3.py 第17行
ENABLE_EDGE_PIPELINE = True  # 当前
```

如果之前是`False`：
- GSCNN会直接跳过ResNet50
- 只运行简单的conv层
- 内存占用正常

### 推测2：之前用的不同yaml

可能之前用的是：
- 标准`yolov8n.yaml`（无GSCNN）
- 或其他轻量级配置

### 推测3：之前batch_size更小

可能之前是`batch=4`：
- 当前训练用了`batch=8`
- ResNet50在batch=8时超过内存限制

---

## 📈 预期测试结果

### 内存占用

| 配置 | 内存占用 | OOM风险 |
|------|----------|---------|
| 边缘增强版 | 22-24GB | ❌ 高（95%占用） |
| **纯YOLOv8n** | **10-12GB** | ✅ 无（50%占用） |

### 性能表现

| 配置 | Epoch 1 | Epoch 15 | 最终mAP |
|------|---------|----------|---------|
| 边缘增强版 | 0.004 | 0.13 | 0.16 |
| **纯YOLOv8n** | **>0.20** | **>0.55** | **0.60-0.68** |

---

## 🚀 开始测试

现在yaml已经是**纯YOLOv8n**（无边缘模块），可以立即测试：

```bash
python TRAIN_BASELINE_TEST.py
```

或

```bash
python TRAIN_EDGE_BN_FIXED.py
```

**预期**：
1. ✅ 无OOM错误
2. ✅ 内存占用正常（~10GB）
3. ✅ mAP恢复到基线（0.60+）
4. ✅ 证明边缘模块是问题根源

---

## 📌 结论

**OOM原因**：
- `OptimizedGSCNN_edge`（ResNet50）占用22GB内存
- 之前可能被禁用了（`ENABLE_EDGE_PIPELINE = False`）
- 或者之前用的不同配置

**解决**：
- 完全移除边缘模块
- 回到纯YOLOv8n基线
- 验证性能并找出问题根源
