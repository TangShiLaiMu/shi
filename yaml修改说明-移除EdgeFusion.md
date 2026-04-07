# YAML修改说明：移除EdgeFusion

## 🎯 修改目的

测试EdgeFusion是否是导致mAP低的根本原因

---

## 📝 修改内容

### 文件：yolov8n-EdgeOnly.yaml

#### 修改1：移除EdgeFusion层

```yaml
# 修改前
backbone:
  - [8, 1, EdgeFusion, [1024, 128, False]]  # 9
  - [-1, 1, SPPF, [1024, 5]]  # 10

# 修改后
backbone:
  # - [8, 1, EdgeFusion, [1024, 128, False]]  # 注释掉
  - [8, 1, SPPF, [1024, 5]]  # 9（层号更新）
```

#### 修改2：更新Head层号（所有层号-1）

```yaml
# 修改前
head:
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]  # 11
  - [[-1, 6], 1, Concat, [1]]  # 12
  ...
  - [[-1, 10], 1, Concat, [1]]  # 21: cat SPPF (层10)
  - [[16, 19, 22], 1, Detect, [nc]]  # 23

# 修改后
head:
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]  # 10
  - [[-1, 6], 1, Concat, [1]]  # 11
  ...
  - [[-1, 9], 1, Concat, [1]]  # 20: cat SPPF (层9)
  - [[15, 18, 21], 1, Detect, [nc]]  # 22
```

---

## 📊 架构对比

### 修改前（EdgeFusion启用）

```
Backbone:
  [0] OptimizedGSCNN_edge → 边缘特征（存入global_state）
  [1-8] YOLOv8 backbone
  [9] EdgeFusion → 融合边缘特征（输出：0.2*fused + 0.8*x）
  [10] SPPF
  
→ SPPF和所有后续层收到混合特征（含20%噪声）
→ mAP = 0.16
```

### 修改后（EdgeFusion移除）

```
Backbone:
  [0] OptimizedGSCNN_edge → 边缘特征（生成但不使用）
  [1-8] YOLOv8 backbone
  [9] SPPF（直接接收层8的纯净输出）
  
→ SPPF和所有后续层收到纯净特征
→ 预期mAP = 0.60+（基线性能）
```

---

## 🎯 测试假设

| 场景 | mAP结果 | 结论 |
|------|---------|------|
| EdgeFusion是污染源 | 0.60+ | EdgeFusion破坏了特征，应完全移除 |
| GSCNN是问题 | 0.30-0.50 | GSCNN提取的边缘特征有问题 |
| 其他问题 | 仍然0.16 | 问题在损失函数或其他地方 |

---

## ⚠️ 注意事项

### OptimizedGSCNN_edge仍然存在

即使移除了EdgeFusion，`OptimizedGSCNN_edge`（层0）仍然会：
1. 运行ResNet50（消耗GPU内存）
2. 提取边缘特征
3. 存入`global_state`

但这些边缘特征**不会被使用**（因为没有EdgeFusion来融合它们）。

### 内存问题

ResNet50参数量巨大（25M），即使不融合，仍然会：
- 占用GPU内存
- 可能导致OOM

**建议**：
- 先测试当前yaml（移除EdgeFusion）
- 如果仍然OOM，再完全移除GSCNN（层0也注释掉）

---

## 🚀 执行测试

### 步骤1：清理GPU缓存

```bash
# 停止当前训练
Ctrl+C

# 清理GPU
python -c "import torch; torch.cuda.empty_cache(); print('GPU cache cleared')"
```

### 步骤2：重新训练

```bash
python TRAIN_EDGE_BN_FIXED.py
```

### 步骤3：观察输出

**关键指标**：
```
Epoch 1 mAP: 应该 >0.20（vs 之前0.004）
Epoch 5 mAP: 应该 >0.45（vs 之前0.06）
Epoch 15 mAP: 应该 >0.60（vs 之前0.13）
```

如果达到预期 → EdgeFusion确实是污染源 ✅

---

## 📋 备选方案

如果移除EdgeFusion后仍然OOM，完全移除GSCNN：

```yaml
backbone:
  # 完全注释掉边缘提取
  # - [-1, 1, OptimizedGSCNN_edge, [64, 6, 2]]  # 0-P1/2
  
  # 直接从标准YOLOv8开始
  - [-1, 1, Conv, [64, 3, 2]]  # 0-P1/2（标准YOLOv8）
  - [-1, 1, Conv, [128, 3, 2]]  # 1-P2/4
  ...
```

这样就变成**纯YOLOv8n**了，可以验证基线性能。
