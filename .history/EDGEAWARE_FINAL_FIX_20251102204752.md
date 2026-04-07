# EdgeAware-NoFT 最终修复总结

## 🔍 诊断结果分析

### 发现的核心问题

#### 1. **边缘特征被过度削弱** ⭐⭐⭐⭐⭐

**诊断数据（修复前）:**
```
训练Batch 100:
  输入x:           std=0.6138
  weighted_edge:   std=0.0358  ← 只有x的5.8%！
  
验证Batch 100:
  输入x:           std=0.9297
  weighted_edge:   std=0.0360  ← 只有x的3.9%！
```

**原因：** 3次削弱
```python
weighted_edge = combined_edge × edge_attention × fusion_weight
#                                 ^^^^^^^^^^^^     ^^^^^^^^^^^^
#                                 ≈0.46            ≈0.1
# 有效贡献 = 0.46 × 0.1 = 4.6%
```

**影响：**
- 边缘特征贡献微乎其微
- fusion层主要在传递x，几乎没有使用边缘信息
- EdgeAware变成了"没有边缘增强的YOLOv8"

---

#### 2. **输出值范围异常** ⭐⭐⭐⭐

**诊断数据（修复前）:**
```
训练Batch 100:
  输出output:  mean=0.6860, std=0.8887  (应该 mean≈0, std≈1)

验证Batch 100:
  输出output:  mean=0.7671, std=1.2139, max=21.3125 ❌
```

**问题：**
- output的mean显著偏离0（应该≈0）
- output的std偏大（验证时1.21，应该≈1）
- max=21.3（远超正常范围，通常<10）

**影响：**
- 破坏后续BatchNorm的假设
- 检测头输入分布异常
- **导致mAP50≈0**

---

#### 3. **fusion_weight计算缺陷** ⭐⭐⭐

**诊断数据：**
```
fusion_weight: min=0.04, max=0.28, mean=0.1000  (每次都是0.1！)
```

**原因：**
```python
denom = edge_magnitude.mean() × 10.0
fusion_weight = edge_magnitude / denom
             ≈ edge_magnitude / (edge_magnitude × 10)
             ≈ 1/10 = 0.1
```

**设计缺陷：**
- 当边缘特征在空间上相对均匀时，fusion_weight总是≈0.1
- 失去了"自适应"的意义

---

## 🔧 修复方案

### 修复 #1：移除fusion_weight削弱

**修改位置:** `edge_fusion.py` 第250-256行

**修复前:**
```python
edge_magnitude = combined_edge_resized.abs().mean(dim=1, keepdim=True)
denom = edge_magnitude.mean(dim=[2, 3], keepdim=True) * 10.0 + 1e-6
fusion_weight = torch.clamp(edge_magnitude / denom, 0.0, 1.0)

weighted_edge = combined_edge_resized * edge_attention * fusion_weight
```

**修复后:**
```python
# 🔧 只使用edge_attention控制融合，移除fusion_weight
weighted_edge = combined_edge_resized * edge_attention
```

**预期效果:**
```
修复前：weighted_edge.std = 0.0358 (5.8% of x.std)
修复后：weighted_edge.std ≈ 0.2-0.3 (30-50% of x.std)
```

---

### 修复 #2：增强诊断功能

**添加内容:**
1. **边缘贡献比:** `weighted_edge.std / x.std`
2. **输出范围检查:** 警告std>2.0或mean>1.0
3. **更详细的residual(x)统计**

**新诊断输出:**
```
🔍 [EdgeFusion诊断] Batch 100 [训练] 🔧已移除fusion_weight削弱
  输入x:           std=0.6138
  边缘特征:         std=?
  edge_attention:  mean=0.4631
  weighted_edge:   std=?
    → weighted_edge.std / x.std = ?% （边缘贡献比）
  fused:           std=?
  residual(x):     std=?
  输出output:      std=?
  [如果std>2.0或mean>1.0会显示警告]
```

---

## 📊 预期改进

### 修复前 vs 修复后对比

| 指标 | 修复前 | 预期修复后 | 改进 |
|------|--------|-----------|------|
| **weighted_edge.std** | 0.0358 | 0.2-0.3 | **8-10x** |
| **边缘贡献比** | 5.8% | 30-50% | **5-8x** |
| **output.mean** | 0.686 | <0.5 | 更接近0 |
| **output.std** | 1.214(验证) | <1.5 | 更接近1 |
| **mAP50** | 0.000029 | **>0.05** | **>1000x** |

---

## 🎯 成功标准

### 场景A: 完全成功 ✅
```
mAP50 > 0.15
  - 边缘特征确实有助于检测
  - EdgeFusion正常工作
  - 可以继续完整训练20 epochs
```

### 场景B: 部分成功 ⚠️
```
0.05 < mAP50 < 0.15
  - 边缘特征有一定帮助，但不如预期
  - 可能还需要调整：
    - edge_attention的计算
    - residual连接的强度
    - 或简化OptimizedGSCNN_edge
```

### 场景C: 仍然失败 ❌
```
mAP50 < 0.05
  - 边缘特征与检测特征严重不兼容
  - 或OptimizedGSCNN_edge输出有问题
  - 建议：考虑EdgeAware-Lite方案
```

---

## 🔬 技术分析

### 为什么过度削弱会导致mAP50≈0？

**完整影响链条:**

```
1. weighted_edge被削弱到5%
   ↓
2. fusion层主要传递x，边缘信息≈0
   ↓
3. EdgeFusion输出≈原始x（边缘增强失效）
   ↓
4. 但output的mean和std异常（0.77和1.21）
   ↓
5. 后续BatchNorm期望mean≈0, std≈1
   ↓
6. 分布不匹配导致特征逐层退化
   ↓
7. 检测头输入异常
   ↓
8. 预测框坐标/置信度全错
   ↓
9. mAP50 ≈ 0
```

### 为什么移除fusion_weight能解决问题？

**修复前的削弱链:**
```python
combined_edge (原始边缘)
  ↓ × edge_attention (≈0.46)
  ↓ × fusion_weight (≈0.1)
  = weighted_edge (≈0.046 = 4.6%)
```

**修复后:**
```python
combined_edge (原始边缘)
  ↓ × edge_attention (≈0.46)
  = weighted_edge (≈0.46 = 46%)
```

**提升:** 4.6% → 46% = **10倍提升**

---

## 🧪 验证步骤

### 1. 观察新的诊断输出

等待Batch 500或600时的诊断（当前训练继续）：

**关键指标：**
- `weighted_edge.std` 应该≈0.2-0.3（而不是0.036）
- `边缘贡献比` 应该≈30-50%（而不是5.8%）
- `output.std` 应该<1.5（而不是1.21）

### 2. 检查Epoch 2的mAP50

**判断标准：**
- ✅ mAP50 > 0.05：修复有效，继续观察
- ⚠️ 0.01 < mAP50 < 0.05：部分改善，可能需要进一步调整
- ❌ mAP50 < 0.01：问题仍然严重，需要其他方案

### 3. 对比完整5 epochs结果

```
修复前：
  Epoch 1: mAP50 = 0.000029

修复后（预期）：
  Epoch 1: mAP50 = ?
  Epoch 2: mAP50 = ?
  Epoch 5: mAP50 = ? (期望>0.10)
```

---

## 📝 已修复的所有Bug总结

| # | Bug | 位置 | 问题 | 修复 | 状态 |
|---|-----|------|------|------|------|
| 1 | 残差连接错误 | edge_fusion.py:262 | x被重复计算 | `self.residual(x)` | ✅ |
| 2 | dtype不匹配 | fourier_edge_generator.py:381 | float32 vs float16 | dtype转换 | ✅ |
| 3 | 验证时不生成特征 | model3.py:148 | self.training检查 | 移除检查 | ✅ |
| 4 | **边缘特征过度削弱** | **edge_fusion.py:250-256** | **3次削弱→4.6%** | **移除fusion_weight** | ✅ |

---

## 🎯 下一步

### 立即观察：
当前训练会继续，等待**下一个诊断输出（Batch 500或600）**

**重点关注：**
1. weighted_edge.std是否显著增加
2. 边缘贡献比是否提升到30%+
3. output的mean和std是否更合理
4. Epoch 2的mAP50是否有改善

### 如果成功（mAP50>0.10）：
继续完整训练20 epochs，对比YOLOv8n

### 如果部分成功（0.05-0.10）：
进一步调整edge_attention或residual权重

### 如果仍然失败（<0.05）：
考虑EdgeAware-Lite方案或深入分析OptimizedGSCNN_edge

---

**关键修复：移除fusion_weight削弱，让边缘特征贡献从5%提升到46%！**


## 🔍 诊断结果分析

### 发现的核心问题

#### 1. **边缘特征被过度削弱** ⭐⭐⭐⭐⭐

**诊断数据（修复前）:**
```
训练Batch 100:
  输入x:           std=0.6138
  weighted_edge:   std=0.0358  ← 只有x的5.8%！
  
验证Batch 100:
  输入x:           std=0.9297
  weighted_edge:   std=0.0360  ← 只有x的3.9%！
```

**原因：** 3次削弱
```python
weighted_edge = combined_edge × edge_attention × fusion_weight
#                                 ^^^^^^^^^^^^     ^^^^^^^^^^^^
#                                 ≈0.46            ≈0.1
# 有效贡献 = 0.46 × 0.1 = 4.6%
```

**影响：**
- 边缘特征贡献微乎其微
- fusion层主要在传递x，几乎没有使用边缘信息
- EdgeAware变成了"没有边缘增强的YOLOv8"

---

#### 2. **输出值范围异常** ⭐⭐⭐⭐

**诊断数据（修复前）:**
```
训练Batch 100:
  输出output:  mean=0.6860, std=0.8887  (应该 mean≈0, std≈1)

验证Batch 100:
  输出output:  mean=0.7671, std=1.2139, max=21.3125 ❌
```

**问题：**
- output的mean显著偏离0（应该≈0）
- output的std偏大（验证时1.21，应该≈1）
- max=21.3（远超正常范围，通常<10）

**影响：**
- 破坏后续BatchNorm的假设
- 检测头输入分布异常
- **导致mAP50≈0**

---

#### 3. **fusion_weight计算缺陷** ⭐⭐⭐

**诊断数据：**
```
fusion_weight: min=0.04, max=0.28, mean=0.1000  (每次都是0.1！)
```

**原因：**
```python
denom = edge_magnitude.mean() × 10.0
fusion_weight = edge_magnitude / denom
             ≈ edge_magnitude / (edge_magnitude × 10)
             ≈ 1/10 = 0.1
```

**设计缺陷：**
- 当边缘特征在空间上相对均匀时，fusion_weight总是≈0.1
- 失去了"自适应"的意义

---

## 🔧 修复方案

### 修复 #1：移除fusion_weight削弱

**修改位置:** `edge_fusion.py` 第250-256行

**修复前:**
```python
edge_magnitude = combined_edge_resized.abs().mean(dim=1, keepdim=True)
denom = edge_magnitude.mean(dim=[2, 3], keepdim=True) * 10.0 + 1e-6
fusion_weight = torch.clamp(edge_magnitude / denom, 0.0, 1.0)

weighted_edge = combined_edge_resized * edge_attention * fusion_weight
```

**修复后:**
```python
# 🔧 只使用edge_attention控制融合，移除fusion_weight
weighted_edge = combined_edge_resized * edge_attention
```

**预期效果:**
```
修复前：weighted_edge.std = 0.0358 (5.8% of x.std)
修复后：weighted_edge.std ≈ 0.2-0.3 (30-50% of x.std)
```

---

### 修复 #2：增强诊断功能

**添加内容:**
1. **边缘贡献比:** `weighted_edge.std / x.std`
2. **输出范围检查:** 警告std>2.0或mean>1.0
3. **更详细的residual(x)统计**

**新诊断输出:**
```
🔍 [EdgeFusion诊断] Batch 100 [训练] 🔧已移除fusion_weight削弱
  输入x:           std=0.6138
  边缘特征:         std=?
  edge_attention:  mean=0.4631
  weighted_edge:   std=?
    → weighted_edge.std / x.std = ?% （边缘贡献比）
  fused:           std=?
  residual(x):     std=?
  输出output:      std=?
  [如果std>2.0或mean>1.0会显示警告]
```

---

## 📊 预期改进

### 修复前 vs 修复后对比

| 指标 | 修复前 | 预期修复后 | 改进 |
|------|--------|-----------|------|
| **weighted_edge.std** | 0.0358 | 0.2-0.3 | **8-10x** |
| **边缘贡献比** | 5.8% | 30-50% | **5-8x** |
| **output.mean** | 0.686 | <0.5 | 更接近0 |
| **output.std** | 1.214(验证) | <1.5 | 更接近1 |
| **mAP50** | 0.000029 | **>0.05** | **>1000x** |

---

## 🎯 成功标准

### 场景A: 完全成功 ✅
```
mAP50 > 0.15
  - 边缘特征确实有助于检测
  - EdgeFusion正常工作
  - 可以继续完整训练20 epochs
```

### 场景B: 部分成功 ⚠️
```
0.05 < mAP50 < 0.15
  - 边缘特征有一定帮助，但不如预期
  - 可能还需要调整：
    - edge_attention的计算
    - residual连接的强度
    - 或简化OptimizedGSCNN_edge
```

### 场景C: 仍然失败 ❌
```
mAP50 < 0.05
  - 边缘特征与检测特征严重不兼容
  - 或OptimizedGSCNN_edge输出有问题
  - 建议：考虑EdgeAware-Lite方案
```

---

## 🔬 技术分析

### 为什么过度削弱会导致mAP50≈0？

**完整影响链条:**

```
1. weighted_edge被削弱到5%
   ↓
2. fusion层主要传递x，边缘信息≈0
   ↓
3. EdgeFusion输出≈原始x（边缘增强失效）
   ↓
4. 但output的mean和std异常（0.77和1.21）
   ↓
5. 后续BatchNorm期望mean≈0, std≈1
   ↓
6. 分布不匹配导致特征逐层退化
   ↓
7. 检测头输入异常
   ↓
8. 预测框坐标/置信度全错
   ↓
9. mAP50 ≈ 0
```

### 为什么移除fusion_weight能解决问题？

**修复前的削弱链:**
```python
combined_edge (原始边缘)
  ↓ × edge_attention (≈0.46)
  ↓ × fusion_weight (≈0.1)
  = weighted_edge (≈0.046 = 4.6%)
```

**修复后:**
```python
combined_edge (原始边缘)
  ↓ × edge_attention (≈0.46)
  = weighted_edge (≈0.46 = 46%)
```

**提升:** 4.6% → 46% = **10倍提升**

---

## 🧪 验证步骤

### 1. 观察新的诊断输出

等待Batch 500或600时的诊断（当前训练继续）：

**关键指标：**
- `weighted_edge.std` 应该≈0.2-0.3（而不是0.036）
- `边缘贡献比` 应该≈30-50%（而不是5.8%）
- `output.std` 应该<1.5（而不是1.21）

### 2. 检查Epoch 2的mAP50

**判断标准：**
- ✅ mAP50 > 0.05：修复有效，继续观察
- ⚠️ 0.01 < mAP50 < 0.05：部分改善，可能需要进一步调整
- ❌ mAP50 < 0.01：问题仍然严重，需要其他方案

### 3. 对比完整5 epochs结果

```
修复前：
  Epoch 1: mAP50 = 0.000029

修复后（预期）：
  Epoch 1: mAP50 = ?
  Epoch 2: mAP50 = ?
  Epoch 5: mAP50 = ? (期望>0.10)
```

---

## 📝 已修复的所有Bug总结

| # | Bug | 位置 | 问题 | 修复 | 状态 |
|---|-----|------|------|------|------|
| 1 | 残差连接错误 | edge_fusion.py:262 | x被重复计算 | `self.residual(x)` | ✅ |
| 2 | dtype不匹配 | fourier_edge_generator.py:381 | float32 vs float16 | dtype转换 | ✅ |
| 3 | 验证时不生成特征 | model3.py:148 | self.training检查 | 移除检查 | ✅ |
| 4 | **边缘特征过度削弱** | **edge_fusion.py:250-256** | **3次削弱→4.6%** | **移除fusion_weight** | ✅ |

---

## 🎯 下一步

### 立即观察：
当前训练会继续，等待**下一个诊断输出（Batch 500或600）**

**重点关注：**
1. weighted_edge.std是否显著增加
2. 边缘贡献比是否提升到30%+
3. output的mean和std是否更合理
4. Epoch 2的mAP50是否有改善

### 如果成功（mAP50>0.10）：
继续完整训练20 epochs，对比YOLOv8n

### 如果部分成功（0.05-0.10）：
进一步调整edge_attention或residual权重

### 如果仍然失败（<0.05）：
考虑EdgeAware-Lite方案或深入分析OptimizedGSCNN_edge

---

**关键修复：移除fusion_weight削弱，让边缘特征贡献从5%提升到46%！**


## 🔍 诊断结果分析

### 发现的核心问题

#### 1. **边缘特征被过度削弱** ⭐⭐⭐⭐⭐

**诊断数据（修复前）:**
```
训练Batch 100:
  输入x:           std=0.6138
  weighted_edge:   std=0.0358  ← 只有x的5.8%！
  
验证Batch 100:
  输入x:           std=0.9297
  weighted_edge:   std=0.0360  ← 只有x的3.9%！
```

**原因：** 3次削弱
```python
weighted_edge = combined_edge × edge_attention × fusion_weight
#                                 ^^^^^^^^^^^^     ^^^^^^^^^^^^
#                                 ≈0.46            ≈0.1
# 有效贡献 = 0.46 × 0.1 = 4.6%
```

**影响：**
- 边缘特征贡献微乎其微
- fusion层主要在传递x，几乎没有使用边缘信息
- EdgeAware变成了"没有边缘增强的YOLOv8"

---

#### 2. **输出值范围异常** ⭐⭐⭐⭐

**诊断数据（修复前）:**
```
训练Batch 100:
  输出output:  mean=0.6860, std=0.8887  (应该 mean≈0, std≈1)

验证Batch 100:
  输出output:  mean=0.7671, std=1.2139, max=21.3125 ❌
```

**问题：**
- output的mean显著偏离0（应该≈0）
- output的std偏大（验证时1.21，应该≈1）
- max=21.3（远超正常范围，通常<10）

**影响：**
- 破坏后续BatchNorm的假设
- 检测头输入分布异常
- **导致mAP50≈0**

---

#### 3. **fusion_weight计算缺陷** ⭐⭐⭐

**诊断数据：**
```
fusion_weight: min=0.04, max=0.28, mean=0.1000  (每次都是0.1！)
```

**原因：**
```python
denom = edge_magnitude.mean() × 10.0
fusion_weight = edge_magnitude / denom
             ≈ edge_magnitude / (edge_magnitude × 10)
             ≈ 1/10 = 0.1
```

**设计缺陷：**
- 当边缘特征在空间上相对均匀时，fusion_weight总是≈0.1
- 失去了"自适应"的意义

---

## 🔧 修复方案

### 修复 #1：移除fusion_weight削弱

**修改位置:** `edge_fusion.py` 第250-256行

**修复前:**
```python
edge_magnitude = combined_edge_resized.abs().mean(dim=1, keepdim=True)
denom = edge_magnitude.mean(dim=[2, 3], keepdim=True) * 10.0 + 1e-6
fusion_weight = torch.clamp(edge_magnitude / denom, 0.0, 1.0)

weighted_edge = combined_edge_resized * edge_attention * fusion_weight
```

**修复后:**
```python
# 🔧 只使用edge_attention控制融合，移除fusion_weight
weighted_edge = combined_edge_resized * edge_attention
```

**预期效果:**
```
修复前：weighted_edge.std = 0.0358 (5.8% of x.std)
修复后：weighted_edge.std ≈ 0.2-0.3 (30-50% of x.std)
```

---

### 修复 #2：增强诊断功能

**添加内容:**
1. **边缘贡献比:** `weighted_edge.std / x.std`
2. **输出范围检查:** 警告std>2.0或mean>1.0
3. **更详细的residual(x)统计**

**新诊断输出:**
```
🔍 [EdgeFusion诊断] Batch 100 [训练] 🔧已移除fusion_weight削弱
  输入x:           std=0.6138
  边缘特征:         std=?
  edge_attention:  mean=0.4631
  weighted_edge:   std=?
    → weighted_edge.std / x.std = ?% （边缘贡献比）
  fused:           std=?
  residual(x):     std=?
  输出output:      std=?
  [如果std>2.0或mean>1.0会显示警告]
```

---

## 📊 预期改进

### 修复前 vs 修复后对比

| 指标 | 修复前 | 预期修复后 | 改进 |
|------|--------|-----------|------|
| **weighted_edge.std** | 0.0358 | 0.2-0.3 | **8-10x** |
| **边缘贡献比** | 5.8% | 30-50% | **5-8x** |
| **output.mean** | 0.686 | <0.5 | 更接近0 |
| **output.std** | 1.214(验证) | <1.5 | 更接近1 |
| **mAP50** | 0.000029 | **>0.05** | **>1000x** |

---

## 🎯 成功标准

### 场景A: 完全成功 ✅
```
mAP50 > 0.15
  - 边缘特征确实有助于检测
  - EdgeFusion正常工作
  - 可以继续完整训练20 epochs
```

### 场景B: 部分成功 ⚠️
```
0.05 < mAP50 < 0.15
  - 边缘特征有一定帮助，但不如预期
  - 可能还需要调整：
    - edge_attention的计算
    - residual连接的强度
    - 或简化OptimizedGSCNN_edge
```

### 场景C: 仍然失败 ❌
```
mAP50 < 0.05
  - 边缘特征与检测特征严重不兼容
  - 或OptimizedGSCNN_edge输出有问题
  - 建议：考虑EdgeAware-Lite方案
```

---

## 🔬 技术分析

### 为什么过度削弱会导致mAP50≈0？

**完整影响链条:**

```
1. weighted_edge被削弱到5%
   ↓
2. fusion层主要传递x，边缘信息≈0
   ↓
3. EdgeFusion输出≈原始x（边缘增强失效）
   ↓
4. 但output的mean和std异常（0.77和1.21）
   ↓
5. 后续BatchNorm期望mean≈0, std≈1
   ↓
6. 分布不匹配导致特征逐层退化
   ↓
7. 检测头输入异常
   ↓
8. 预测框坐标/置信度全错
   ↓
9. mAP50 ≈ 0
```

### 为什么移除fusion_weight能解决问题？

**修复前的削弱链:**
```python
combined_edge (原始边缘)
  ↓ × edge_attention (≈0.46)
  ↓ × fusion_weight (≈0.1)
  = weighted_edge (≈0.046 = 4.6%)
```

**修复后:**
```python
combined_edge (原始边缘)
  ↓ × edge_attention (≈0.46)
  = weighted_edge (≈0.46 = 46%)
```

**提升:** 4.6% → 46% = **10倍提升**

---

## 🧪 验证步骤

### 1. 观察新的诊断输出

等待Batch 500或600时的诊断（当前训练继续）：

**关键指标：**
- `weighted_edge.std` 应该≈0.2-0.3（而不是0.036）
- `边缘贡献比` 应该≈30-50%（而不是5.8%）
- `output.std` 应该<1.5（而不是1.21）

### 2. 检查Epoch 2的mAP50

**判断标准：**
- ✅ mAP50 > 0.05：修复有效，继续观察
- ⚠️ 0.01 < mAP50 < 0.05：部分改善，可能需要进一步调整
- ❌ mAP50 < 0.01：问题仍然严重，需要其他方案

### 3. 对比完整5 epochs结果

```
修复前：
  Epoch 1: mAP50 = 0.000029

修复后（预期）：
  Epoch 1: mAP50 = ?
  Epoch 2: mAP50 = ?
  Epoch 5: mAP50 = ? (期望>0.10)
```

---

## 📝 已修复的所有Bug总结

| # | Bug | 位置 | 问题 | 修复 | 状态 |
|---|-----|------|------|------|------|
| 1 | 残差连接错误 | edge_fusion.py:262 | x被重复计算 | `self.residual(x)` | ✅ |
| 2 | dtype不匹配 | fourier_edge_generator.py:381 | float32 vs float16 | dtype转换 | ✅ |
| 3 | 验证时不生成特征 | model3.py:148 | self.training检查 | 移除检查 | ✅ |
| 4 | **边缘特征过度削弱** | **edge_fusion.py:250-256** | **3次削弱→4.6%** | **移除fusion_weight** | ✅ |

---

## 🎯 下一步

### 立即观察：
当前训练会继续，等待**下一个诊断输出（Batch 500或600）**

**重点关注：**
1. weighted_edge.std是否显著增加
2. 边缘贡献比是否提升到30%+
3. output的mean和std是否更合理
4. Epoch 2的mAP50是否有改善

### 如果成功（mAP50>0.10）：
继续完整训练20 epochs，对比YOLOv8n

### 如果部分成功（0.05-0.10）：
进一步调整edge_attention或residual权重

### 如果仍然失败（<0.05）：
考虑EdgeAware-Lite方案或深入分析OptimizedGSCNN_edge

---

**关键修复：移除fusion_weight削弱，让边缘特征贡献从5%提升到46%！**

