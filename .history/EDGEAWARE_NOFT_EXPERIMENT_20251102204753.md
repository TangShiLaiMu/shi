# EdgeAware-NoFT 实验说明

## 🎯 实验目的

通过移除傅里叶分支，单独验证**边缘特征融合**是否真的有效。

## 📊 模型对比

| 模型 | OptimizedGSCNN | EdgeFusion | FourierFitting | FTInfer | 总参数 |
|------|---------------|------------|----------------|---------|--------|
| **YOLOv8n** | ❌ | ❌ | ❌ | ❌ | 3.2M |
| **EdgeAware-NoFT** ⭐ | ✅ (26M) | ✅ (2.9M) | ❌ | ❌ | ~30M |
| **EdgeAware-Full** | ✅ (26M) | ✅ (2.9M) | ✅ (0.55M) | ✅ (8K) | 33.7M |

## 🔬 实验假设

### 假设1: 傅里叶分支是罪魁祸首 ⭐⭐⭐⭐⭐
**如果成立：**
- EdgeAware-NoFT 的 mAP50 应该显著 > YOLOv8n (0.36)
- 说明边缘特征是有效的，问题在于FTInfer没有loss信号

**验证方法：**
- EdgeAware-NoFT mAP50 > 0.40 → 假设成立
- 下一步：给FTInfer添加loss，恢复完整EdgeAware

### 假设2: EdgeFusion本身就有问题 ⭐⭐⭐⭐
**如果成立：**
- EdgeAware-NoFT 的 mAP50 仍然 < YOLOv8n (0.36)
- 说明问题在于：
  - EdgeFusion的动态通道适配器未被训练
  - 全局状态管理(global_state)不稳定
  - 边缘特征与检测特征语义不匹配

**验证方法：**
- EdgeAware-NoFT mAP50 < 0.36 → 假设成立
- 下一步：修复EdgeFusion或完全移除边缘模块

### 假设3: OptimizedGSCNN_edge太重 ⭐⭐⭐
**如果成立：**
- EdgeAware-NoFT 训练速度慢（>2.5分钟/epoch）
- 早期过拟合（<10 epochs）
- mAP50曲线先升后降

**验证方法：**
- 对比训练曲线和速度
- 如果成立，下一步：用轻量级边缘模块替换

## 📋 运行步骤

### 1. 检查配置文件
```bash
cat ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml
```

### 2. 训练模型
```bash
python train_edgeaware_noFT.py
```

### 3. 监控训练
```bash
# 查看实时日志
tail -f runs/detect/edgeaware_noFT/results.txt

# 检查关键指标
- Instances: 应该在10-25之间（正常）
- box_loss: 应该逐渐下降
- cls_loss: 应该逐渐下降
- mAP50: 前5 epochs应该快速上升
```

## 📊 预期结果

### 场景A: 边缘特征有效 ✅
```
Epoch 5:  mAP50 = 0.40+
Epoch 10: mAP50 = 0.45+
Epoch 20: mAP50 = 0.48+
```
**结论：** 傅里叶分支确实是问题，边缘特征有效！
**下一步：** 给FTInfer添加loss函数

### 场景B: 边缘特征无效 ❌
```
Epoch 5:  mAP50 = 0.30-0.35
Epoch 10: mAP50 = 0.35-0.38
Epoch 20: mAP50 = 0.30 (过拟合)
```
**结论：** 问题在EdgeFusion或OptimizedGSCNN_edge
**下一步：** 修复EdgeFusion或使用轻量级边缘模块

### 场景C: 边缘特征有害但可控 ⚠️
```
Epoch 5:  mAP50 = 0.35-0.38
Epoch 10: mAP50 = 0.38-0.40
Epoch 20: mAP50 = 0.35 (轻微过拟合)
```
**结论：** 边缘特征有帮助但参数太多导致过拟合
**下一步：** 简化OptimizedGSCNN_edge或增加正则化

## 🔍 关键问题诊断

### 如果 Instances 很低 (1-6)
**问题：** 数据集或Assigner问题（与EdgeAware无关）
**已知：** 数据集平均每张图3.5个目标，Instances低是正常的

### 如果 box_loss/dfl_loss 为零
**问题：** stride未正确初始化
**解决：** 已在tasks.py中修复

### 如果 cls_loss 爆炸 (>1000)
**问题：** 正负样本分配失败
**解决：** 使用官方loss.py和tal.py

### 如果训练非常慢
**问题：** OptimizedGSCNN_edge太重（26M参数）
**解决：** 考虑EdgeAware-Lite版本

## 🎯 决策树

```
训练EdgeAware-NoFT
    ↓
mAP50 > 0.40？
    ├─ YES → 边缘特征有效 ✅
    │         ├─ 给FTInfer添加loss
    │         └─ 恢复完整EdgeAware
    │
    └─ NO → 边缘特征有问题 ❌
              ├─ 检查EdgeFusion
              ├─ 简化OptimizedGSCNN_edge
              └─ 或使用EdgeAware-Lite
```

## 📝 记录模板

```
EdgeAware-NoFT 训练结果
========================
日期: ____
GPU: ____

训练速度:
  - 分钟/epoch: ____
  - 相比YOLOv8n: ____ (快/慢)

关键指标:
  - Epoch 5  mAP50: ____
  - Epoch 10 mAP50: ____
  - Epoch 20 mAP50: ____
  - 最佳 mAP50: ____ (Epoch ___)

是否过拟合:
  - 训练集loss持续下降？ ____
  - 验证集mAP先升后降？ ____

结论:
  [ ] 场景A: 边缘特征有效
  [ ] 场景B: 边缘特征无效
  [ ] 场景C: 边缘特征有害但可控

下一步:
  ____
```

## 🚀 快速开始

```bash
# 创建配置（已完成）
✅ ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml

# 训练模型
python train_edgeaware_noFT.py

# 查看结果
tensorboard --logdir runs/detect/edgeaware_noFT
```


## 🎯 实验目的

通过移除傅里叶分支，单独验证**边缘特征融合**是否真的有效。

## 📊 模型对比

| 模型 | OptimizedGSCNN | EdgeFusion | FourierFitting | FTInfer | 总参数 |
|------|---------------|------------|----------------|---------|--------|
| **YOLOv8n** | ❌ | ❌ | ❌ | ❌ | 3.2M |
| **EdgeAware-NoFT** ⭐ | ✅ (26M) | ✅ (2.9M) | ❌ | ❌ | ~30M |
| **EdgeAware-Full** | ✅ (26M) | ✅ (2.9M) | ✅ (0.55M) | ✅ (8K) | 33.7M |

## 🔬 实验假设

### 假设1: 傅里叶分支是罪魁祸首 ⭐⭐⭐⭐⭐
**如果成立：**
- EdgeAware-NoFT 的 mAP50 应该显著 > YOLOv8n (0.36)
- 说明边缘特征是有效的，问题在于FTInfer没有loss信号

**验证方法：**
- EdgeAware-NoFT mAP50 > 0.40 → 假设成立
- 下一步：给FTInfer添加loss，恢复完整EdgeAware

### 假设2: EdgeFusion本身就有问题 ⭐⭐⭐⭐
**如果成立：**
- EdgeAware-NoFT 的 mAP50 仍然 < YOLOv8n (0.36)
- 说明问题在于：
  - EdgeFusion的动态通道适配器未被训练
  - 全局状态管理(global_state)不稳定
  - 边缘特征与检测特征语义不匹配

**验证方法：**
- EdgeAware-NoFT mAP50 < 0.36 → 假设成立
- 下一步：修复EdgeFusion或完全移除边缘模块

### 假设3: OptimizedGSCNN_edge太重 ⭐⭐⭐
**如果成立：**
- EdgeAware-NoFT 训练速度慢（>2.5分钟/epoch）
- 早期过拟合（<10 epochs）
- mAP50曲线先升后降

**验证方法：**
- 对比训练曲线和速度
- 如果成立，下一步：用轻量级边缘模块替换

## 📋 运行步骤

### 1. 检查配置文件
```bash
cat ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml
```

### 2. 训练模型
```bash
python train_edgeaware_noFT.py
```

### 3. 监控训练
```bash
# 查看实时日志
tail -f runs/detect/edgeaware_noFT/results.txt

# 检查关键指标
- Instances: 应该在10-25之间（正常）
- box_loss: 应该逐渐下降
- cls_loss: 应该逐渐下降
- mAP50: 前5 epochs应该快速上升
```

## 📊 预期结果

### 场景A: 边缘特征有效 ✅
```
Epoch 5:  mAP50 = 0.40+
Epoch 10: mAP50 = 0.45+
Epoch 20: mAP50 = 0.48+
```
**结论：** 傅里叶分支确实是问题，边缘特征有效！
**下一步：** 给FTInfer添加loss函数

### 场景B: 边缘特征无效 ❌
```
Epoch 5:  mAP50 = 0.30-0.35
Epoch 10: mAP50 = 0.35-0.38
Epoch 20: mAP50 = 0.30 (过拟合)
```
**结论：** 问题在EdgeFusion或OptimizedGSCNN_edge
**下一步：** 修复EdgeFusion或使用轻量级边缘模块

### 场景C: 边缘特征有害但可控 ⚠️
```
Epoch 5:  mAP50 = 0.35-0.38
Epoch 10: mAP50 = 0.38-0.40
Epoch 20: mAP50 = 0.35 (轻微过拟合)
```
**结论：** 边缘特征有帮助但参数太多导致过拟合
**下一步：** 简化OptimizedGSCNN_edge或增加正则化

## 🔍 关键问题诊断

### 如果 Instances 很低 (1-6)
**问题：** 数据集或Assigner问题（与EdgeAware无关）
**已知：** 数据集平均每张图3.5个目标，Instances低是正常的

### 如果 box_loss/dfl_loss 为零
**问题：** stride未正确初始化
**解决：** 已在tasks.py中修复

### 如果 cls_loss 爆炸 (>1000)
**问题：** 正负样本分配失败
**解决：** 使用官方loss.py和tal.py

### 如果训练非常慢
**问题：** OptimizedGSCNN_edge太重（26M参数）
**解决：** 考虑EdgeAware-Lite版本

## 🎯 决策树

```
训练EdgeAware-NoFT
    ↓
mAP50 > 0.40？
    ├─ YES → 边缘特征有效 ✅
    │         ├─ 给FTInfer添加loss
    │         └─ 恢复完整EdgeAware
    │
    └─ NO → 边缘特征有问题 ❌
              ├─ 检查EdgeFusion
              ├─ 简化OptimizedGSCNN_edge
              └─ 或使用EdgeAware-Lite
```

## 📝 记录模板

```
EdgeAware-NoFT 训练结果
========================
日期: ____
GPU: ____

训练速度:
  - 分钟/epoch: ____
  - 相比YOLOv8n: ____ (快/慢)

关键指标:
  - Epoch 5  mAP50: ____
  - Epoch 10 mAP50: ____
  - Epoch 20 mAP50: ____
  - 最佳 mAP50: ____ (Epoch ___)

是否过拟合:
  - 训练集loss持续下降？ ____
  - 验证集mAP先升后降？ ____

结论:
  [ ] 场景A: 边缘特征有效
  [ ] 场景B: 边缘特征无效
  [ ] 场景C: 边缘特征有害但可控

下一步:
  ____
```

## 🚀 快速开始

```bash
# 创建配置（已完成）
✅ ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml

# 训练模型
python train_edgeaware_noFT.py

# 查看结果
tensorboard --logdir runs/detect/edgeaware_noFT
```


## 🎯 实验目的

通过移除傅里叶分支，单独验证**边缘特征融合**是否真的有效。

## 📊 模型对比

| 模型 | OptimizedGSCNN | EdgeFusion | FourierFitting | FTInfer | 总参数 |
|------|---------------|------------|----------------|---------|--------|
| **YOLOv8n** | ❌ | ❌ | ❌ | ❌ | 3.2M |
| **EdgeAware-NoFT** ⭐ | ✅ (26M) | ✅ (2.9M) | ❌ | ❌ | ~30M |
| **EdgeAware-Full** | ✅ (26M) | ✅ (2.9M) | ✅ (0.55M) | ✅ (8K) | 33.7M |

## 🔬 实验假设

### 假设1: 傅里叶分支是罪魁祸首 ⭐⭐⭐⭐⭐
**如果成立：**
- EdgeAware-NoFT 的 mAP50 应该显著 > YOLOv8n (0.36)
- 说明边缘特征是有效的，问题在于FTInfer没有loss信号

**验证方法：**
- EdgeAware-NoFT mAP50 > 0.40 → 假设成立
- 下一步：给FTInfer添加loss，恢复完整EdgeAware

### 假设2: EdgeFusion本身就有问题 ⭐⭐⭐⭐
**如果成立：**
- EdgeAware-NoFT 的 mAP50 仍然 < YOLOv8n (0.36)
- 说明问题在于：
  - EdgeFusion的动态通道适配器未被训练
  - 全局状态管理(global_state)不稳定
  - 边缘特征与检测特征语义不匹配

**验证方法：**
- EdgeAware-NoFT mAP50 < 0.36 → 假设成立
- 下一步：修复EdgeFusion或完全移除边缘模块

### 假设3: OptimizedGSCNN_edge太重 ⭐⭐⭐
**如果成立：**
- EdgeAware-NoFT 训练速度慢（>2.5分钟/epoch）
- 早期过拟合（<10 epochs）
- mAP50曲线先升后降

**验证方法：**
- 对比训练曲线和速度
- 如果成立，下一步：用轻量级边缘模块替换

## 📋 运行步骤

### 1. 检查配置文件
```bash
cat ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml
```

### 2. 训练模型
```bash
python train_edgeaware_noFT.py
```

### 3. 监控训练
```bash
# 查看实时日志
tail -f runs/detect/edgeaware_noFT/results.txt

# 检查关键指标
- Instances: 应该在10-25之间（正常）
- box_loss: 应该逐渐下降
- cls_loss: 应该逐渐下降
- mAP50: 前5 epochs应该快速上升
```

## 📊 预期结果

### 场景A: 边缘特征有效 ✅
```
Epoch 5:  mAP50 = 0.40+
Epoch 10: mAP50 = 0.45+
Epoch 20: mAP50 = 0.48+
```
**结论：** 傅里叶分支确实是问题，边缘特征有效！
**下一步：** 给FTInfer添加loss函数

### 场景B: 边缘特征无效 ❌
```
Epoch 5:  mAP50 = 0.30-0.35
Epoch 10: mAP50 = 0.35-0.38
Epoch 20: mAP50 = 0.30 (过拟合)
```
**结论：** 问题在EdgeFusion或OptimizedGSCNN_edge
**下一步：** 修复EdgeFusion或使用轻量级边缘模块

### 场景C: 边缘特征有害但可控 ⚠️
```
Epoch 5:  mAP50 = 0.35-0.38
Epoch 10: mAP50 = 0.38-0.40
Epoch 20: mAP50 = 0.35 (轻微过拟合)
```
**结论：** 边缘特征有帮助但参数太多导致过拟合
**下一步：** 简化OptimizedGSCNN_edge或增加正则化

## 🔍 关键问题诊断

### 如果 Instances 很低 (1-6)
**问题：** 数据集或Assigner问题（与EdgeAware无关）
**已知：** 数据集平均每张图3.5个目标，Instances低是正常的

### 如果 box_loss/dfl_loss 为零
**问题：** stride未正确初始化
**解决：** 已在tasks.py中修复

### 如果 cls_loss 爆炸 (>1000)
**问题：** 正负样本分配失败
**解决：** 使用官方loss.py和tal.py

### 如果训练非常慢
**问题：** OptimizedGSCNN_edge太重（26M参数）
**解决：** 考虑EdgeAware-Lite版本

## 🎯 决策树

```
训练EdgeAware-NoFT
    ↓
mAP50 > 0.40？
    ├─ YES → 边缘特征有效 ✅
    │         ├─ 给FTInfer添加loss
    │         └─ 恢复完整EdgeAware
    │
    └─ NO → 边缘特征有问题 ❌
              ├─ 检查EdgeFusion
              ├─ 简化OptimizedGSCNN_edge
              └─ 或使用EdgeAware-Lite
```

## 📝 记录模板

```
EdgeAware-NoFT 训练结果
========================
日期: ____
GPU: ____

训练速度:
  - 分钟/epoch: ____
  - 相比YOLOv8n: ____ (快/慢)

关键指标:
  - Epoch 5  mAP50: ____
  - Epoch 10 mAP50: ____
  - Epoch 20 mAP50: ____
  - 最佳 mAP50: ____ (Epoch ___)

是否过拟合:
  - 训练集loss持续下降？ ____
  - 验证集mAP先升后降？ ____

结论:
  [ ] 场景A: 边缘特征有效
  [ ] 场景B: 边缘特征无效
  [ ] 场景C: 边缘特征有害但可控

下一步:
  ____
```

## 🚀 快速开始

```bash
# 创建配置（已完成）
✅ ultralytics/cfg/models/v8/yolov8-EdgeAware-NoFT.yaml

# 训练模型
python train_edgeaware_noFT.py

# 查看结果
tensorboard --logdir runs/detect/edgeaware_noFT
```

