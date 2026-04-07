# 🔧 双检测头支持说明

## 📋 概述

EdgeAware 模型使用**双检测头架构**：
1. **Detect 头** - 标准的 YOLOv8 检测头，输出边界框
2. **FTInfer 头** - 傅里叶变换推理头，输出形状系数

两个头各自输出 3 个尺度的特征，总共 6 个输出。

## 🎯 工作原理

### 1. Forward Pass (前向传播)

在 `DetectionModel.forward()` 中：

```python
def forward(self, x, *args, **kwargs):
    if self.training:
        # 训练模式：返回所有检测头的原始输出
        # Detect: 3个输出 [P3, P4, P5]
        # FTInfer: 3个输出 [P3, P4, P5]
        # 总共: 6个输出
        return [detect_p3, detect_p4, detect_p5, ftinfer_p3, ftinfer_p4, ftinfer_p5]
    else:
        # 推理模式：只返回Detect头的输出
        return detect_outputs
```

### 2. Loss Calculation (损失计算)

在 `DetectionModel.loss()` 中，我们添加了**双检测头过滤逻辑**：

```python
# 🔧 双检测头修复: 如果有6个输出(Detect+FTInfer各3个尺度)，只使用前3个(Detect)
# EdgeAware模型会有两个检测头：Detect (3个尺度) + FTInfer (3个尺度)
# 标准的 v8DetectionLoss 只需要处理 Detect 头的输出
if isinstance(raw_preds_for_loss, list) and len(raw_preds_for_loss) == 6:
    # 检查是否确实是双检测头场景（通过检查模型是否有两个检测头）
    detect_modules = [m for m in self.model.modules() if m.__class__.__name__ in ('Detect', 'FTInfer')]
    if len(detect_modules) >= 2:
        print("⚠️  检测到双检测头模型(Detect+FTInfer)，只使用前3个输出(Detect头)计算loss")
        raw_preds_for_loss = raw_preds_for_loss[:3]
```

**关键点：**
- ✅ 检测到 6 个输出时，自动判断是否为双检测头
- ✅ 通过检查模型是否有 `Detect` 和 `FTInfer` 模块来确认
- ✅ 只将前 3 个输出（Detect 头）传递给官方的 `v8DetectionLoss`
- ✅ 后 3 个输出（FTInfer 头）被自动过滤掉

### 3. 兼容性

这个实现确保：
1. ✅ **纯 YOLOv8n** - 只有 3 个输出，直接传递给 loss
2. ✅ **EdgeAware** - 有 6 个输出，自动过滤为 3 个
3. ✅ **官方 loss.py** - 使用官方的正负样本分配逻辑
4. ✅ **自定义模块** - EdgeAware 的自定义模块完全保留

## 📝 使用示例

### 训练纯 YOLOv8n

```python
from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8n.yaml')
results = model.train(
    data='datasets/safe_vanilla.yaml',
    epochs=100,
    batch=16,
)
```

**预期行为：**
- 3 个输出从 Detect 头
- 直接传递给 `v8DetectionLoss`
- 不会触发双检测头过滤

### 训练 EdgeAware（双检测头）

```python
from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
results = model.train(
    data='datasets/safe.yaml',  # 包含 ft_coef 配置
    epochs=100,
    batch=4,
)
```

**预期行为：**
- 6 个输出：Detect (3) + FTInfer (3)
- 自动检测到双检测头
- 只将前 3 个（Detect）传递给 `v8DetectionLoss`
- 训练日志会显示：`⚠️  检测到双检测头模型(Detect+FTInfer)，只使用前3个输出(Detect头)计算loss`

## 🔍 验证方法

### 方法 1：检查训练日志

运行 EdgeAware 训练时，应该看到：

```
Epoch GPU_mem box_loss cls_loss dfl_loss Instances Size
⚠️  检测到双检测头模型(Detect+FTInfer)，只使用前3个输出(Detect头)计算loss
1/100 10.2G   1.452    0.892    1.234    156       640
```

### 方法 2：使用诊断脚本

```python
from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')

# 检查模型结构
detect_modules = [m for m in model.model.modules() 
                  if m.__class__.__name__ in ('Detect', 'FTInfer')]
print(f"检测头数量: {len(detect_modules)}")
for i, m in enumerate(detect_modules):
    print(f"  头 {i}: {m.__class__.__name__}")

# 检查前向传播输出
import torch
dummy_input = torch.randn(1, 3, 640, 640)
model.model.train()
outputs = model.model(dummy_input)
print(f"训练模式输出数量: {len(outputs)}")

model.model.eval()
outputs = model.model(dummy_input)
print(f"推理模式输出: {type(outputs)}")
```

**预期输出：**
```
检测头数量: 2
  头 0: Detect
  头 1: FTInfer
训练模式输出数量: 6
推理模式输出: <class 'tuple'>
```

## 🎛️ 自定义 FTInfer 损失（可选）

如果将来需要为 FTInfer 头添加自定义损失，可以这样做：

### 方法 1：在 `loss()` 中添加额外的损失

```python
def loss(self, batch, preds=None):
    # ... 现有代码 ...
    
    # 标准检测损失（只用Detect头的前3个输出）
    detection_loss = self.criterion(raw_preds_for_loss[:3], batch)
    
    # 🔧 可选：FTInfer头的自定义损失（后3个输出）
    if len(raw_preds_for_loss) == 6 and hasattr(self, 'ft_criterion'):
        ft_loss = self.ft_criterion(raw_preds_for_loss[3:], batch)
        total_loss = detection_loss[0] + ft_loss * self.ft_loss_weight
        return (total_loss,) + detection_loss[1:]
    
    return detection_loss
```

### 方法 2：创建自定义损失类

```python
class DualHeadLoss:
    def __init__(self, model):
        self.detect_loss = v8DetectionLoss(model)
        self.ft_loss = FourierTransformLoss(model)
        self.ft_weight = 0.5
    
    def __call__(self, preds, batch):
        # Detect 损失（前3个输出）
        detect_loss = self.detect_loss(preds[:3], batch)
        
        # FTInfer 损失（后3个输出）
        if len(preds) == 6:
            ft_loss = self.ft_loss(preds[3:], batch)
            total_loss = detect_loss[0] + self.ft_weight * ft_loss
            return (total_loss,) + detect_loss[1:]
        
        return detect_loss
```

然后在 `init_criterion()` 中：

```python
def init_criterion(self):
    # 检查是否是双检测头模型
    detect_modules = [m for m in self.model.modules() 
                      if m.__class__.__name__ in ('Detect', 'FTInfer')]
    
    if len(detect_modules) >= 2:
        return DualHeadLoss(self)
    else:
        return v8DetectionLoss(self)
```

## ⚠️ 注意事项

### 1. 官方 loss.py 和 tal.py

- ✅ **推荐**：使用官方版本（正负样本分配逻辑经过充分验证）
- ✅ **兼容**：双检测头过滤逻辑在 `tasks.py` 中，不影响官方 loss/tal
- ⚠️ **不要**：修改官方的 `v8DetectionLoss` 类

### 2. 模型输出顺序

- ⚠️ **必须保证**：Detect 头的输出在前 (indices 0-2)
- ⚠️ **必须保证**：FTInfer 头的输出在后 (indices 3-5)
- 这个顺序由 `yolov8-EdgeAware.yaml` 中的头定义顺序决定

### 3. 推理模式

- 在推理模式下，`forward()` 只返回 Detect 头的输出
- FTInfer 头的输出只在训练时使用（目前被过滤掉）
- 如果需要在推理时使用 FTInfer，需要修改 `forward()` 的推理逻辑

## 📊 预期训练效果

使用官方 loss + tal + 双检测头支持后：

| 指标 | 纯 YOLOv8n | EdgeAware（双检测头） |
|------|-----------|---------------------|
| Instances | 100-300 | 100-300 |
| box_loss (初始) | ~1.5 | ~1.5 |
| cls_loss (初始) | ~1.0 | ~1.0 |
| dfl_loss (初始) | ~1.5 | ~1.5 |
| 训练稳定性 | ✅ | ✅ |

如果 EdgeAware 的 Instances 很低（<10），说明：
1. ❌ 数据集标签有问题
2. ❌ 双检测头过滤逻辑没有生效
3. ❌ 缓存文件没有清理

## 🎉 总结

当前的实现：
1. ✅ **自动检测** - 根据输出数量和模型结构自动判断
2. ✅ **无缝兼容** - 纯 YOLOv8n 和 EdgeAware 都能正常工作
3. ✅ **官方逻辑** - 使用稳定的官方 loss 和 tal
4. ✅ **可扩展** - 将来可以轻松添加 FTInfer 的自定义损失

**关键代码位置：**
- 双检测头过滤：`ultralytics/nn/tasks.py` L725-733
- Forward 逻辑：`ultralytics/nn/tasks.py` (训练返回6个，推理返回Detect)
- Loss 初始化：`ultralytics/nn/tasks.py` L580 (使用官方 v8DetectionLoss)


## 📋 概述

EdgeAware 模型使用**双检测头架构**：
1. **Detect 头** - 标准的 YOLOv8 检测头，输出边界框
2. **FTInfer 头** - 傅里叶变换推理头，输出形状系数

两个头各自输出 3 个尺度的特征，总共 6 个输出。

## 🎯 工作原理

### 1. Forward Pass (前向传播)

在 `DetectionModel.forward()` 中：

```python
def forward(self, x, *args, **kwargs):
    if self.training:
        # 训练模式：返回所有检测头的原始输出
        # Detect: 3个输出 [P3, P4, P5]
        # FTInfer: 3个输出 [P3, P4, P5]
        # 总共: 6个输出
        return [detect_p3, detect_p4, detect_p5, ftinfer_p3, ftinfer_p4, ftinfer_p5]
    else:
        # 推理模式：只返回Detect头的输出
        return detect_outputs
```

### 2. Loss Calculation (损失计算)

在 `DetectionModel.loss()` 中，我们添加了**双检测头过滤逻辑**：

```python
# 🔧 双检测头修复: 如果有6个输出(Detect+FTInfer各3个尺度)，只使用前3个(Detect)
# EdgeAware模型会有两个检测头：Detect (3个尺度) + FTInfer (3个尺度)
# 标准的 v8DetectionLoss 只需要处理 Detect 头的输出
if isinstance(raw_preds_for_loss, list) and len(raw_preds_for_loss) == 6:
    # 检查是否确实是双检测头场景（通过检查模型是否有两个检测头）
    detect_modules = [m for m in self.model.modules() if m.__class__.__name__ in ('Detect', 'FTInfer')]
    if len(detect_modules) >= 2:
        print("⚠️  检测到双检测头模型(Detect+FTInfer)，只使用前3个输出(Detect头)计算loss")
        raw_preds_for_loss = raw_preds_for_loss[:3]
```

**关键点：**
- ✅ 检测到 6 个输出时，自动判断是否为双检测头
- ✅ 通过检查模型是否有 `Detect` 和 `FTInfer` 模块来确认
- ✅ 只将前 3 个输出（Detect 头）传递给官方的 `v8DetectionLoss`
- ✅ 后 3 个输出（FTInfer 头）被自动过滤掉

### 3. 兼容性

这个实现确保：
1. ✅ **纯 YOLOv8n** - 只有 3 个输出，直接传递给 loss
2. ✅ **EdgeAware** - 有 6 个输出，自动过滤为 3 个
3. ✅ **官方 loss.py** - 使用官方的正负样本分配逻辑
4. ✅ **自定义模块** - EdgeAware 的自定义模块完全保留

## 📝 使用示例

### 训练纯 YOLOv8n

```python
from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8n.yaml')
results = model.train(
    data='datasets/safe_vanilla.yaml',
    epochs=100,
    batch=16,
)
```

**预期行为：**
- 3 个输出从 Detect 头
- 直接传递给 `v8DetectionLoss`
- 不会触发双检测头过滤

### 训练 EdgeAware（双检测头）

```python
from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
results = model.train(
    data='datasets/safe.yaml',  # 包含 ft_coef 配置
    epochs=100,
    batch=4,
)
```

**预期行为：**
- 6 个输出：Detect (3) + FTInfer (3)
- 自动检测到双检测头
- 只将前 3 个（Detect）传递给 `v8DetectionLoss`
- 训练日志会显示：`⚠️  检测到双检测头模型(Detect+FTInfer)，只使用前3个输出(Detect头)计算loss`

## 🔍 验证方法

### 方法 1：检查训练日志

运行 EdgeAware 训练时，应该看到：

```
Epoch GPU_mem box_loss cls_loss dfl_loss Instances Size
⚠️  检测到双检测头模型(Detect+FTInfer)，只使用前3个输出(Detect头)计算loss
1/100 10.2G   1.452    0.892    1.234    156       640
```

### 方法 2：使用诊断脚本

```python
from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')

# 检查模型结构
detect_modules = [m for m in model.model.modules() 
                  if m.__class__.__name__ in ('Detect', 'FTInfer')]
print(f"检测头数量: {len(detect_modules)}")
for i, m in enumerate(detect_modules):
    print(f"  头 {i}: {m.__class__.__name__}")

# 检查前向传播输出
import torch
dummy_input = torch.randn(1, 3, 640, 640)
model.model.train()
outputs = model.model(dummy_input)
print(f"训练模式输出数量: {len(outputs)}")

model.model.eval()
outputs = model.model(dummy_input)
print(f"推理模式输出: {type(outputs)}")
```

**预期输出：**
```
检测头数量: 2
  头 0: Detect
  头 1: FTInfer
训练模式输出数量: 6
推理模式输出: <class 'tuple'>
```

## 🎛️ 自定义 FTInfer 损失（可选）

如果将来需要为 FTInfer 头添加自定义损失，可以这样做：

### 方法 1：在 `loss()` 中添加额外的损失

```python
def loss(self, batch, preds=None):
    # ... 现有代码 ...
    
    # 标准检测损失（只用Detect头的前3个输出）
    detection_loss = self.criterion(raw_preds_for_loss[:3], batch)
    
    # 🔧 可选：FTInfer头的自定义损失（后3个输出）
    if len(raw_preds_for_loss) == 6 and hasattr(self, 'ft_criterion'):
        ft_loss = self.ft_criterion(raw_preds_for_loss[3:], batch)
        total_loss = detection_loss[0] + ft_loss * self.ft_loss_weight
        return (total_loss,) + detection_loss[1:]
    
    return detection_loss
```

### 方法 2：创建自定义损失类

```python
class DualHeadLoss:
    def __init__(self, model):
        self.detect_loss = v8DetectionLoss(model)
        self.ft_loss = FourierTransformLoss(model)
        self.ft_weight = 0.5
    
    def __call__(self, preds, batch):
        # Detect 损失（前3个输出）
        detect_loss = self.detect_loss(preds[:3], batch)
        
        # FTInfer 损失（后3个输出）
        if len(preds) == 6:
            ft_loss = self.ft_loss(preds[3:], batch)
            total_loss = detect_loss[0] + self.ft_weight * ft_loss
            return (total_loss,) + detect_loss[1:]
        
        return detect_loss
```

然后在 `init_criterion()` 中：

```python
def init_criterion(self):
    # 检查是否是双检测头模型
    detect_modules = [m for m in self.model.modules() 
                      if m.__class__.__name__ in ('Detect', 'FTInfer')]
    
    if len(detect_modules) >= 2:
        return DualHeadLoss(self)
    else:
        return v8DetectionLoss(self)
```

## ⚠️ 注意事项

### 1. 官方 loss.py 和 tal.py

- ✅ **推荐**：使用官方版本（正负样本分配逻辑经过充分验证）
- ✅ **兼容**：双检测头过滤逻辑在 `tasks.py` 中，不影响官方 loss/tal
- ⚠️ **不要**：修改官方的 `v8DetectionLoss` 类

### 2. 模型输出顺序

- ⚠️ **必须保证**：Detect 头的输出在前 (indices 0-2)
- ⚠️ **必须保证**：FTInfer 头的输出在后 (indices 3-5)
- 这个顺序由 `yolov8-EdgeAware.yaml` 中的头定义顺序决定

### 3. 推理模式

- 在推理模式下，`forward()` 只返回 Detect 头的输出
- FTInfer 头的输出只在训练时使用（目前被过滤掉）
- 如果需要在推理时使用 FTInfer，需要修改 `forward()` 的推理逻辑

## 📊 预期训练效果

使用官方 loss + tal + 双检测头支持后：

| 指标 | 纯 YOLOv8n | EdgeAware（双检测头） |
|------|-----------|---------------------|
| Instances | 100-300 | 100-300 |
| box_loss (初始) | ~1.5 | ~1.5 |
| cls_loss (初始) | ~1.0 | ~1.0 |
| dfl_loss (初始) | ~1.5 | ~1.5 |
| 训练稳定性 | ✅ | ✅ |

如果 EdgeAware 的 Instances 很低（<10），说明：
1. ❌ 数据集标签有问题
2. ❌ 双检测头过滤逻辑没有生效
3. ❌ 缓存文件没有清理

## 🎉 总结

当前的实现：
1. ✅ **自动检测** - 根据输出数量和模型结构自动判断
2. ✅ **无缝兼容** - 纯 YOLOv8n 和 EdgeAware 都能正常工作
3. ✅ **官方逻辑** - 使用稳定的官方 loss 和 tal
4. ✅ **可扩展** - 将来可以轻松添加 FTInfer 的自定义损失

**关键代码位置：**
- 双检测头过滤：`ultralytics/nn/tasks.py` L725-733
- Forward 逻辑：`ultralytics/nn/tasks.py` (训练返回6个，推理返回Detect)
- Loss 初始化：`ultralytics/nn/tasks.py` L580 (使用官方 v8DetectionLoss)


## 📋 概述

EdgeAware 模型使用**双检测头架构**：
1. **Detect 头** - 标准的 YOLOv8 检测头，输出边界框
2. **FTInfer 头** - 傅里叶变换推理头，输出形状系数

两个头各自输出 3 个尺度的特征，总共 6 个输出。

## 🎯 工作原理

### 1. Forward Pass (前向传播)

在 `DetectionModel.forward()` 中：

```python
def forward(self, x, *args, **kwargs):
    if self.training:
        # 训练模式：返回所有检测头的原始输出
        # Detect: 3个输出 [P3, P4, P5]
        # FTInfer: 3个输出 [P3, P4, P5]
        # 总共: 6个输出
        return [detect_p3, detect_p4, detect_p5, ftinfer_p3, ftinfer_p4, ftinfer_p5]
    else:
        # 推理模式：只返回Detect头的输出
        return detect_outputs
```

### 2. Loss Calculation (损失计算)

在 `DetectionModel.loss()` 中，我们添加了**双检测头过滤逻辑**：

```python
# 🔧 双检测头修复: 如果有6个输出(Detect+FTInfer各3个尺度)，只使用前3个(Detect)
# EdgeAware模型会有两个检测头：Detect (3个尺度) + FTInfer (3个尺度)
# 标准的 v8DetectionLoss 只需要处理 Detect 头的输出
if isinstance(raw_preds_for_loss, list) and len(raw_preds_for_loss) == 6:
    # 检查是否确实是双检测头场景（通过检查模型是否有两个检测头）
    detect_modules = [m for m in self.model.modules() if m.__class__.__name__ in ('Detect', 'FTInfer')]
    if len(detect_modules) >= 2:
        print("⚠️  检测到双检测头模型(Detect+FTInfer)，只使用前3个输出(Detect头)计算loss")
        raw_preds_for_loss = raw_preds_for_loss[:3]
```

**关键点：**
- ✅ 检测到 6 个输出时，自动判断是否为双检测头
- ✅ 通过检查模型是否有 `Detect` 和 `FTInfer` 模块来确认
- ✅ 只将前 3 个输出（Detect 头）传递给官方的 `v8DetectionLoss`
- ✅ 后 3 个输出（FTInfer 头）被自动过滤掉

### 3. 兼容性

这个实现确保：
1. ✅ **纯 YOLOv8n** - 只有 3 个输出，直接传递给 loss
2. ✅ **EdgeAware** - 有 6 个输出，自动过滤为 3 个
3. ✅ **官方 loss.py** - 使用官方的正负样本分配逻辑
4. ✅ **自定义模块** - EdgeAware 的自定义模块完全保留

## 📝 使用示例

### 训练纯 YOLOv8n

```python
from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8n.yaml')
results = model.train(
    data='datasets/safe_vanilla.yaml',
    epochs=100,
    batch=16,
)
```

**预期行为：**
- 3 个输出从 Detect 头
- 直接传递给 `v8DetectionLoss`
- 不会触发双检测头过滤

### 训练 EdgeAware（双检测头）

```python
from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
results = model.train(
    data='datasets/safe.yaml',  # 包含 ft_coef 配置
    epochs=100,
    batch=4,
)
```

**预期行为：**
- 6 个输出：Detect (3) + FTInfer (3)
- 自动检测到双检测头
- 只将前 3 个（Detect）传递给 `v8DetectionLoss`
- 训练日志会显示：`⚠️  检测到双检测头模型(Detect+FTInfer)，只使用前3个输出(Detect头)计算loss`

## 🔍 验证方法

### 方法 1：检查训练日志

运行 EdgeAware 训练时，应该看到：

```
Epoch GPU_mem box_loss cls_loss dfl_loss Instances Size
⚠️  检测到双检测头模型(Detect+FTInfer)，只使用前3个输出(Detect头)计算loss
1/100 10.2G   1.452    0.892    1.234    156       640
```

### 方法 2：使用诊断脚本

```python
from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')

# 检查模型结构
detect_modules = [m for m in model.model.modules() 
                  if m.__class__.__name__ in ('Detect', 'FTInfer')]
print(f"检测头数量: {len(detect_modules)}")
for i, m in enumerate(detect_modules):
    print(f"  头 {i}: {m.__class__.__name__}")

# 检查前向传播输出
import torch
dummy_input = torch.randn(1, 3, 640, 640)
model.model.train()
outputs = model.model(dummy_input)
print(f"训练模式输出数量: {len(outputs)}")

model.model.eval()
outputs = model.model(dummy_input)
print(f"推理模式输出: {type(outputs)}")
```

**预期输出：**
```
检测头数量: 2
  头 0: Detect
  头 1: FTInfer
训练模式输出数量: 6
推理模式输出: <class 'tuple'>
```

## 🎛️ 自定义 FTInfer 损失（可选）

如果将来需要为 FTInfer 头添加自定义损失，可以这样做：

### 方法 1：在 `loss()` 中添加额外的损失

```python
def loss(self, batch, preds=None):
    # ... 现有代码 ...
    
    # 标准检测损失（只用Detect头的前3个输出）
    detection_loss = self.criterion(raw_preds_for_loss[:3], batch)
    
    # 🔧 可选：FTInfer头的自定义损失（后3个输出）
    if len(raw_preds_for_loss) == 6 and hasattr(self, 'ft_criterion'):
        ft_loss = self.ft_criterion(raw_preds_for_loss[3:], batch)
        total_loss = detection_loss[0] + ft_loss * self.ft_loss_weight
        return (total_loss,) + detection_loss[1:]
    
    return detection_loss
```

### 方法 2：创建自定义损失类

```python
class DualHeadLoss:
    def __init__(self, model):
        self.detect_loss = v8DetectionLoss(model)
        self.ft_loss = FourierTransformLoss(model)
        self.ft_weight = 0.5
    
    def __call__(self, preds, batch):
        # Detect 损失（前3个输出）
        detect_loss = self.detect_loss(preds[:3], batch)
        
        # FTInfer 损失（后3个输出）
        if len(preds) == 6:
            ft_loss = self.ft_loss(preds[3:], batch)
            total_loss = detect_loss[0] + self.ft_weight * ft_loss
            return (total_loss,) + detect_loss[1:]
        
        return detect_loss
```

然后在 `init_criterion()` 中：

```python
def init_criterion(self):
    # 检查是否是双检测头模型
    detect_modules = [m for m in self.model.modules() 
                      if m.__class__.__name__ in ('Detect', 'FTInfer')]
    
    if len(detect_modules) >= 2:
        return DualHeadLoss(self)
    else:
        return v8DetectionLoss(self)
```

## ⚠️ 注意事项

### 1. 官方 loss.py 和 tal.py

- ✅ **推荐**：使用官方版本（正负样本分配逻辑经过充分验证）
- ✅ **兼容**：双检测头过滤逻辑在 `tasks.py` 中，不影响官方 loss/tal
- ⚠️ **不要**：修改官方的 `v8DetectionLoss` 类

### 2. 模型输出顺序

- ⚠️ **必须保证**：Detect 头的输出在前 (indices 0-2)
- ⚠️ **必须保证**：FTInfer 头的输出在后 (indices 3-5)
- 这个顺序由 `yolov8-EdgeAware.yaml` 中的头定义顺序决定

### 3. 推理模式

- 在推理模式下，`forward()` 只返回 Detect 头的输出
- FTInfer 头的输出只在训练时使用（目前被过滤掉）
- 如果需要在推理时使用 FTInfer，需要修改 `forward()` 的推理逻辑

## 📊 预期训练效果

使用官方 loss + tal + 双检测头支持后：

| 指标 | 纯 YOLOv8n | EdgeAware（双检测头） |
|------|-----------|---------------------|
| Instances | 100-300 | 100-300 |
| box_loss (初始) | ~1.5 | ~1.5 |
| cls_loss (初始) | ~1.0 | ~1.0 |
| dfl_loss (初始) | ~1.5 | ~1.5 |
| 训练稳定性 | ✅ | ✅ |

如果 EdgeAware 的 Instances 很低（<10），说明：
1. ❌ 数据集标签有问题
2. ❌ 双检测头过滤逻辑没有生效
3. ❌ 缓存文件没有清理

## 🎉 总结

当前的实现：
1. ✅ **自动检测** - 根据输出数量和模型结构自动判断
2. ✅ **无缝兼容** - 纯 YOLOv8n 和 EdgeAware 都能正常工作
3. ✅ **官方逻辑** - 使用稳定的官方 loss 和 tal
4. ✅ **可扩展** - 将来可以轻松添加 FTInfer 的自定义损失

**关键代码位置：**
- 双检测头过滤：`ultralytics/nn/tasks.py` L725-733
- Forward 逻辑：`ultralytics/nn/tasks.py` (训练返回6个，推理返回Detect)
- Loss 初始化：`ultralytics/nn/tasks.py` L580 (使用官方 v8DetectionLoss)

