# cls_loss爆炸问题总结与解决方案

## 问题现象
- **cls_loss = 96,860** (正常应该 < 5)
- **box_loss = 0**
- **dfl_loss = 0**

## 调试发现

### 1. 模型配置 ✅ 正确
```
nc: 8
输出维度: [4, 72, 80, 80]  → 72 = 8(nc) + 64(bbox)
损失函数nc: 8
```

### 2. 损失计算问题 ❌ 核心问题
```
target_scores: sum=0.0000      ← 没有正样本！
fg_mask.sum(): 0               ← TaskAlignedAssigner未分配前景
bce_raw: sum=193,728          ← 全是背景损失
cls_loss = 193728 / 1 = 193728 （然后乘以cls权重0.5）
```

### 3. 可能原因

**根因：batch中的标签数据为空或格式错误**

可能性：
1. **数据加载器问题**：`batch['cls']`或`batch['bboxes']`实际为空
2. **bbox格式错误**：坐标超出范围或全为0
3. **FT labels干扰**：`.ft`文件加载可能覆盖了bbox

## 下一步调试

需要查看训练日志中的`[Targets DEBUG]`部分，确认：
```python
batch['batch_idx']: shape, unique values
batch['cls']: shape, unique classes  
batch['bboxes']: shape, min/max值
```

## 临时解决方案

**Option 1: 使用纯bbox训练（不用FT）**
```yaml
# safe.yaml中临时注释掉
# ft_coef: 4
# lamda: 1.2
# d0: 2.2
```

**Option 2: 使用标准YOLOv8n测试**
```bash
yolo detect train data=datasets/safe.yaml model=yolov8n.yaml batch=4 epochs=2
```

如果标准模型训练正常，说明问题在于：
- EdgeAware模型的自定义数据加载逻辑
- FT labels加载干扰了bbox

## 预期结果

正常训练应该看到：
```
[Targets DEBUG]
  batch['cls']: shape=torch.Size([N]), unique=[0,1,2,...]
  batch['bboxes']: shape=torch.Size([N, 4]), min=0.05, max=0.95
  gt_labels (after preprocess): unique=[0,1,2,...]
  mask_gt.sum=N (>0)

[BCE Loss DEBUG]
  target_scores: sum=X.XXXX (>0)
  fg_mask.sum(): N (>0)
  cls_loss: 0.5-5.0 (正常范围)
```



## 问题现象
- **cls_loss = 96,860** (正常应该 < 5)
- **box_loss = 0**
- **dfl_loss = 0**

## 调试发现

### 1. 模型配置 ✅ 正确
```
nc: 8
输出维度: [4, 72, 80, 80]  → 72 = 8(nc) + 64(bbox)
损失函数nc: 8
```

### 2. 损失计算问题 ❌ 核心问题
```
target_scores: sum=0.0000      ← 没有正样本！
fg_mask.sum(): 0               ← TaskAlignedAssigner未分配前景
bce_raw: sum=193,728          ← 全是背景损失
cls_loss = 193728 / 1 = 193728 （然后乘以cls权重0.5）
```

### 3. 可能原因

**根因：batch中的标签数据为空或格式错误**

可能性：
1. **数据加载器问题**：`batch['cls']`或`batch['bboxes']`实际为空
2. **bbox格式错误**：坐标超出范围或全为0
3. **FT labels干扰**：`.ft`文件加载可能覆盖了bbox

## 下一步调试

需要查看训练日志中的`[Targets DEBUG]`部分，确认：
```python
batch['batch_idx']: shape, unique values
batch['cls']: shape, unique classes  
batch['bboxes']: shape, min/max值
```

## 临时解决方案

**Option 1: 使用纯bbox训练（不用FT）**
```yaml
# safe.yaml中临时注释掉
# ft_coef: 4
# lamda: 1.2
# d0: 2.2
```

**Option 2: 使用标准YOLOv8n测试**
```bash
yolo detect train data=datasets/safe.yaml model=yolov8n.yaml batch=4 epochs=2
```

如果标准模型训练正常，说明问题在于：
- EdgeAware模型的自定义数据加载逻辑
- FT labels加载干扰了bbox

## 预期结果

正常训练应该看到：
```
[Targets DEBUG]
  batch['cls']: shape=torch.Size([N]), unique=[0,1,2,...]
  batch['bboxes']: shape=torch.Size([N, 4]), min=0.05, max=0.95
  gt_labels (after preprocess): unique=[0,1,2,...]
  mask_gt.sum=N (>0)

[BCE Loss DEBUG]
  target_scores: sum=X.XXXX (>0)
  fg_mask.sum(): N (>0)
  cls_loss: 0.5-5.0 (正常范围)
```

