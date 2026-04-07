# 伪Anchor机制实施记录

## 📋 实施日期
2025-11-23

## 🎯 问题诊断

### 原始实现的问题

我们之前在损失函数中使用了bbox的`[w,w,h,h]`归一化，但存在以下根本性问题：

#### 1. **网络不知道它应该输出什么**
```python
# 当前流程（有问题）
网络输出 → 损失函数中除以bbox → 归一化后计算损失
    ↓
不清楚网络应该输出绝对值还是相对值
```

#### 2. **梯度尺度不一致**
```python
# 损失计算
ft_pred_norm = ft_pred / bbox_wh  # 除法操作
loss = (ft_pred_norm - ft_target_norm).abs().mean()

# 梯度
∂loss/∂ft_pred = ... / bbox_wh
```
**问题**：
- 小目标（bbox小）→ 梯度大
- 大目标（bbox大）→ 梯度小
- **不同尺寸目标的梯度尺度不一致！**

#### 3. **与YOLOv5-FT的本质区别**

**YOLOv5-FT**：
```python
# 推理时缩放（FTInfer.forward）
y[..., 2:] = y[..., 2:] * anchor_grid[i]
# anchor_grid: [1, na, H, W, 4*ft_coef] - 包含[w,w,h,h]模式
```

**数据流**：
```
网络输出(相对值) → 乘以anchor → 绝对系数 → 损失函数
     ↓
[0.1, 0.2, ...] → * [30,30,40,40] → [3,6,...]
```

**我们的原实现**：
```python
# 损失函数中归一化（ImprovedFourierDetectionLoss）
ft_pred_norm = ft_pred[:, 2:] / bbox_coef_full
```

**数据流**：
```
网络输出(绝对值?) → 损失函数中除以bbox → 归一化后计算损失
     ↓
[3, 6, ...] → / [30,30,40,40] → [0.1, 0.2, ...]
```

---

## ✅ 解决方案：伪Anchor机制

### 核心思想

**让网络输出相对系数（归一化的），使用伪anchor作为尺度参考**

### 实施步骤

#### Step 1: 修改 FTInfer 添加伪Anchor

**文件**: `ultralytics/nn/modules/network/Filter.py`

##### 1.1 添加伪anchor属性

```python
class FTInfer(nn.Module):
    def __init__(self, ...):
        # 🔧 伪anchor（基于stride）
        # P3/8: 8x8, P4/16: 16x16, P5/32: 32x32
        self.pseudo_anchor_scales = torch.tensor([1.0, 1.0, 1.0])
        
        # 存储伪anchor的[w,w,h,h]矩阵
        self.anchor_grid = [torch.zeros(1)] * self.nl
```

##### 1.2 修改 `_make_grid` 生成伪anchor

```python
def _make_grid(self, nx=20, ny=20, i=0):
    # 伪anchor = stride（最简单的尺度先验）
    pseudo_anchor = self.pseudo_anchor_scales[i] * self.stride[i]
    
    # 构造[w,w,h,h]模式，重复ft_coef次
    anchor_wh = torch.tensor([pseudo_anchor, pseudo_anchor])
    anchor_grid = anchor_wh.view(1, 1, 1, 2, 1) \
        .expand(1, ny, nx, 2, 2) \
        .reshape(1, ny, nx, 4) \
        .repeat(1, 1, 1, self.ft_coef)  # [1, ny, nx, 4*ft_coef]
    
    return grid, anchor_grid
```

##### 1.3 修改 `forward` 应用伪anchor缩放

```python
def forward(self, x):
    for i in range(self.nl):
        xi = self.m[i](x[i])  # [bs, ft_length, H, W]
        raw_preds.append(xi)  # 训练用
        
        if not self.training:  # 推理时
            # 生成grid和anchor_grid
            if self.grid[i].shape[2:4] != (ny, nx):
                self.grid[i], self.anchor_grid[i] = self._make_grid(nx, ny, i)
            
            y = xi.permute(0, 2, 3, 1)  # [bs, ny, nx, ft_length]
            
            # 🔧 关键1：中心点解码
            y[..., 0:2] = (self.grid[i] + 0.5 + y[..., 0:2]) * self.stride[i]
            
            # 🔧 关键2：系数缩放（相对系数 × 伪anchor = 绝对系数）
            y[..., 2:] = y[..., 2:] * self.anchor_grid[i].expand(bs, -1, -1, -1)
            
            inference_preds.append(y)
    
    return raw_preds if self.training else (inference_preds, raw_preds)
```

**关键点**：
- 训练时：网络输出相对系数（raw_preds）
- 推理时：相对系数 × 伪anchor = 绝对系数（inference_preds）

---

#### Step 2: 修改损失函数使用伪Anchor

**文件**: `ultralytics/utils/end_to_end_fourier_loss_improved.py`

##### 2.1 获取FTInfer的伪anchor信息

```python
def _compute_fourier_loss(self, fourier_preds, fourier_targets, batch):
    # 🔧 获取FTInfer模块
    ft_model = None
    for module in self.model.model:
        if hasattr(module, 'pseudo_anchor_scales'):
            ft_model = module
            break
    
    if ft_model is None:
        print("⚠️ [傅里叶损失] 未找到FTInfer模块")
        return xy_loss, coef_loss
```

##### 2.2 使用伪anchor代替真实bbox

```python
# 🔧 关键改进：使用伪anchor而不是真实bbox
# 根据GT bbox尺寸分配到合适的层
target_bboxes = gt_bboxes[gt_indices_valid]
bbox_wh_real = target_bboxes[:, 2:] - target_bboxes[:, :2]
bbox_area = (bbox_wh_real[:, 0] * bbox_wh_real[:, 1]).clamp(min=1.0)

# 根据面积分配层（stride=8,16,32）
layer_assignment = torch.zeros(len(bbox_area), dtype=torch.long)
layer_assignment[bbox_area < 64*64] = 0      # P3: 小目标
layer_assignment[... 64*64 ~ 128*128] = 1    # P4: 中目标
layer_assignment[bbox_area >= 128*128] = 2   # P5: 大目标

# 🔧 构造伪anchor
pseudo_anchors = []
for i in range(len(fourier_preds)):
    stride_i = ft_model.stride[i].item()
    scale_i = ft_model.pseudo_anchor_scales[i].item()
    pseudo_anchor_i = stride_i * scale_i
    pseudo_anchors.append(torch.tensor([pseudo_anchor_i, pseudo_anchor_i]))

# 为每个目标分配伪anchor
bbox_pseudo = torch.stack([
    pseudo_anchors[layer_assignment[i]] 
    for i in range(len(layer_assignment))
])

# 构造[w,w,h,h]系数矩阵（使用伪anchor）
bbox_coef = bbox_pseudo.view(-1, 2, 1).repeat(1, 1, 2).view(-1, 4)
bbox_coef_full = bbox_coef.repeat(1, self.ft_coef)
```

##### 2.3 修改损失计算

```python
# 🔧 关键改进：使用伪anchor归一化
# 预测：网络已经输出相对系数，直接使用
ft_pred_norm = ft_pred_valid.clone()
# 不需要再除以任何东西

# GT：用伪anchor归一化（绝对→相对）
ft_target_norm = ft_target_valid.clone()
ft_target_norm[:, 2:] = ft_target_norm[:, 2:] / bbox_coef_full

# 使用loop_loss找最佳旋转（在相对系数空间）
ft_target_optimal_norm = loop_loss(
    self.n_loop,
    ft_target_norm,  # 归一化后的目标（相对系数）
    ft_pred_norm,    # 预测（已经是相对系数）
    self.cm,
    self.ec
)
```

---

## 🎯 改进效果预期

### 1. **尺度一致性**
- ✅ 网络明确知道：输出相对系数（0-1范围）
- ✅ 伪anchor提供固定的尺度参考
- ✅ 不同尺寸目标的梯度尺度一致

### 2. **训练稳定性**
- ✅ 梯度大小一致，不会因目标尺寸波动
- ✅ 学习率可以更稳定
- ✅ 减少Precision/Recall波动

### 3. **与YOLOv5-FT对齐**
- ✅ 完全模仿YOLOv5-FT的anchor缩放机制
- ✅ 网络输出相对系数
- ✅ 推理时：相对 × anchor = 绝对

---

## 📊 测试计划

### Phase 1: 快速验证（5 epochs）
**目标**：
- ✅ 确认代码无错误
- ✅ 验证尺度一致性
- ✅ 检查梯度是否稳定

**命令**：
```bash
python train_edgeaware_fourier_dualhead.py \
  --cfg ./cfg/models/v8/yolov8-EdgeAware-Fourier-DualHead.yaml \
  --data ./ultralytics/cfg/datasets/qian.yaml \
  --epochs 5 --batch 4 --imgsz 640 --device 0 \
  --box 0.5 --cls 0.3 --dfl 0.5 \
  --ft_xy_weight 1.0 --ft_coef_weight 0.1 \
  --n_loop 8 --ec 0.3 --patience 30 \
  --name pseudo_anchor_test_5ep
```

**预期**：
- 损失正常下降
- 无CUDA错误
- 梯度不爆炸

### Phase 2: 完整训练（150 epochs）
**目标**：
- ✅ 达到或超过基线性能
- ✅ Precision/Recall稳定
- ✅ mAP50 ≥ 0.68

**预期指标**：
- Epoch 50: Precision ≥ 0.64, Recall ≥ 0.66, mAP50 ≥ 0.66
- Epoch 100: Precision ≥ 0.66, Recall ≥ 0.67, mAP50 ≥ 0.68
- Epoch 150: Precision ≥ 0.68, Recall ≥ 0.68, mAP50 ≥ 0.69

---

## 🔍 关键技术点对比

### YOLOv5-FT vs 我们的实现

| 特性 | YOLOv5-FT | 原实现 | 新实现（伪Anchor） |
|------|-----------|--------|-------------------|
| 网络输出 | 相对系数 | ❌ 不明确 | ✅ 相对系数 |
| 尺度参考 | Anchor | ❌ 损失函数中bbox | ✅ 伪Anchor（stride） |
| 推理缩放 | 相对 × anchor | ❌ 无 | ✅ 相对 × anchor |
| 梯度一致性 | ✅ 一致 | ❌ 尺度不一致 | ✅ 一致 |
| 训练稳定性 | ✅ 稳定 | ❌ 波动 | ✅ 稳定 |

---

## 📝 后续优化方向

### 1. **优化伪Anchor尺度**
当前使用 `stride × 1.0`，可以通过数据统计优化：
```python
# 统计每层目标的平均尺寸
self.pseudo_anchor_scales = torch.tensor([0.8, 1.2, 1.5])  # 示例
```

### 2. **多尺度伪Anchor**
模仿YOLOv5的多anchor：
```python
# 每层3个伪anchor
self.pseudo_anchors = [
    [0.5, 1.0, 1.5],  # P3/8
    [0.8, 1.2, 1.8],  # P4/16
    [1.0, 1.5, 2.0]   # P5/32
]
```

### 3. **自适应伪Anchor**
训练过程中动态调整：
```python
# 使用K-means聚类真实bbox尺寸
# 每N个epoch更新一次伪anchor
```

---

## ✅ 实施状态

- [x] 修改FTInfer添加伪anchor机制
- [x] 修改_make_grid生成anchor_grid
- [x] 修改forward应用伪anchor缩放
- [x] 修改损失函数使用伪anchor归一化
- [x] 检查linter错误
- [ ] 快速测试5 epochs（进行中）
- [ ] 分析训练日志
- [ ] 完整训练150 epochs

---

## 🎉 预期结论

通过引入伪Anchor机制，我们的实现完全模仿了YOLOv5-FT的成功架构：

1. **网络明确知道目标**：输出相对系数
2. **伪Anchor提供尺度先验**：固定参考，梯度一致
3. **推理和训练一致**：相对系数 × anchor = 绝对系数

**最终应该实现**：
- ✅ 训练稳定，无波动
- ✅ Precision/Recall对齐基线
- ✅ mAP50达到或超过0.68

这才是解决问题的根本！🚀

