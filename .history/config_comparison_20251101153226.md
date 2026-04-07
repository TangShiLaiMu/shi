# 配置文件对比分析

## ❌ safe_new.yaml - **不能直接训练**

```yaml
train: C:\Users\Administrator\Desktop\ultralytics-main\datasets\train_clean.txt  # ❌ 包含所有图像（含无JSON标注）
val: C:\Users\Administrator\Desktop\ultralytics-main\datasets\val_clean.txt      # ❌ 包含所有图像
test: C:\Users\Administrator\Desktop\ultralytics-main\datasets\test_clean.txt    # ❌ 包含所有图像

nc: 8
ft_coef: 4
lamda: 1.2
d0: 2.2
```

**问题**：
- `train_clean.txt` 包含 4860 张图像，但只有 4829 张有JSON标注
- 训练时会因找不到标签文件而报错
- 必须使用 `train_json.txt` 等文件

---

## ✅ safe.yaml - **正确配置，可直接训练**

```yaml
train: C:\Users\Administrator\Desktop\ultralytics-main\datasets\train_json.txt  # ✅ 仅包含有JSON标注
val: C:\Users\Administrator\Desktop\ultralytics-main\datasets\val_json.txt      # ✅ 仅包含有JSON标注
test: C:\Users\Administrator\Desktop\ultralytics-main\datasets\test_json.txt    # ✅ 仅包含有JSON标注

nc: 8
ft_coef: 4
lamda: 1.2
d0: 2.2
```

**优势**：
- 所有图像都有对应的 .txt 和 .ft 标签
- 数据集完整性 100%
- 可直接开始训练

---

## 📊 与 yolov5-ft-polyiou_simple 对比

### YOLOv5-FT (COCO数据集)
```yaml
# coco_ft.yaml
ft_coef: 10      # 10项 → 2 + 4×10 = 42维
lamda: 1.0
d0: 2.0
val_epoch: 10
```

**适用场景**：
- COCO 80类复杂场景
- 需要高精度边缘拟合
- 计算资源充足

### YOLOv8-EdgeAware (PPE数据集)
```yaml
# safe.yaml
ft_coef: 4       # 4项 → 2 + 4×4 = 18维
lamda: 1.2
d0: 2.2
```

**适用场景**：
- PPE 8类安全装备检测
- 目标形状相对规则（人+装备）
- 平衡精度与速度

---

## 🔍 关键差异分析

### 1. 傅里叶系数项数
| 项目 | ft_coef | 输出维度 | 计算量 | 适用场景 |
|------|---------|----------|--------|----------|
| YOLOv5-FT | 10 | 42维 | 高 | 复杂形状（飞机、船舶） |
| YOLOv8-EdgeAware | 4 | 18维 | 中 | 简单形状（人、装备） |

**为什么使用4项？**
- PPE目标（人、安全帽、背心）形状相对规则
- 4项傅里叶系数足以捕捉主要边缘特征
- 减少计算开销，提升训练速度
- 与 yolov5-ft-polyiou_simple 的设计理念一致（根据目标复杂度调整）

### 2. 损失函数参数
| 参数 | YOLOv5-FT | YOLOv8-EdgeAware | 说明 |
|------|-----------|------------------|------|
| lamda | 1.0 | 1.2 | 傅里叶损失权重（略高，增强边缘拟合） |
| d0 | 2.0 | 2.2 | 归一化参数（略高，适配PPE尺度） |

**调整理由**：
- PPE数据集中目标尺寸较一致
- 提高 lamda 增强边缘拟合准确度
- d0 调整适配目标平均尺度

### 3. 数据集配置
| 项目 | YOLOv5-FT | YOLOv8-EdgeAware |
|------|-----------|------------------|
| 标注格式 | COCO JSON | LabelMe JSON → YOLO |
| 路径方式 | path + 相对路径 | 绝对路径列表文件 |
| .ft生成 | coco-ft.py (凸包) | labelme_to_yolo_ft.py (凸包) |
| 转换方式 | 从COCO segments | 从LabelMe points |

**一致性**：
- ✅ 都使用凸包 (cv2.convexHull)
- ✅ 都使用相同的傅里叶变换算法 (compute_coefficients_interp)
- ✅ 都归一化到 [0,1]
- ✅ .ft文件格式完全一致

---

## ✅ 结论

### 可以直接训练吗？

**safe_new.yaml**: ❌ **不能**
- 原因：图像路径列表包含无标注图像
- 修复：使用 `safe.yaml`

**safe.yaml**: ✅ **可以**
- 所有配置正确
- 与 yolov5-ft-polyiou_simple 架构一致
- FT系数维度适配PPE数据集

### 与 yolov5-ft-polyiou_simple 一致吗？

✅ **核心架构完全一致**：
- 傅里叶系数计算方法相同
- .ft文件格式相同
- 凸包提取方式相同
- 损失函数设计相同

⚠️ **参数调整（合理）**：
- `ft_coef: 10 → 4`（根据目标复杂度）
- `lamda/d0` 微调（根据数据集特性）

---

## 🚀 推荐训练命令

使用 **safe.yaml**（不是 safe_new.yaml）：

```bash
# 删除旧缓存
rm -f datasets/labels.cache
rm -f F:/PPE1/calibration_dataset/*/labels.cache

# 开始训练
yolo detect train \
  data=datasets/safe.yaml \
  model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \
  batch=4 \
  epochs=100 \
  imgsz=640 \
  device=0 \
  patience=20 \
  project=runs/train \
  name=yolov8_edgeaware_ppe_ft4

# 预期初始损失
# cls_loss: ~5-15 (正常)
# box_loss: ~0.5-1.0 (正常)
# dfl_loss: ~1.0-1.5 (正常)
```

---

## 📝 总结

| 检查项 | safe_new.yaml | safe.yaml |
|--------|---------------|-----------|
| 图像列表正确性 | ❌ | ✅ |
| 标签完整性 | ❌ | ✅ |
| FT系数配置 | ✅ | ✅ |
| 与YOLOv5-FT一致性 | ✅ | ✅ |
| **可直接训练** | ❌ | ✅ |

**最终答案**：使用 `datasets/safe.yaml`，与 yolov5-ft-polyiou_simple 核心设计完全一致！



## ❌ safe_new.yaml - **不能直接训练**

```yaml
train: C:\Users\Administrator\Desktop\ultralytics-main\datasets\train_clean.txt  # ❌ 包含所有图像（含无JSON标注）
val: C:\Users\Administrator\Desktop\ultralytics-main\datasets\val_clean.txt      # ❌ 包含所有图像
test: C:\Users\Administrator\Desktop\ultralytics-main\datasets\test_clean.txt    # ❌ 包含所有图像

nc: 8
ft_coef: 4
lamda: 1.2
d0: 2.2
```

**问题**：
- `train_clean.txt` 包含 4860 张图像，但只有 4829 张有JSON标注
- 训练时会因找不到标签文件而报错
- 必须使用 `train_json.txt` 等文件

---

## ✅ safe.yaml - **正确配置，可直接训练**

```yaml
train: C:\Users\Administrator\Desktop\ultralytics-main\datasets\train_json.txt  # ✅ 仅包含有JSON标注
val: C:\Users\Administrator\Desktop\ultralytics-main\datasets\val_json.txt      # ✅ 仅包含有JSON标注
test: C:\Users\Administrator\Desktop\ultralytics-main\datasets\test_json.txt    # ✅ 仅包含有JSON标注

nc: 8
ft_coef: 4
lamda: 1.2
d0: 2.2
```

**优势**：
- 所有图像都有对应的 .txt 和 .ft 标签
- 数据集完整性 100%
- 可直接开始训练

---

## 📊 与 yolov5-ft-polyiou_simple 对比

### YOLOv5-FT (COCO数据集)
```yaml
# coco_ft.yaml
ft_coef: 10      # 10项 → 2 + 4×10 = 42维
lamda: 1.0
d0: 2.0
val_epoch: 10
```

**适用场景**：
- COCO 80类复杂场景
- 需要高精度边缘拟合
- 计算资源充足

### YOLOv8-EdgeAware (PPE数据集)
```yaml
# safe.yaml
ft_coef: 4       # 4项 → 2 + 4×4 = 18维
lamda: 1.2
d0: 2.2
```

**适用场景**：
- PPE 8类安全装备检测
- 目标形状相对规则（人+装备）
- 平衡精度与速度

---

## 🔍 关键差异分析

### 1. 傅里叶系数项数
| 项目 | ft_coef | 输出维度 | 计算量 | 适用场景 |
|------|---------|----------|--------|----------|
| YOLOv5-FT | 10 | 42维 | 高 | 复杂形状（飞机、船舶） |
| YOLOv8-EdgeAware | 4 | 18维 | 中 | 简单形状（人、装备） |

**为什么使用4项？**
- PPE目标（人、安全帽、背心）形状相对规则
- 4项傅里叶系数足以捕捉主要边缘特征
- 减少计算开销，提升训练速度
- 与 yolov5-ft-polyiou_simple 的设计理念一致（根据目标复杂度调整）

### 2. 损失函数参数
| 参数 | YOLOv5-FT | YOLOv8-EdgeAware | 说明 |
|------|-----------|------------------|------|
| lamda | 1.0 | 1.2 | 傅里叶损失权重（略高，增强边缘拟合） |
| d0 | 2.0 | 2.2 | 归一化参数（略高，适配PPE尺度） |

**调整理由**：
- PPE数据集中目标尺寸较一致
- 提高 lamda 增强边缘拟合准确度
- d0 调整适配目标平均尺度

### 3. 数据集配置
| 项目 | YOLOv5-FT | YOLOv8-EdgeAware |
|------|-----------|------------------|
| 标注格式 | COCO JSON | LabelMe JSON → YOLO |
| 路径方式 | path + 相对路径 | 绝对路径列表文件 |
| .ft生成 | coco-ft.py (凸包) | labelme_to_yolo_ft.py (凸包) |
| 转换方式 | 从COCO segments | 从LabelMe points |

**一致性**：
- ✅ 都使用凸包 (cv2.convexHull)
- ✅ 都使用相同的傅里叶变换算法 (compute_coefficients_interp)
- ✅ 都归一化到 [0,1]
- ✅ .ft文件格式完全一致

---

## ✅ 结论

### 可以直接训练吗？

**safe_new.yaml**: ❌ **不能**
- 原因：图像路径列表包含无标注图像
- 修复：使用 `safe.yaml`

**safe.yaml**: ✅ **可以**
- 所有配置正确
- 与 yolov5-ft-polyiou_simple 架构一致
- FT系数维度适配PPE数据集

### 与 yolov5-ft-polyiou_simple 一致吗？

✅ **核心架构完全一致**：
- 傅里叶系数计算方法相同
- .ft文件格式相同
- 凸包提取方式相同
- 损失函数设计相同

⚠️ **参数调整（合理）**：
- `ft_coef: 10 → 4`（根据目标复杂度）
- `lamda/d0` 微调（根据数据集特性）

---

## 🚀 推荐训练命令

使用 **safe.yaml**（不是 safe_new.yaml）：

```bash
# 删除旧缓存
rm -f datasets/labels.cache
rm -f F:/PPE1/calibration_dataset/*/labels.cache

# 开始训练
yolo detect train \
  data=datasets/safe.yaml \
  model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \
  batch=4 \
  epochs=100 \
  imgsz=640 \
  device=0 \
  patience=20 \
  project=runs/train \
  name=yolov8_edgeaware_ppe_ft4

# 预期初始损失
# cls_loss: ~5-15 (正常)
# box_loss: ~0.5-1.0 (正常)
# dfl_loss: ~1.0-1.5 (正常)
```

---

## 📝 总结

| 检查项 | safe_new.yaml | safe.yaml |
|--------|---------------|-----------|
| 图像列表正确性 | ❌ | ✅ |
| 标签完整性 | ❌ | ✅ |
| FT系数配置 | ✅ | ✅ |
| 与YOLOv5-FT一致性 | ✅ | ✅ |
| **可直接训练** | ❌ | ✅ |

**最终答案**：使用 `datasets/safe.yaml`，与 yolov5-ft-polyiou_simple 核心设计完全一致！

