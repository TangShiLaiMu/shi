# YOLOv8 傅里叶检测功能指南

## 概述

本指南介绍如何在YOLOv8中集成和使用傅里叶检测功能。傅里叶检测是一种基于傅里叶变换的目标检测方法，能够输出目标的傅里叶系数来描述目标轮廓，相比传统的边界框检测，能够提供更精确的形状信息。

## 功能特性

- **傅里叶检测头**: 继承自YOLOv8的Detect类，输出傅里叶系数而非边界框
- **傅里叶损失函数**: 专门设计的损失函数，结合分类、傅里叶系数回归和IoU损失
- **轮廓生成**: 从傅里叶系数自动生成目标轮廓
- **形状分析**: 支持点是否在轮廓内的判断
- **可视化**: 提供傅里叶轮廓的可视化功能

## 安装要求

```bash
# 基础依赖
pip install ultralytics torch torchvision opencv-python numpy matplotlib

# 可选依赖（用于高级功能）
pip install scipy scikit-image
```

## 快速开始

### 1. 基本使用

```python
from ultralytics import YOLO
from ultralytics.utils.fourier import compute_fourier_coefficients

# 加载模型
model = YOLO('yolov8n.pt')

# 执行傅里叶检测
results = model('image.jpg', conf=0.25, iou=0.45)
```

### 2. 傅里叶功能演示

```python
from ultralytics.utils.fourier import (
    compute_fourier_coefficients,
    generate_fourier_curve_from_coeffs
)

# 计算傅里叶系数
x = [0, 10, 10, 0, 0]
y = [0, 0, 10, 10, 0]
coeffs = compute_fourier_coefficients(x, y, terms=8)

# 生成轮廓
x_curve, y_curve = generate_fourier_curve_from_coeffs(coeffs, 100)
```

## 核心组件

### 1. 傅里叶检测头 (FTDetect)

`FTDetect`类继承自YOLOv8的`Detect`类，但输出格式为傅里叶系数：

```python
from ultralytics.nn.modules.head import FTDetect

# 创建傅里叶检测头
ft_head = FTDetect(
    nc=80,           # 类别数量
    ft_coef=8,       # 傅里叶系数项数
    ch=(256, 512),   # 输入通道数
    inplace=True     # 是否原地操作
)
```

**输出格式**:
- 每个目标输出 `2 + 4 * ft_coef` 个值
- 前2个值：目标中心点坐标 (x, y)
- 后续值：傅里叶系数 [an, bn, cn, dn] × ft_coef

### 2. 傅里叶损失函数

```python
from ultralytics.utils.fourier_loss import FourierDetectionLoss

# 创建损失函数
loss_fn = FourierDetectionLoss(
    nc=80,                    # 类别数量
    ft_coef=8,               # 傅里叶系数项数
    lambda_ft=1.0,           # 傅里叶损失权重
    lambda_cls=1.0,          # 分类损失权重
    lambda_iou=1.0           # IoU损失权重
)

# 计算损失
total_loss, loss_dict = loss_fn(predictions, targets)
```

### 3. 傅里叶预测器

```python
from ultralytics.models.yolo.detect.fourier import FourierDetectionPredictor

# 创建预测器
predictor = FourierDetectionPredictor(model)

# 预测傅里叶轮廓
fourier_results = predictor.predict_fourier_contours(
    source='image.jpg',
    conf=0.25,
    iou=0.45
)
```

## 训练配置

### 1. 数据集配置

创建`fourier_dataset.yaml`文件：

```yaml
# 傅里叶检测数据集配置
nc: 3  # 类别数量
names: ['circle', 'rectangle', 'triangle']  # 类别名称

# 傅里叶检测特定配置
ft_coef: 8  # 傅里叶系数项数
ft_length: 34  # 输出长度 (2 + 4*8)

# 数据路径
train: path/to/train/images
val: path/to/val/images
test: path/to/test/images
```

### 2. 训练参数

```python
# 训练傅里叶检测模型
results = model.train(
    data='fourier_dataset.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    
    # 傅里叶特定参数
    ft_coef=8,                    # 傅里叶系数项数
    ft_lr_multiplier=1.0,         # 傅里叶参数学习率倍数
    lambda_ft=1.0,                # 傅里叶损失权重
    lambda_cls=1.0,               # 分类损失权重
    lambda_iou=1.0,               # IoU损失权重
    lambda_shape=0.5               # 形状损失权重
)
```

### 3. 使用傅里叶训练器

```python
from ultralytics.models.yolo.detect.fourier_trainer import create_fourier_trainer

# 创建训练器
trainer = create_fourier_trainer(
    cfg={
        'ft_coef': 8,
        'ft_lr_multiplier': 1.0,
        'lambda_ft': 1.0,
        'lambda_cls': 1.0,
        'lambda_iou': 1.0
    }
)

# 开始训练
results = trainer.train_fourier_detection(
    data='fourier_dataset.yaml',
    epochs=100,
    imgsz=640,
    batch=16
)
```

## 推理和可视化

### 1. 基本推理

```python
# 加载训练好的模型
model = YOLO('path/to/fourier_model.pt')

# 执行推理
results = model('image.jpg')

# 处理结果
for result in results:
    if hasattr(result, 'fourier_coeffs'):
        print(f"傅里叶系数: {result.fourier_coeffs}")
        print(f"类别: {result.names[result.boxes.cls]}")
        print(f"置信度: {result.boxes.conf}")
```

### 2. 轮廓可视化

```python
import matplotlib.pyplot as plt
from ultralytics.utils.fourier import generate_fourier_curve_from_coeffs

# 生成轮廓
x_curve, y_curve = generate_fourier_curve_from_coeffs(coeffs, 100)

# 绘制轮廓
plt.figure(figsize=(8, 8))
plt.plot(x_curve, y_curve, 'b-', linewidth=2)
plt.fill(x_curve, y_curve, alpha=0.3)
plt.axis('equal')
plt.grid(True)
plt.title('傅里叶轮廓')
plt.show()
```

### 3. 导出结果

```python
# 导出傅里叶数据
predictor.export_fourier_data(fourier_results, 'fourier_results.json')

# 导出模型
model.export(format='torchscript')
```

## 高级功能

### 1. 自定义傅里叶系数项数

```python
# 在模型配置中设置
model = YOLO('yolov8n.pt')
model.ft_coef = 12  # 使用12项傅里叶系数

# 或在训练时设置
results = model.train(ft_coef=12, ...)
```

### 2. 傅里叶参数学习率调整

```python
# 为傅里叶参数设置不同的学习率
results = model.train(
    ft_lr_multiplier=2.0,  # 傅里叶参数学习率是基础学习率的2倍
    ...
)
```

### 3. 损失权重调整

```python
# 调整各种损失的权重
results = model.train(
    lambda_ft=2.0,      # 增加傅里叶损失权重
    lambda_cls=1.0,     # 保持分类损失权重
    lambda_iou=0.5,     # 减少IoU损失权重
    lambda_shape=1.0,   # 增加形状损失权重
    ...
)
```

## 性能优化

### 1. 批量处理

```python
# 使用批量推理提高效率
results = model(['image1.jpg', 'image2.jpg', 'image3.jpg'], batch=3)
```

### 2. 设备优化

```python
# 使用GPU加速
model.to('cuda')

# 使用混合精度训练
results = model.train(amp=True, ...)
```

### 3. 内存优化

```python
# 调整批次大小
results = model.train(batch=8, ...)  # 减少批次大小节省内存

# 使用梯度累积
results = model.train(accumulate=4, ...)  # 累积4个批次的梯度
```

## 故障排除

### 1. 常见问题

**Q: 傅里叶系数生成失败**
A: 检查输入数据格式，确保轮廓点数足够（至少4个点）

**Q: 训练损失不收敛**
A: 调整损失权重，特别是`lambda_ft`和`lambda_shape`

**Q: 内存不足**
A: 减少批次大小，使用梯度累积

### 2. 调试技巧

```python
# 启用详细日志
import logging
logging.basicConfig(level=logging.DEBUG)

# 检查模型结构
print(model)

# 验证输入输出维度
for name, param in model.named_parameters():
    if 'cv2' in name:
        print(f"{name}: {param.shape}")
```

## 示例和教程

### 1. 完整训练示例

参考 `examples/fourier_detection_example.py` 文件

### 2. 推理示例

参考 `examples/fourier_inference_example.py` 文件

### 3. 可视化示例

参考 `examples/fourier_visualization_example.py` 文件

## 贡献和反馈

如果您在使用过程中遇到问题或有改进建议，请：

1. 查看现有问题和讨论
2. 提交新的问题报告
3. 贡献代码或文档改进

## 许可证

本傅里叶检测功能遵循与Ultralytics YOLO相同的AGPL-3.0许可证。

## 更新日志

- **v1.0.0**: 初始版本，支持基本的傅里叶检测功能
- **v1.1.0**: 添加傅里叶轮廓损失函数
- **v1.2.0**: 优化训练器和预测器
- **v1.3.0**: 添加可视化和导出功能

---

更多详细信息，请参考代码注释和示例文件。
