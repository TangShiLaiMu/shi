#!/usr/bin/env python3
"""
本地准备：创建官方参数 + EdgeAware 混合版本
使用官方 loss.py 和 tal.py，保留 EdgeAware 其他功能
"""

import os
import shutil
from pathlib import Path

print("=" * 100)
print("🔧 本地准备：官方参数 + EdgeAware 混合版本")
print("=" * 100)

# 本地路径
base_dir = Path(r'C:\Users\Administrator\Desktop\ultralytics-main')
official_dir = base_dir / 'ultralytics-8.2.88' / 'ultralytics'
enhanced_dir = base_dir / 'ultralytics'
output_dir = base_dir / 'ultralytics_official_mix'

# 检查目录
if not official_dir.exists():
    print(f"\n❌ 官方目录不存在: {official_dir}")
    exit(1)

if not enhanced_dir.exists():
    print(f"\n❌ 增强版目录不存在: {enhanced_dir}")
    exit(1)

print(f"\n✅ 找到目录:")
print(f"   官方版本: {official_dir}")
print(f"   增强版本: {enhanced_dir}")
print(f"   输出目录: {output_dir}")

# 创建输出目录
if output_dir.exists():
    shutil.rmtree(output_dir)
output_dir.mkdir()

# 复制增强版作为基础
print("\n" + "=" * 100)
print("📦 复制增强版作为基础")
print("=" * 100)

shutil.copytree(enhanced_dir, output_dir, dirs_exist_ok=True)
print(f"✅ 已复制增强版到: {output_dir}")

# 替换为官方版本的核心文件
print("\n" + "=" * 100)
print("🔄 替换为官方核心文件")
print("=" * 100)

files_to_replace = [
    ('utils/loss.py', '损失函数 - 使用官方 topk=13, alpha=1.0, beta=6.0'),
    ('utils/tal.py', 'TaskAlignedAssigner - 使用官方 gt_(eps)'),
]

for file_path, desc in files_to_replace:
    src = official_dir / file_path
    dst = output_dir / file_path
    
    if not src.exists():
        print(f"❌ 官方文件不存在: {file_path}")
        continue
    
    shutil.copy2(src, dst)
    size = dst.stat().st_size // 1024
    lines = len(dst.read_text(encoding='utf-8').splitlines())
    print(f"✅ {file_path}")
    print(f"   {desc}")
    print(f"   大小: {size} KB, {lines} 行\n")

# 创建说明文件
print("\n" + "=" * 100)
print("📝 创建说明文件")
print("=" * 100)

readme = f"""# Ultralytics v8.2.88 - 官方参数 + EdgeAware 混合版本

## 📊 版本信息

- **基础版本**: Ultralytics v8.2.88
- **EdgeAware**: 完整保留（除 loss.py 和 tal.py）
- **损失函数**: 官方版本（合理参数）
- **Assigner**: 官方版本（标准正样本策略）

## ✅ 使用官方参数

| 参数 | 官方值 | 激进版值 | 说明 |
|------|--------|---------|------|
| `topk` | **13** | ~~50~~ | 候选anchor数量 |
| `alpha` | **1.0** | ~~0.2~~ | 分类权重 |
| `beta` | **6.0** | ~~2.5~~ | IoU权重 |
| `gt_threshold` | **eps (1e-9)** | ~~-32.0~~ | 正样本选择范围 |

## 🔧 修改内容

### 替换文件（使用官方版本）:
1. `utils/loss.py` - 恢复官方参数
2. `utils/tal.py` - 恢复官方正样本策略

### 保留文件（EdgeAware 功能）:
1. `nn/modules/model.py` - GSCNN 组件
2. `nn/modules/fourier_fitting.py` - 傅里叶拟合层
3. `nn/modules/network/` - 完整 EdgeAware 模块
4. `nn/modules/head.py` - 包含 FTDetect
5. `data/ft_utils.py` - FT 标签工具
6. `utils/fourier_loss.py` 等 - EdgeAware 损失函数
7. 其他所有自定义模块

## 🚀 训练建议

### 标准训练（推荐）:
```python
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
results = model.train(
    data='your_data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    # 使用默认参数即可，无需指定 topk/alpha/beta
)
```

### EdgeAware 训练:
```python
# 如果使用 yolov8-EdgeAware.yaml
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
# 训练逻辑同上
```

## 📈 预期效果

使用官方参数后，训练应该表现为：
- ✅ `Instances`: 100-300 之间（正常范围）
- ✅ `box_loss`: 稳定下降
- ✅ `cls_loss`: 稳定下降
- ✅ `mAP50`: 逐步提升到 0.5-0.8

如果仍然出现 `Instances: 1-30`，可能是数据集问题而非模型问题。

## 🔙 恢复激进版本

如果需要恢复激进参数版本（不推荐）：
1. 从 `ultralytics/` 复制 `utils/loss.py` 和 `utils/tal.py`
2. 替换到此混合版本

## ⚠️ 注意事项

1. **官方参数更稳定**: topk=13 是经过大量实验验证的最优值
2. **gt_(-32.0) 很危险**: 会选择大量低质量正样本
3. **激进参数适用场景**: 仅适用于极小目标（<16x16像素）的特殊场景
4. **PPE 数据集**: 目标尺寸通常在 32x32 以上，不需要激进参数

创建时间: {Path(__file__).stat().st_mtime}
"""

with open(output_dir / 'README_OFFICIAL_MIX.md', 'w', encoding='utf-8') as f:
    f.write(readme)

print(f"✅ 已创建: README_OFFICIAL_MIX.md")

# 创建对比文件
print("\n" + "=" * 100)
print("📊 创建参数对比")
print("=" * 100)

comparison = """# 参数对比：官方 vs 激进

## TaskAlignedAssigner 参数

| 参数 | 官方版本 | 激进版本 | 影响 |
|------|---------|---------|------|
| **topk** | 13 | 50 | 候选anchor数量，50会导致大量低质量正样本 |
| **alpha** | 1.0 | 0.2 | 分类权重，0.2过度降低分类重要性 |
| **beta** | 6.0 | 2.5 | IoU权重，2.5导致对定位要求过低 |

## 正样本选择策略

```python
# 官方版本 (tal.py)
return bbox_deltas.amin(3).gt_(eps)  # eps=1e-9
# 只选择bbox内部的anchor，精确匹配

# 激进版本
return bbox_deltas.amin(3).gt_(-32.0)
# 选择bbox外32像素的anchor，导致大量误匹配
```

## IoU 计算方式

```python
# 官方版本
bbox_iou(gt_bboxes, pd_bboxes, xywh=False, CIoU=True)
# CIoU: Complete IoU，考虑中心点距离、宽高比、IoU

# 激进版本  
bbox_iou(gt_bboxes, pd_bboxes, xywh=False, EIoU=True)
# EIoU: Efficient IoU，更适合旋转目标
```

## 训练效果对比

### 激进参数导致的问题:
- ❌ `Instances: 1-30` (正样本严重不足)
- ❌ `box_loss` 震荡不下降
- ❌ `mAP50` 接近0或很低

### 官方参数预期效果:
- ✅ `Instances: 100-300` (正常范围)
- ✅ `box_loss` 稳定下降
- ✅ `mAP50` 逐步提升

## 结论

**对于PPE数据集（目标尺寸 32x32 以上），应使用官方参数！**

激进参数仅适用于：
- 目标尺寸 < 16x16 像素
- 目标数量稀少
- 目标形状不规则（旋转、倾斜）

普通目标检测任务，官方参数已经足够优秀。
"""

with open(output_dir / 'PARAMS_COMPARISON.md', 'w', encoding='utf-8') as f:
    f.write(comparison)

print(f"✅ 已创建: PARAMS_COMPARISON.md")

# 压缩
print("\n" + "=" * 100)
print("📦 压缩混合版本")
print("=" * 100)

zip_path = base_dir / 'ultralytics_official_mix.zip'
if zip_path.exists():
    zip_path.unlink()

shutil.make_archive(
    str(base_dir / 'ultralytics_official_mix'),
    'zip',
    output_dir
)

zip_size = zip_path.stat().st_size / (1024 * 1024)
print(f"✅ 已创建压缩包: {zip_path}")
print(f"   大小: {zip_size:.2f} MB")

# 总结
print("\n" + "=" * 100)
print("✅ 准备完成")
print("=" * 100)

print(f"""
📦 已创建混合版本:
   目录: {output_dir}
   压缩包: {zip_path} ({zip_size:.2f} MB)

📋 文件说明:
   • README_OFFICIAL_MIX.md - 版本说明
   • PARAMS_COMPARISON.md - 参数对比

🚀 上传到远程服务器:
   1. 使用 Cursor 拖拽上传 ultralytics_official_mix.zip
   2. 在远程执行:
      cd /root/autodl-tmp/ultralytics-main
      mv ultralytics ultralytics_backup_aggressive
      unzip ultralytics_official_mix.zip
      mv ultralytics_official_mix ultralytics
      
   3. 清理缓存:
      rm -rf ultralytics/utils/__pycache__
      rm -rf ultralytics/nn/__pycache__
      rm -rf /root/autodl-tmp/calibration_dataset/train/labels.cache
      rm -rf /root/autodl-tmp/calibration_dataset/valid/labels.cache
      
   4. 测试训练:
      python train_yolov8n_official_params.py

⚠️  关键差异:
   ✅ topk: 50 → 13 (减少3.8倍正样本)
   ✅ alpha: 0.2 → 1.0 (恢复正常分类权重)
   ✅ beta: 2.5 → 6.0 (提高IoU要求)
   ✅ gt_(-32.0) → gt_(eps) (只选择bbox内anchor)

💡 EdgeAware 功能完整保留，只是参数更合理！
""")

print("=" * 100)

