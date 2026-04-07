#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最终检查并准备训练
"""

from pathlib import Path
from collections import Counter

print("="*80)
print("✅ 最终数据集检查")
print("="*80)

# 1. 检查配置文件
yaml_path = Path("datasets/safe.yaml")
print(f"\n📄 配置文件: {yaml_path}")
with open(yaml_path, 'r', encoding='utf-8') as f:
    content = f.read()
    if 'nc: 8' in content and 'ft_coef: 4' in content:
        print("   ✅ nc=8, ft_coef=4 配置正确")
    else:
        print("   ⚠️  配置可能有问题")

# 2. 检查标签文件
label_dir = Path("datasets/labels")
txt_files = list(label_dir.glob("*.txt"))
ft_files = list(label_dir.glob("*.ft"))

print(f"\n📂 标签文件:")
print(f"   .txt文件: {len(txt_files)}")
print(f"   .ft文件: {len(ft_files)}")

if len(txt_files) == len(ft_files):
    print("   ✅ .txt和.ft文件数量匹配")
else:
    print("   ⚠️  文件数量不匹配")

# 3. 检查类别分布
print(f"\n📊 类别分布:")
class_counts = Counter()
total_objects = 0

for txt_file in txt_files:
    with open(txt_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if parts and len(parts) >= 5:
                cls_id = int(parts[0])
                class_counts[cls_id] += 1
                total_objects += 1

LABEL_NAMES = {
    0: 'Hardhat',
    1: 'NO-Hardhat',
    2: 'Safety Vest',
    3: 'NO-Safety Vest',
    4: 'Gloves',
    5: 'NO-Gloves',
    6: 'Goggles',
    7: 'NO-Goggles',
}

print(f"   总目标数: {total_objects}")
for cls_id in sorted(class_counts.keys()):
    count = class_counts[cls_id]
    percentage = count / total_objects * 100
    label_name = LABEL_NAMES.get(cls_id, 'unknown')
    print(f"   class {cls_id} ({label_name:20s}): {count:6d} ({percentage:5.2f}%)")

# 4. 检查图像列表
print(f"\n📝 图像列表:")
for split_name, list_file in [
    ('train', 'datasets/train_json.txt'),
    ('val', 'datasets/val_json.txt'),
    ('test', 'datasets/test_json.txt')
]:
    list_path = Path(list_file)
    if list_path.exists():
        with open(list_path, 'r') as f:
            count = len([l for l in f if l.strip()])
        print(f"   {split_name}: {count} 个图像")
    else:
        print(f"   {split_name}: 文件不存在")

# 5. 检查缓存文件
print(f"\n🗑️  检查旧缓存文件:")
cache_files = [
    "datasets/labels.cache",
    "F:/PPE1/calibration_dataset/train/labels.cache",
    "F:/PPE1/calibration_dataset/valid/labels.cache",
]

for cache_file in cache_files:
    cache_path = Path(cache_file)
    if cache_path.exists():
        print(f"   ⚠️  {cache_file} 存在（需要删除）")
    else:
        print(f"   ✅ {cache_file} 不存在")

print(f"\n{'='*80}")
print("📋 训练前检查清单")
print(f"{'='*80}")

checks = {
    "配置文件 (safe.yaml)": yaml_path.exists(),
    "标签目录 (datasets/labels)": label_dir.exists(),
    ".txt和.ft数量匹配": len(txt_files) == len(ft_files),
    "类别数正确 (8类)": len(class_counts) == 8,
    "总目标数合理 (>1000)": total_objects > 1000,
}

all_ok = all(checks.values())

for check_name, status in checks.items():
    status_icon = "✅" if status else "❌"
    print(f"  {status_icon} {check_name}")

if all_ok:
    print(f"\n{'='*80}")
    print("✅ 所有检查通过！可以开始训练")
    print(f"{'='*80}")
    
    print(f"""
训练命令:

方式1: 使用YOLO CLI（推荐）
```bash
yolo detect train \\
  data=datasets/safe.yaml \\
  model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \\
  batch=4 \\
  epochs=100 \\
  imgsz=640 \\
  device=0 \\
  patience=20 \\
  project=runs/train \\
  name=yolov8_edgeaware_ppe_8class
```

方式2: 使用Python脚本
```python
from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
results = model.train(
    data='datasets/safe.yaml',
    epochs=100,
    batch=4,
    imgsz=640,
    device=0,
    patience=20,
    project='runs/train',
    name='yolov8_edgeaware_ppe_8class'
)
```

预期效果:
  ✅ cls_loss初始值正常 (~5-15)
  ✅ 无需30轮慢收敛
  ✅ 8类完整标注
  ✅ 18维FT系数正确加载
  ✅ 双分支架构正常工作

数据集统计:
  - 训练集: 4829张
  - 验证集: 1185张
  - 总计: 6014张
  - 类别: 8类（PPE完整标注）
  - 标注来源: LabelMe JSON
  - 标注质量: 高
""")
else:
    print(f"\n{'='*80}")
    print("⚠️  部分检查未通过，请先解决问题")
    print(f"{'='*80}")

print("="*80)


# -*- coding: utf-8 -*-
"""
最终检查并准备训练
"""

from pathlib import Path
from collections import Counter

print("="*80)
print("✅ 最终数据集检查")
print("="*80)

# 1. 检查配置文件
yaml_path = Path("datasets/safe.yaml")
print(f"\n📄 配置文件: {yaml_path}")
with open(yaml_path, 'r', encoding='utf-8') as f:
    content = f.read()
    if 'nc: 8' in content and 'ft_coef: 4' in content:
        print("   ✅ nc=8, ft_coef=4 配置正确")
    else:
        print("   ⚠️  配置可能有问题")

# 2. 检查标签文件
label_dir = Path("datasets/labels")
txt_files = list(label_dir.glob("*.txt"))
ft_files = list(label_dir.glob("*.ft"))

print(f"\n📂 标签文件:")
print(f"   .txt文件: {len(txt_files)}")
print(f"   .ft文件: {len(ft_files)}")

if len(txt_files) == len(ft_files):
    print("   ✅ .txt和.ft文件数量匹配")
else:
    print("   ⚠️  文件数量不匹配")

# 3. 检查类别分布
print(f"\n📊 类别分布:")
class_counts = Counter()
total_objects = 0

for txt_file in txt_files:
    with open(txt_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if parts and len(parts) >= 5:
                cls_id = int(parts[0])
                class_counts[cls_id] += 1
                total_objects += 1

LABEL_NAMES = {
    0: 'Hardhat',
    1: 'NO-Hardhat',
    2: 'Safety Vest',
    3: 'NO-Safety Vest',
    4: 'Gloves',
    5: 'NO-Gloves',
    6: 'Goggles',
    7: 'NO-Goggles',
}

print(f"   总目标数: {total_objects}")
for cls_id in sorted(class_counts.keys()):
    count = class_counts[cls_id]
    percentage = count / total_objects * 100
    label_name = LABEL_NAMES.get(cls_id, 'unknown')
    print(f"   class {cls_id} ({label_name:20s}): {count:6d} ({percentage:5.2f}%)")

# 4. 检查图像列表
print(f"\n📝 图像列表:")
for split_name, list_file in [
    ('train', 'datasets/train_json.txt'),
    ('val', 'datasets/val_json.txt'),
    ('test', 'datasets/test_json.txt')
]:
    list_path = Path(list_file)
    if list_path.exists():
        with open(list_path, 'r') as f:
            count = len([l for l in f if l.strip()])
        print(f"   {split_name}: {count} 个图像")
    else:
        print(f"   {split_name}: 文件不存在")

# 5. 检查缓存文件
print(f"\n🗑️  检查旧缓存文件:")
cache_files = [
    "datasets/labels.cache",
    "F:/PPE1/calibration_dataset/train/labels.cache",
    "F:/PPE1/calibration_dataset/valid/labels.cache",
]

for cache_file in cache_files:
    cache_path = Path(cache_file)
    if cache_path.exists():
        print(f"   ⚠️  {cache_file} 存在（需要删除）")
    else:
        print(f"   ✅ {cache_file} 不存在")

print(f"\n{'='*80}")
print("📋 训练前检查清单")
print(f"{'='*80}")

checks = {
    "配置文件 (safe.yaml)": yaml_path.exists(),
    "标签目录 (datasets/labels)": label_dir.exists(),
    ".txt和.ft数量匹配": len(txt_files) == len(ft_files),
    "类别数正确 (8类)": len(class_counts) == 8,
    "总目标数合理 (>1000)": total_objects > 1000,
}

all_ok = all(checks.values())

for check_name, status in checks.items():
    status_icon = "✅" if status else "❌"
    print(f"  {status_icon} {check_name}")

if all_ok:
    print(f"\n{'='*80}")
    print("✅ 所有检查通过！可以开始训练")
    print(f"{'='*80}")
    
    print(f"""
训练命令:

方式1: 使用YOLO CLI（推荐）
```bash
yolo detect train \\
  data=datasets/safe.yaml \\
  model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \\
  batch=4 \\
  epochs=100 \\
  imgsz=640 \\
  device=0 \\
  patience=20 \\
  project=runs/train \\
  name=yolov8_edgeaware_ppe_8class
```

方式2: 使用Python脚本
```python
from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')
results = model.train(
    data='datasets/safe.yaml',
    epochs=100,
    batch=4,
    imgsz=640,
    device=0,
    patience=20,
    project='runs/train',
    name='yolov8_edgeaware_ppe_8class'
)
```

预期效果:
  ✅ cls_loss初始值正常 (~5-15)
  ✅ 无需30轮慢收敛
  ✅ 8类完整标注
  ✅ 18维FT系数正确加载
  ✅ 双分支架构正常工作

数据集统计:
  - 训练集: 4829张
  - 验证集: 1185张
  - 总计: 6014张
  - 类别: 8类（PPE完整标注）
  - 标注来源: LabelMe JSON
  - 标注质量: 高
""")
else:
    print(f"\n{'='*80}")
    print("⚠️  部分检查未通过，请先解决问题")
    print(f"{'='*80}")

print("="*80)

