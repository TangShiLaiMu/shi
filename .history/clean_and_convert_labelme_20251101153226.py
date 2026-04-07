#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
清理异常label并将LabelMe JSON转换为YOLO格式
"""

import json
import os
from pathlib import Path
from collections import Counter
import shutil

print("="*80)
print("🔄 清理异常label并转换LabelMe JSON到YOLO格式")
print("="*80)

# ===== 配置 =====
JSON_DIR = Path("F:/PPE1/calibration_dataset/train/labels")
IMAGE_DIR = Path("F:/PPE1/calibration_dataset/train/images")
OUTPUT_LABEL_DIR = Path("datasets/labels_new")  # 新标签输出目录
BACKUP_DIR = Path("datasets/labels_backup")  # 备份旧标签

# 要删除的异常label
LABELS_TO_REMOVE = ['NO-hardhat', 'd', 'Glove']  # 注意大小写

# 类别映射（合并大小写变体，并定义class_id）
LABEL_MAPPING = {
    # 正例（有佩戴）
    'Hardhat': 0,
    'NO-Hardhat': 1,
    'Safety Vest': 2,
    'NO-Safety Vest': 3,
    'Gloves': 4,
    'NO-Gloves': 5,
    'Goggles': 6,
    'NO-Goggles': 7,
}

# 自动计算nc
nc = len(LABEL_MAPPING)

print(f"\n📝 配置:")
print(f"  JSON目录: {JSON_DIR}")
print(f"  输出目录: {OUTPUT_LABEL_DIR}")
print(f"  删除的label: {LABELS_TO_REMOVE}")
print(f"  类别数量 (nc): {nc}")

# ===== Step 1: 备份旧标签 =====
print(f"\n" + "="*80)
print(f"📦 Step 1: 备份旧标签")
print("="*80)

old_label_dir = Path("datasets/labels")
if old_label_dir.exists():
    if BACKUP_DIR.exists():
        shutil.rmtree(BACKUP_DIR)
    shutil.copytree(old_label_dir, BACKUP_DIR)
    print(f"✅ 已备份到: {BACKUP_DIR}")
else:
    print(f"⚠️  旧标签目录不存在")

# ===== Step 2: 创建输出目录 =====
OUTPUT_LABEL_DIR.mkdir(parents=True, exist_ok=True)

# ===== Step 3: 清理并转换JSON =====
print(f"\n" + "="*80)
print(f"🔄 Step 2: 清理并转换JSON文件")
print("="*80)

json_files = list(JSON_DIR.glob("*.json"))
print(f"找到 {len(json_files)} 个JSON文件")

stats = {
    'total_files': 0,
    'converted_files': 0,
    'skipped_files': 0,
    'removed_labels': Counter(),
    'converted_labels': Counter(),
    'errors': []
}

for json_file in json_files:
    stats['total_files'] += 1
    
    try:
        # 读取JSON
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if 'shapes' not in data:
            stats['skipped_files'] += 1
            continue
        
        # 获取图像尺寸
        img_width = data.get('imageWidth', 0)
        img_height = data.get('imageHeight', 0)
        
        if img_width == 0 or img_height == 0:
            stats['errors'].append(f"{json_file.name}: 缺少图像尺寸")
            stats['skipped_files'] += 1
            continue
        
        # 转换标注
        yolo_lines = []
        for shape in data['shapes']:
            label = shape.get('label', '').strip()
            
            # 删除异常label
            if label in LABELS_TO_REMOVE:
                stats['removed_labels'][label] += 1
                continue
            
            # 检查label是否在映射表中
            if label not in LABEL_MAPPING:
                stats['errors'].append(f"{json_file.name}: 未知label '{label}'")
                continue
            
            class_id = LABEL_MAPPING[label]
            stats['converted_labels'][label] += 1
            
            # 获取点坐标
            points = shape.get('points', [])
            if len(points) < 2:
                continue
            
            # 计算bbox
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            
            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)
            
            # 转换为YOLO格式（归一化）
            x_center = (xmin + xmax) / 2 / img_width
            y_center = (ymin + ymax) / 2 / img_height
            width = (xmax - xmin) / img_width
            height = (ymax - ymin) / img_height
            
            # 确保在[0,1]范围内
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            width = max(0, min(1, width))
            height = max(0, min(1, height))
            
            # 写入YOLO格式
            yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        # 保存.txt文件
        if yolo_lines:
            txt_filename = json_file.stem + '.txt'
            txt_path = OUTPUT_LABEL_DIR / txt_filename
            
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.writelines(yolo_lines)
            
            stats['converted_files'] += 1
        else:
            stats['skipped_files'] += 1
            
    except Exception as e:
        stats['errors'].append(f"{json_file.name}: {e}")
        stats['skipped_files'] += 1

# ===== Step 4: 统计结果 =====
print(f"\n" + "="*80)
print(f"📊 转换统计")
print("="*80)

print(f"\n文件统计:")
print(f"  总文件数: {stats['total_files']}")
print(f"  成功转换: {stats['converted_files']}")
print(f"  跳过文件: {stats['skipped_files']}")

print(f"\n删除的异常label:")
for label, count in stats['removed_labels'].items():
    print(f"  - '{label}': {count} 个")

print(f"\n转换的label:")
for label, count in sorted(stats['converted_labels'].items(), key=lambda x: LABEL_MAPPING[x[0]]):
    class_id = LABEL_MAPPING[label]
    print(f"  {class_id}. '{label}': {count} 个")

if stats['errors']:
    print(f"\n⚠️  错误 ({len(stats['errors'])} 个):")
    for error in stats['errors'][:10]:
        print(f"  - {error}")
    if len(stats['errors']) > 10:
        print(f"  ... 还有 {len(stats['errors'])-10} 个错误")

# ===== Step 5: 生成新的safe.yaml =====
print(f"\n" + "="*80)
print(f"📝 Step 3: 生成新的safe.yaml")
print("="*80)

yaml_content = f"""# Ultralytics YOLO 🚀, AGPL-3.0 license
# PPE (Personal Protective Equipment) Dataset - 完整版
# 从LabelMe JSON转换而来

train: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\train_clean.txt
val: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\val_clean.txt
test: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\test_clean.txt

# Classes configuration
nc: {nc}  # 类别数量

# Fourier Transform (FT) configuration
ft_coef: 4
lamda: 1.2
d0: 2.2

# Classes (PPE Detection)
names: [
"""

for label, class_id in sorted(LABEL_MAPPING.items(), key=lambda x: x[1]):
    count = stats['converted_labels'].get(label, 0)
    yaml_content += f"  '{label}',  # {class_id} - {count} 个目标\n"

yaml_content += "]\n"

# 保存新的safe.yaml
new_yaml_path = Path("datasets/safe_new.yaml")
with open(new_yaml_path, 'w', encoding='utf-8') as f:
    f.write(yaml_content)

print(f"✅ 新配置已保存到: {new_yaml_path}")

# ===== Step 6: 应用新标签 =====
print(f"\n" + "="*80)
print(f"🔄 Step 4: 应用新标签")
print("="*80)

print(f"""
下一步操作：

1. 检查新标签
   cd datasets/labels_new
   head *.txt | head -20

2. 如果确认无误，替换旧标签:
   # 删除旧标签
   rm -rf datasets/labels
   # 使用新标签
   mv datasets/labels_new datasets/labels

3. 更新safe.yaml:
   cp datasets/safe_new.yaml datasets/safe.yaml

4. 删除旧缓存:
   rm -f F:/PPE1/calibration_dataset/train/labels.cache
   rm -f F:/PPE1/calibration_dataset/valid/labels.cache
   rm -f datasets/labels.cache

5. 重新生成FT标签:
   python generate_ft_labels_for_ppe.py

6. 重新训练:
   yolo detect train \\
     data=datasets/safe.yaml \\
     model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \\
     batch=4 \\
     epochs=100 \\
     device=0

预期效果:
  - nc从14改为{nc}
  - 使用所有{nc}个类别
  - cls_loss初始值会正常（不再爆炸）
""")

print("="*80)
print(f"✅ 转换完成！")
print(f"   新标签: {OUTPUT_LABEL_DIR}")
print(f"   新配置: {new_yaml_path}")
print(f"   备份: {BACKUP_DIR}")
print("="*80)


# -*- coding: utf-8 -*-
"""
清理异常label并将LabelMe JSON转换为YOLO格式
"""

import json
import os
from pathlib import Path
from collections import Counter
import shutil

print("="*80)
print("🔄 清理异常label并转换LabelMe JSON到YOLO格式")
print("="*80)

# ===== 配置 =====
JSON_DIR = Path("F:/PPE1/calibration_dataset/train/labels")
IMAGE_DIR = Path("F:/PPE1/calibration_dataset/train/images")
OUTPUT_LABEL_DIR = Path("datasets/labels_new")  # 新标签输出目录
BACKUP_DIR = Path("datasets/labels_backup")  # 备份旧标签

# 要删除的异常label
LABELS_TO_REMOVE = ['NO-hardhat', 'd', 'Glove']  # 注意大小写

# 类别映射（合并大小写变体，并定义class_id）
LABEL_MAPPING = {
    # 正例（有佩戴）
    'Hardhat': 0,
    'NO-Hardhat': 1,
    'Safety Vest': 2,
    'NO-Safety Vest': 3,
    'Gloves': 4,
    'NO-Gloves': 5,
    'Goggles': 6,
    'NO-Goggles': 7,
}

# 自动计算nc
nc = len(LABEL_MAPPING)

print(f"\n📝 配置:")
print(f"  JSON目录: {JSON_DIR}")
print(f"  输出目录: {OUTPUT_LABEL_DIR}")
print(f"  删除的label: {LABELS_TO_REMOVE}")
print(f"  类别数量 (nc): {nc}")

# ===== Step 1: 备份旧标签 =====
print(f"\n" + "="*80)
print(f"📦 Step 1: 备份旧标签")
print("="*80)

old_label_dir = Path("datasets/labels")
if old_label_dir.exists():
    if BACKUP_DIR.exists():
        shutil.rmtree(BACKUP_DIR)
    shutil.copytree(old_label_dir, BACKUP_DIR)
    print(f"✅ 已备份到: {BACKUP_DIR}")
else:
    print(f"⚠️  旧标签目录不存在")

# ===== Step 2: 创建输出目录 =====
OUTPUT_LABEL_DIR.mkdir(parents=True, exist_ok=True)

# ===== Step 3: 清理并转换JSON =====
print(f"\n" + "="*80)
print(f"🔄 Step 2: 清理并转换JSON文件")
print("="*80)

json_files = list(JSON_DIR.glob("*.json"))
print(f"找到 {len(json_files)} 个JSON文件")

stats = {
    'total_files': 0,
    'converted_files': 0,
    'skipped_files': 0,
    'removed_labels': Counter(),
    'converted_labels': Counter(),
    'errors': []
}

for json_file in json_files:
    stats['total_files'] += 1
    
    try:
        # 读取JSON
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if 'shapes' not in data:
            stats['skipped_files'] += 1
            continue
        
        # 获取图像尺寸
        img_width = data.get('imageWidth', 0)
        img_height = data.get('imageHeight', 0)
        
        if img_width == 0 or img_height == 0:
            stats['errors'].append(f"{json_file.name}: 缺少图像尺寸")
            stats['skipped_files'] += 1
            continue
        
        # 转换标注
        yolo_lines = []
        for shape in data['shapes']:
            label = shape.get('label', '').strip()
            
            # 删除异常label
            if label in LABELS_TO_REMOVE:
                stats['removed_labels'][label] += 1
                continue
            
            # 检查label是否在映射表中
            if label not in LABEL_MAPPING:
                stats['errors'].append(f"{json_file.name}: 未知label '{label}'")
                continue
            
            class_id = LABEL_MAPPING[label]
            stats['converted_labels'][label] += 1
            
            # 获取点坐标
            points = shape.get('points', [])
            if len(points) < 2:
                continue
            
            # 计算bbox
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            
            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)
            
            # 转换为YOLO格式（归一化）
            x_center = (xmin + xmax) / 2 / img_width
            y_center = (ymin + ymax) / 2 / img_height
            width = (xmax - xmin) / img_width
            height = (ymax - ymin) / img_height
            
            # 确保在[0,1]范围内
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            width = max(0, min(1, width))
            height = max(0, min(1, height))
            
            # 写入YOLO格式
            yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        # 保存.txt文件
        if yolo_lines:
            txt_filename = json_file.stem + '.txt'
            txt_path = OUTPUT_LABEL_DIR / txt_filename
            
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.writelines(yolo_lines)
            
            stats['converted_files'] += 1
        else:
            stats['skipped_files'] += 1
            
    except Exception as e:
        stats['errors'].append(f"{json_file.name}: {e}")
        stats['skipped_files'] += 1

# ===== Step 4: 统计结果 =====
print(f"\n" + "="*80)
print(f"📊 转换统计")
print("="*80)

print(f"\n文件统计:")
print(f"  总文件数: {stats['total_files']}")
print(f"  成功转换: {stats['converted_files']}")
print(f"  跳过文件: {stats['skipped_files']}")

print(f"\n删除的异常label:")
for label, count in stats['removed_labels'].items():
    print(f"  - '{label}': {count} 个")

print(f"\n转换的label:")
for label, count in sorted(stats['converted_labels'].items(), key=lambda x: LABEL_MAPPING[x[0]]):
    class_id = LABEL_MAPPING[label]
    print(f"  {class_id}. '{label}': {count} 个")

if stats['errors']:
    print(f"\n⚠️  错误 ({len(stats['errors'])} 个):")
    for error in stats['errors'][:10]:
        print(f"  - {error}")
    if len(stats['errors']) > 10:
        print(f"  ... 还有 {len(stats['errors'])-10} 个错误")

# ===== Step 5: 生成新的safe.yaml =====
print(f"\n" + "="*80)
print(f"📝 Step 3: 生成新的safe.yaml")
print("="*80)

yaml_content = f"""# Ultralytics YOLO 🚀, AGPL-3.0 license
# PPE (Personal Protective Equipment) Dataset - 完整版
# 从LabelMe JSON转换而来

train: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\train_clean.txt
val: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\val_clean.txt
test: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\test_clean.txt

# Classes configuration
nc: {nc}  # 类别数量

# Fourier Transform (FT) configuration
ft_coef: 4
lamda: 1.2
d0: 2.2

# Classes (PPE Detection)
names: [
"""

for label, class_id in sorted(LABEL_MAPPING.items(), key=lambda x: x[1]):
    count = stats['converted_labels'].get(label, 0)
    yaml_content += f"  '{label}',  # {class_id} - {count} 个目标\n"

yaml_content += "]\n"

# 保存新的safe.yaml
new_yaml_path = Path("datasets/safe_new.yaml")
with open(new_yaml_path, 'w', encoding='utf-8') as f:
    f.write(yaml_content)

print(f"✅ 新配置已保存到: {new_yaml_path}")

# ===== Step 6: 应用新标签 =====
print(f"\n" + "="*80)
print(f"🔄 Step 4: 应用新标签")
print("="*80)

print(f"""
下一步操作：

1. 检查新标签
   cd datasets/labels_new
   head *.txt | head -20

2. 如果确认无误，替换旧标签:
   # 删除旧标签
   rm -rf datasets/labels
   # 使用新标签
   mv datasets/labels_new datasets/labels

3. 更新safe.yaml:
   cp datasets/safe_new.yaml datasets/safe.yaml

4. 删除旧缓存:
   rm -f F:/PPE1/calibration_dataset/train/labels.cache
   rm -f F:/PPE1/calibration_dataset/valid/labels.cache
   rm -f datasets/labels.cache

5. 重新生成FT标签:
   python generate_ft_labels_for_ppe.py

6. 重新训练:
   yolo detect train \\
     data=datasets/safe.yaml \\
     model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \\
     batch=4 \\
     epochs=100 \\
     device=0

预期效果:
  - nc从14改为{nc}
  - 使用所有{nc}个类别
  - cls_loss初始值会正常（不再爆炸）
""")

print("="*80)
print(f"✅ 转换完成！")
print(f"   新标签: {OUTPUT_LABEL_DIR}")
print(f"   新配置: {new_yaml_path}")
print(f"   备份: {BACKUP_DIR}")
print("="*80)

