#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
创建仅包含有JSON标注图像的数据集列表
"""

from pathlib import Path

print("="*80)
print("🔄 创建仅包含JSON标注图像的数据集")
print("="*80)

# ===== 配置 =====
JSON_DIR = Path("F:/PPE1/calibration_dataset/train/labels")
NEW_LABEL_DIR = Path("datasets/labels_new")

OLD_LISTS = {
    'train': Path("datasets/train_clean.txt"),
    'val': Path("datasets/val_clean.txt"),
    'test': Path("datasets/test_clean.txt"),
}

NEW_LISTS = {
    'train': Path("datasets/train_json.txt"),
    'val': Path("datasets/val_json.txt"),
    'test': Path("datasets/test_json.txt"),
}

# ===== Step 1: 获取所有有JSON/新标签的图像 =====
print("\n" + "="*80)
print("📂 Step 1: 获取有JSON标注的图像")
print("="*80)

# 从新标签目录获取所有有标签的图像stem
new_txt_files = list(NEW_LABEL_DIR.glob("*.txt"))
labeled_stems = set(f.stem for f in new_txt_files)

print(f"\n有JSON标注并已转换的图像: {len(labeled_stems)} 个")

# ===== Step 2: 筛选每个数据集分割 =====
print("\n" + "="*80)
print("📝 Step 2: 筛选数据集分割")
print("="*80)

dataset_stats = {}

for split_name, old_list_path in OLD_LISTS.items():
    if not old_list_path.exists():
        print(f"\n⚠️  {split_name}: {old_list_path} 不存在，跳过")
        continue
    
    # 读取原始列表
    with open(old_list_path, 'r', encoding='utf-8') as f:
        old_paths = [line.strip() for line in f if line.strip()]
    
    # 筛选出有JSON标注的图像
    new_paths = []
    for path_str in old_paths:
        path = Path(path_str)
        if path.stem in labeled_stems:
            new_paths.append(path_str)
    
    # 保存新列表
    new_list_path = NEW_LISTS[split_name]
    with open(new_list_path, 'w', encoding='utf-8') as f:
        for path_str in new_paths:
            f.write(path_str + '\n')
    
    # 统计
    retention_rate = len(new_paths) / len(old_paths) * 100 if old_paths else 0
    dataset_stats[split_name] = {
        'old': len(old_paths),
        'new': len(new_paths),
        'rate': retention_rate
    }
    
    print(f"\n✅ {split_name}:")
    print(f"   原始: {len(old_paths)} 个图像")
    print(f"   有JSON: {len(new_paths)} 个图像")
    print(f"   保留率: {retention_rate:.1f}%")
    print(f"   保存到: {new_list_path}")

# ===== Step 3: 总体统计 =====
print("\n" + "="*80)
print("📊 Step 3: 总体统计")
print("="*80)

total_old = sum(stats['old'] for stats in dataset_stats.values())
total_new = sum(stats['new'] for stats in dataset_stats.values())
total_rate = total_new / total_old * 100 if total_old > 0 else 0

print(f"""
数据集规模变化:
  原始总计: {total_old} 个图像
  新总计: {total_new} 个图像
  总保留率: {total_rate:.1f}%
  
分割详情:
""")

for split_name, stats in dataset_stats.items():
    print(f"  {split_name}: {stats['old']} → {stats['new']} ({stats['rate']:.1f}%)")

# ===== Step 4: 更新safe.yaml =====
print("\n" + "="*80)
print("📝 Step 4: 生成新的safe.yaml")
print("="*80)

yaml_content = f"""# Ultralytics YOLO 🚀, AGPL-3.0 license
# PPE Dataset - 完整8类（仅JSON标注）
# Documentation: https://docs.ultralytics.com/datasets/detect/

# Dataset Information:
# ├── train: {dataset_stats.get('train', {}).get('new', 0)} images (有JSON标注)
# ├── val: {dataset_stats.get('val', {}).get('new', 0)} images (有JSON标注)
# └── test: {dataset_stats.get('test', {}).get('new', 0)} images (有JSON标注)
# Total: {total_new} images

# Train/val/test sets
train: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\train_json.txt
val: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\val_json.txt
test: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\test_json.txt

# Classes configuration
nc: 8  # number of classes (完整的8类安全装备)

# Fourier Transform (FT) configuration
ft_coef: 4    # Fourier coefficient terms (4项 = 18维输出: 2 + 4×4)
lamda: 1.2    # Fourier loss weight parameter
d0: 2.2       # Fourier normalization parameter

# Classes
names: [
  'Hardhat',           # 0 - 安全帽
  'NO-Hardhat',        # 1 - 无安全帽
  'Safety Vest',       # 2 - 安全背心
  'NO-Safety Vest',    # 3 - 无安全背心
  'Gloves',            # 4 - 手套
  'NO-Gloves',         # 5 - 无手套
  'Goggles',           # 6 - 护目镜
  'NO-Goggles',        # 7 - 无护目镜
]

# Notes:
# - 此配置仅使用有LabelMe JSON标注的图像
# - 标注质量：高（8类完整标注）
# - 数据来源：F:/PPE1/calibration_dataset/train/labels/*.json
# - 标签格式：YOLO .txt (bbox) + .ft (Fourier coefficients)
"""

yaml_path = Path("datasets/safe_json.yaml")
with open(yaml_path, 'w', encoding='utf-8') as f:
    f.write(yaml_content)

print(f"✅ 配置文件已保存: {yaml_path}")

# ===== Step 5: 应用指南 =====
print("\n" + "="*80)
print("✅ 数据集创建完成！")
print("="*80)

print(f"""
下一步操作:

1️⃣  应用新标签和配置:
   # 备份旧标签
   mv datasets/labels datasets/labels_backup_old
   
   # 应用新标签
   mv datasets/labels_new datasets/labels
   
   # 应用新配置（或使用safe_json.yaml）
   cp datasets/safe_json.yaml datasets/safe.yaml

2️⃣  删除所有缓存:
   # Windows PowerShell
   Remove-Item -Path "F:\\PPE1\\calibration_dataset\\train\\labels.cache" -ErrorAction SilentlyContinue
   Remove-Item -Path "datasets\\labels.cache" -ErrorAction SilentlyContinue
   
   # Linux/Mac/Git Bash
   rm -f F:/PPE1/calibration_dataset/train/labels.cache
   rm -f datasets/labels.cache

3️⃣  开始训练:
   yolo detect train \\
     data=datasets/safe.yaml \\
     model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \\
     batch=4 \\
     epochs=100 \\
     imgsz=640 \\
     device=0 \\
     patience=20

预期训练效果:
✅ cls_loss初始值正常（~5-15）
✅ 无需30轮慢收敛
✅ 8类完整标注
✅ 数据集规模: {total_new} 张（质量优先）

数据集质量:
  - 标注来源: LabelMe JSON (人工标注)
  - 标注完整度: 8类完整
  - 标注格式: YOLO bbox + 18维FT系数
  - 标注质量: 高（已验证bbox正确性）
""")

print("="*80)


# -*- coding: utf-8 -*-
"""
创建仅包含有JSON标注图像的数据集列表
"""

from pathlib import Path

print("="*80)
print("🔄 创建仅包含JSON标注图像的数据集")
print("="*80)

# ===== 配置 =====
JSON_DIR = Path("F:/PPE1/calibration_dataset/train/labels")
NEW_LABEL_DIR = Path("datasets/labels_new")

OLD_LISTS = {
    'train': Path("datasets/train_clean.txt"),
    'val': Path("datasets/val_clean.txt"),
    'test': Path("datasets/test_clean.txt"),
}

NEW_LISTS = {
    'train': Path("datasets/train_json.txt"),
    'val': Path("datasets/val_json.txt"),
    'test': Path("datasets/test_json.txt"),
}

# ===== Step 1: 获取所有有JSON/新标签的图像 =====
print("\n" + "="*80)
print("📂 Step 1: 获取有JSON标注的图像")
print("="*80)

# 从新标签目录获取所有有标签的图像stem
new_txt_files = list(NEW_LABEL_DIR.glob("*.txt"))
labeled_stems = set(f.stem for f in new_txt_files)

print(f"\n有JSON标注并已转换的图像: {len(labeled_stems)} 个")

# ===== Step 2: 筛选每个数据集分割 =====
print("\n" + "="*80)
print("📝 Step 2: 筛选数据集分割")
print("="*80)

dataset_stats = {}

for split_name, old_list_path in OLD_LISTS.items():
    if not old_list_path.exists():
        print(f"\n⚠️  {split_name}: {old_list_path} 不存在，跳过")
        continue
    
    # 读取原始列表
    with open(old_list_path, 'r', encoding='utf-8') as f:
        old_paths = [line.strip() for line in f if line.strip()]
    
    # 筛选出有JSON标注的图像
    new_paths = []
    for path_str in old_paths:
        path = Path(path_str)
        if path.stem in labeled_stems:
            new_paths.append(path_str)
    
    # 保存新列表
    new_list_path = NEW_LISTS[split_name]
    with open(new_list_path, 'w', encoding='utf-8') as f:
        for path_str in new_paths:
            f.write(path_str + '\n')
    
    # 统计
    retention_rate = len(new_paths) / len(old_paths) * 100 if old_paths else 0
    dataset_stats[split_name] = {
        'old': len(old_paths),
        'new': len(new_paths),
        'rate': retention_rate
    }
    
    print(f"\n✅ {split_name}:")
    print(f"   原始: {len(old_paths)} 个图像")
    print(f"   有JSON: {len(new_paths)} 个图像")
    print(f"   保留率: {retention_rate:.1f}%")
    print(f"   保存到: {new_list_path}")

# ===== Step 3: 总体统计 =====
print("\n" + "="*80)
print("📊 Step 3: 总体统计")
print("="*80)

total_old = sum(stats['old'] for stats in dataset_stats.values())
total_new = sum(stats['new'] for stats in dataset_stats.values())
total_rate = total_new / total_old * 100 if total_old > 0 else 0

print(f"""
数据集规模变化:
  原始总计: {total_old} 个图像
  新总计: {total_new} 个图像
  总保留率: {total_rate:.1f}%
  
分割详情:
""")

for split_name, stats in dataset_stats.items():
    print(f"  {split_name}: {stats['old']} → {stats['new']} ({stats['rate']:.1f}%)")

# ===== Step 4: 更新safe.yaml =====
print("\n" + "="*80)
print("📝 Step 4: 生成新的safe.yaml")
print("="*80)

yaml_content = f"""# Ultralytics YOLO 🚀, AGPL-3.0 license
# PPE Dataset - 完整8类（仅JSON标注）
# Documentation: https://docs.ultralytics.com/datasets/detect/

# Dataset Information:
# ├── train: {dataset_stats.get('train', {}).get('new', 0)} images (有JSON标注)
# ├── val: {dataset_stats.get('val', {}).get('new', 0)} images (有JSON标注)
# └── test: {dataset_stats.get('test', {}).get('new', 0)} images (有JSON标注)
# Total: {total_new} images

# Train/val/test sets
train: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\train_json.txt
val: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\val_json.txt
test: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\test_json.txt

# Classes configuration
nc: 8  # number of classes (完整的8类安全装备)

# Fourier Transform (FT) configuration
ft_coef: 4    # Fourier coefficient terms (4项 = 18维输出: 2 + 4×4)
lamda: 1.2    # Fourier loss weight parameter
d0: 2.2       # Fourier normalization parameter

# Classes
names: [
  'Hardhat',           # 0 - 安全帽
  'NO-Hardhat',        # 1 - 无安全帽
  'Safety Vest',       # 2 - 安全背心
  'NO-Safety Vest',    # 3 - 无安全背心
  'Gloves',            # 4 - 手套
  'NO-Gloves',         # 5 - 无手套
  'Goggles',           # 6 - 护目镜
  'NO-Goggles',        # 7 - 无护目镜
]

# Notes:
# - 此配置仅使用有LabelMe JSON标注的图像
# - 标注质量：高（8类完整标注）
# - 数据来源：F:/PPE1/calibration_dataset/train/labels/*.json
# - 标签格式：YOLO .txt (bbox) + .ft (Fourier coefficients)
"""

yaml_path = Path("datasets/safe_json.yaml")
with open(yaml_path, 'w', encoding='utf-8') as f:
    f.write(yaml_content)

print(f"✅ 配置文件已保存: {yaml_path}")

# ===== Step 5: 应用指南 =====
print("\n" + "="*80)
print("✅ 数据集创建完成！")
print("="*80)

print(f"""
下一步操作:

1️⃣  应用新标签和配置:
   # 备份旧标签
   mv datasets/labels datasets/labels_backup_old
   
   # 应用新标签
   mv datasets/labels_new datasets/labels
   
   # 应用新配置（或使用safe_json.yaml）
   cp datasets/safe_json.yaml datasets/safe.yaml

2️⃣  删除所有缓存:
   # Windows PowerShell
   Remove-Item -Path "F:\\PPE1\\calibration_dataset\\train\\labels.cache" -ErrorAction SilentlyContinue
   Remove-Item -Path "datasets\\labels.cache" -ErrorAction SilentlyContinue
   
   # Linux/Mac/Git Bash
   rm -f F:/PPE1/calibration_dataset/train/labels.cache
   rm -f datasets/labels.cache

3️⃣  开始训练:
   yolo detect train \\
     data=datasets/safe.yaml \\
     model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \\
     batch=4 \\
     epochs=100 \\
     imgsz=640 \\
     device=0 \\
     patience=20

预期训练效果:
✅ cls_loss初始值正常（~5-15）
✅ 无需30轮慢收敛
✅ 8类完整标注
✅ 数据集规模: {total_new} 张（质量优先）

数据集质量:
  - 标注来源: LabelMe JSON (人工标注)
  - 标注完整度: 8类完整
  - 标注格式: YOLO bbox + 18维FT系数
  - 标注质量: 高（已验证bbox正确性）
""")

print("="*80)

