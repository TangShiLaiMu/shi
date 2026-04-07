#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
诊断缺失标签问题
"""

from pathlib import Path
from collections import defaultdict

print("="*80)
print("🔍 诊断标签缺失问题")
print("="*80)

# ===== 配置 =====
IMAGE_DIR = Path("F:/PPE1/calibration_dataset/train/images")
JSON_DIR = Path("F:/PPE1/calibration_dataset/train/labels")
OLD_LABEL_DIR = Path("datasets/labels")
NEW_LABEL_DIR = Path("datasets/labels_new")

# ===== Step 1: 统计文件数量 =====
print("\n" + "="*80)
print("📊 Step 1: 文件数量统计")
print("="*80)

images = []
for ext in ['*.jpg', '*.JPG', '*.png', '*.PNG']:
    images.extend(list(IMAGE_DIR.glob(ext)))

jsons = list(JSON_DIR.glob("*.json"))
old_txts = list(OLD_LABEL_DIR.glob("*.txt")) if OLD_LABEL_DIR.exists() else []
new_txts = list(NEW_LABEL_DIR.glob("*.txt"))

image_stems = set(f.stem for f in images)
json_stems = set(f.stem for f in jsons)
old_txt_stems = set(f.stem for f in old_txts)
new_txt_stems = set(f.stem for f in new_txts)

print(f"""
目录统计:
  F:/PPE1/.../train/images: {len(images)} 个图像
  F:/PPE1/.../train/labels: {len(jsons)} 个JSON
  datasets/labels (旧): {len(old_txts)} 个.txt
  datasets/labels_new (新): {len(new_txts)} 个.txt
""")

# ===== Step 2: 分析缺失情况 =====
print("="*80)
print("🔍 Step 2: 缺失情况分析")
print("="*80)

# 有图像但没有JSON
images_without_json = image_stems - json_stems
# 有图像但没有新标签
images_without_new_txt = image_stems - new_txt_stems
# 有图像有旧标签但没有JSON
images_with_old_but_no_json = (image_stems & old_txt_stems) - json_stems

print(f"""
缺失分析:
  有图像但缺少JSON: {len(images_without_json)} 个
  有图像但缺少新.txt: {len(images_without_new_txt)} 个
  有旧标签但没有JSON: {len(images_with_old_but_no_json)} 个
""")

if len(images_without_json) > 0:
    print(f"⚠️  关键问题：{len(images_without_json)} 个图像没有JSON标注！")
    print(f"   这意味着原始数据集只有部分图像有LabelMe JSON标注。")

# ===== Step 3: 检查train_clean.txt中的路径 =====
print("\n" + "="*80)
print("📂 Step 3: 检查train_clean.txt中的图像路径")
print("="*80)

train_list_file = Path("datasets/train_clean.txt")
if train_list_file.exists():
    with open(train_list_file, 'r', encoding='utf-8') as f:
        train_paths = [Path(line.strip()) for line in f if line.strip()]
    
    print(f"\ntrain_clean.txt包含 {len(train_paths)} 个图像路径")
    
    # 分析路径来源
    train_stems = set(p.stem for p in train_paths)
    
    # 检查这些图像是否都有JSON
    train_without_json = train_stems - json_stems
    train_without_new_txt = train_stems - new_txt_stems
    train_with_old_txt = train_stems & old_txt_stems
    
    print(f"""
train_clean.txt中的图像:
  总数: {len(train_paths)}
  有JSON: {len(train_stems & json_stems)} ({len(train_stems & json_stems)/len(train_stems)*100:.1f}%)
  缺少JSON: {len(train_without_json)} ({len(train_without_json)/len(train_stems)*100:.1f}%)
  有旧.txt: {len(train_with_old_txt)} ({len(train_with_old_txt)/len(train_stems)*100:.1f}%)
  有新.txt: {len(train_stems & new_txt_stems)} ({len(train_stems & new_txt_stems)/len(train_stems)*100:.1f}%)
""")
    
    # 显示示例
    if train_without_json:
        print(f"\n⚠️  train_clean.txt中缺少JSON的图像示例（前10个）:")
        for stem in list(train_without_json)[:10]:
            # 检查是否有旧标签
            has_old = stem in old_txt_stems
            old_status = "✅有旧.txt" if has_old else "❌无标签"
            print(f"  - {stem} ({old_status})")

# ===== Step 4: 检查数据集分割 =====
print("\n" + "="*80)
print("📂 Step 4: 检查数据集分割（train/val/test）")
print("="*80)

val_list_file = Path("datasets/val_clean.txt")
test_list_file = Path("datasets/test_clean.txt")

dataset_split = {
    'train': train_list_file,
    'val': val_list_file,
    'test': test_list_file
}

total_in_splits = 0
for split_name, split_file in dataset_split.items():
    if split_file.exists():
        with open(split_file, 'r', encoding='utf-8') as f:
            split_paths = [line.strip() for line in f if line.strip()]
        total_in_splits += len(split_paths)
        print(f"{split_name}_clean.txt: {len(split_paths)} 个图像")
    else:
        print(f"{split_name}_clean.txt: 不存在")

print(f"\ntrain+val+test总计: {total_in_splits} 个图像")
print(f"实际图像总数: {len(images)} 个")
print(f"差异: {len(images) - total_in_splits} 个")

# ===== Step 5: 推断问题根源 =====
print("\n" + "="*80)
print("💡 Step 5: 问题根源分析")
print("="*80)

print(f"""
根据以上分析，问题根源是：

1. 📊 数据集规模差异：
   - 旧标签目标数: 121,012
   - 新标签目标数: 15,925
   - 差异倍数: {121012/15925:.1f}x

2. 📂 JSON覆盖率：
   - 图像总数: {len(images)}
   - JSON数量: {len(jsons)}
   - 覆盖率: {len(jsons)/len(images)*100:.1f}%

3. 🔍 可能原因：
""")

if len(jsons) < len(images) * 0.6:
    print(f"""
   ⚠️  JSON文件只覆盖了约一半的图像！
   
   可能的情况：
   a) 原始数据集被分成了多个批次，只有部分批次有LabelMe JSON
   b) 有些图像使用了其他格式的标注（如YOLO txt或COCO JSON）
   c) 有些图像可能没有标注（背景图像）
   
   解决方案：
   方案A: 如果其他图像有不同格式的标注
      → 需要找到这些标注文件并转换
      → 检查 F:/PPE1/calibration_dataset/ 其他目录
   
   方案B: 如果只有这些JSON是完整标注
      → 更新 train_clean.txt/val_clean.txt/test_clean.txt
      → 只包含有JSON标注的图像
      → 接受数据集规模减小
   
   方案C: 如果旧标签是正确的
      → 对于没有JSON的图像，保留旧标签
      → 混合使用新旧标签
""")

# ===== Step 6: 建议的修复方案 =====
print("\n" + "="*80)
print("🔧 Step 6: 建议的修复方案")
print("="*80)

print(f"""
推荐方案（根据实际情况选择）:

方案1️⃣ : 仅使用有JSON标注的图像（最安全）
   优点: 标注质量高，8类完整
   缺点: 数据集规模减小到 {len(jsons)} 张
   
   步骤:
   1. 创建新的图像列表（只包含有JSON的图像）
   2. 使用新标签训练

方案2️⃣ : 检查是否有其他标注源
   检查这些目录:
   - F:/PPE1/calibration_dataset/val/labels
   - F:/PPE1/calibration_dataset/test/labels
   - F:/PPE1/calibration_dataset/annotations
   
   如果找到，分别转换

方案3️⃣ : 混合使用（不推荐，类别不一致）
   对有JSON的用新标签(8类)
   对没JSON的用旧标签(2类)
   ⚠️  会导致类别混乱！

当前最优方案: 方案1 + 检查val/test是否有独立的JSON标注
""")

print("="*80)


# -*- coding: utf-8 -*-
"""
诊断缺失标签问题
"""

from pathlib import Path
from collections import defaultdict

print("="*80)
print("🔍 诊断标签缺失问题")
print("="*80)

# ===== 配置 =====
IMAGE_DIR = Path("F:/PPE1/calibration_dataset/train/images")
JSON_DIR = Path("F:/PPE1/calibration_dataset/train/labels")
OLD_LABEL_DIR = Path("datasets/labels")
NEW_LABEL_DIR = Path("datasets/labels_new")

# ===== Step 1: 统计文件数量 =====
print("\n" + "="*80)
print("📊 Step 1: 文件数量统计")
print("="*80)

images = []
for ext in ['*.jpg', '*.JPG', '*.png', '*.PNG']:
    images.extend(list(IMAGE_DIR.glob(ext)))

jsons = list(JSON_DIR.glob("*.json"))
old_txts = list(OLD_LABEL_DIR.glob("*.txt")) if OLD_LABEL_DIR.exists() else []
new_txts = list(NEW_LABEL_DIR.glob("*.txt"))

image_stems = set(f.stem for f in images)
json_stems = set(f.stem for f in jsons)
old_txt_stems = set(f.stem for f in old_txts)
new_txt_stems = set(f.stem for f in new_txts)

print(f"""
目录统计:
  F:/PPE1/.../train/images: {len(images)} 个图像
  F:/PPE1/.../train/labels: {len(jsons)} 个JSON
  datasets/labels (旧): {len(old_txts)} 个.txt
  datasets/labels_new (新): {len(new_txts)} 个.txt
""")

# ===== Step 2: 分析缺失情况 =====
print("="*80)
print("🔍 Step 2: 缺失情况分析")
print("="*80)

# 有图像但没有JSON
images_without_json = image_stems - json_stems
# 有图像但没有新标签
images_without_new_txt = image_stems - new_txt_stems
# 有图像有旧标签但没有JSON
images_with_old_but_no_json = (image_stems & old_txt_stems) - json_stems

print(f"""
缺失分析:
  有图像但缺少JSON: {len(images_without_json)} 个
  有图像但缺少新.txt: {len(images_without_new_txt)} 个
  有旧标签但没有JSON: {len(images_with_old_but_no_json)} 个
""")

if len(images_without_json) > 0:
    print(f"⚠️  关键问题：{len(images_without_json)} 个图像没有JSON标注！")
    print(f"   这意味着原始数据集只有部分图像有LabelMe JSON标注。")

# ===== Step 3: 检查train_clean.txt中的路径 =====
print("\n" + "="*80)
print("📂 Step 3: 检查train_clean.txt中的图像路径")
print("="*80)

train_list_file = Path("datasets/train_clean.txt")
if train_list_file.exists():
    with open(train_list_file, 'r', encoding='utf-8') as f:
        train_paths = [Path(line.strip()) for line in f if line.strip()]
    
    print(f"\ntrain_clean.txt包含 {len(train_paths)} 个图像路径")
    
    # 分析路径来源
    train_stems = set(p.stem for p in train_paths)
    
    # 检查这些图像是否都有JSON
    train_without_json = train_stems - json_stems
    train_without_new_txt = train_stems - new_txt_stems
    train_with_old_txt = train_stems & old_txt_stems
    
    print(f"""
train_clean.txt中的图像:
  总数: {len(train_paths)}
  有JSON: {len(train_stems & json_stems)} ({len(train_stems & json_stems)/len(train_stems)*100:.1f}%)
  缺少JSON: {len(train_without_json)} ({len(train_without_json)/len(train_stems)*100:.1f}%)
  有旧.txt: {len(train_with_old_txt)} ({len(train_with_old_txt)/len(train_stems)*100:.1f}%)
  有新.txt: {len(train_stems & new_txt_stems)} ({len(train_stems & new_txt_stems)/len(train_stems)*100:.1f}%)
""")
    
    # 显示示例
    if train_without_json:
        print(f"\n⚠️  train_clean.txt中缺少JSON的图像示例（前10个）:")
        for stem in list(train_without_json)[:10]:
            # 检查是否有旧标签
            has_old = stem in old_txt_stems
            old_status = "✅有旧.txt" if has_old else "❌无标签"
            print(f"  - {stem} ({old_status})")

# ===== Step 4: 检查数据集分割 =====
print("\n" + "="*80)
print("📂 Step 4: 检查数据集分割（train/val/test）")
print("="*80)

val_list_file = Path("datasets/val_clean.txt")
test_list_file = Path("datasets/test_clean.txt")

dataset_split = {
    'train': train_list_file,
    'val': val_list_file,
    'test': test_list_file
}

total_in_splits = 0
for split_name, split_file in dataset_split.items():
    if split_file.exists():
        with open(split_file, 'r', encoding='utf-8') as f:
            split_paths = [line.strip() for line in f if line.strip()]
        total_in_splits += len(split_paths)
        print(f"{split_name}_clean.txt: {len(split_paths)} 个图像")
    else:
        print(f"{split_name}_clean.txt: 不存在")

print(f"\ntrain+val+test总计: {total_in_splits} 个图像")
print(f"实际图像总数: {len(images)} 个")
print(f"差异: {len(images) - total_in_splits} 个")

# ===== Step 5: 推断问题根源 =====
print("\n" + "="*80)
print("💡 Step 5: 问题根源分析")
print("="*80)

print(f"""
根据以上分析，问题根源是：

1. 📊 数据集规模差异：
   - 旧标签目标数: 121,012
   - 新标签目标数: 15,925
   - 差异倍数: {121012/15925:.1f}x

2. 📂 JSON覆盖率：
   - 图像总数: {len(images)}
   - JSON数量: {len(jsons)}
   - 覆盖率: {len(jsons)/len(images)*100:.1f}%

3. 🔍 可能原因：
""")

if len(jsons) < len(images) * 0.6:
    print(f"""
   ⚠️  JSON文件只覆盖了约一半的图像！
   
   可能的情况：
   a) 原始数据集被分成了多个批次，只有部分批次有LabelMe JSON
   b) 有些图像使用了其他格式的标注（如YOLO txt或COCO JSON）
   c) 有些图像可能没有标注（背景图像）
   
   解决方案：
   方案A: 如果其他图像有不同格式的标注
      → 需要找到这些标注文件并转换
      → 检查 F:/PPE1/calibration_dataset/ 其他目录
   
   方案B: 如果只有这些JSON是完整标注
      → 更新 train_clean.txt/val_clean.txt/test_clean.txt
      → 只包含有JSON标注的图像
      → 接受数据集规模减小
   
   方案C: 如果旧标签是正确的
      → 对于没有JSON的图像，保留旧标签
      → 混合使用新旧标签
""")

# ===== Step 6: 建议的修复方案 =====
print("\n" + "="*80)
print("🔧 Step 6: 建议的修复方案")
print("="*80)

print(f"""
推荐方案（根据实际情况选择）:

方案1️⃣ : 仅使用有JSON标注的图像（最安全）
   优点: 标注质量高，8类完整
   缺点: 数据集规模减小到 {len(jsons)} 张
   
   步骤:
   1. 创建新的图像列表（只包含有JSON的图像）
   2. 使用新标签训练

方案2️⃣ : 检查是否有其他标注源
   检查这些目录:
   - F:/PPE1/calibration_dataset/val/labels
   - F:/PPE1/calibration_dataset/test/labels
   - F:/PPE1/calibration_dataset/annotations
   
   如果找到，分别转换

方案3️⃣ : 混合使用（不推荐，类别不一致）
   对有JSON的用新标签(8类)
   对没JSON的用旧标签(2类)
   ⚠️  会导致类别混乱！

当前最优方案: 方案1 + 检查val/test是否有独立的JSON标注
""")

print("="*80)

