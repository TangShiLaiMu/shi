#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
详细验证转换结果：检查对应关系、bbox正确性、类别分布
"""

import cv2
import numpy as np
from pathlib import Path
from collections import Counter
import random

print("="*80)
print("🔍 详细验证转换结果")
print("="*80)

# ===== 配置 =====
IMAGE_DIR = Path("F:/PPE1/calibration_dataset/train/images")
OLD_LABEL_DIR = Path("datasets/labels")  # 旧标签（2类）
NEW_LABEL_DIR = Path("datasets/labels_new")  # 新标签（8类）

# ===== Step 1: 文件对应关系检查 =====
print("\n" + "="*80)
print("📂 Step 1: 文件对应关系检查")
print("="*80)

images = []
for ext in ['*.jpg', '*.JPG', '*.png', '*.PNG']:
    images.extend(list(IMAGE_DIR.glob(ext)))

old_labels = list(OLD_LABEL_DIR.glob("*.txt")) if OLD_LABEL_DIR.exists() else []
new_labels = list(NEW_LABEL_DIR.glob("*.txt"))
new_fts = list(NEW_LABEL_DIR.glob("*.ft"))

image_stems = set(f.stem for f in images)
old_label_stems = set(f.stem for f in old_labels)
new_label_stems = set(f.stem for f in new_labels)
new_ft_stems = set(f.stem for f in new_fts)

print(f"\n文件统计:")
print(f"  图像文件: {len(images)}")
print(f"  旧标签(.txt): {len(old_labels)}")
print(f"  新标签(.txt): {len(new_labels)}")
print(f"  新FT标签(.ft): {len(new_fts)}")

# 检查对应
missing_txt = image_stems - new_label_stems
missing_ft = new_label_stems - new_ft_stems
extra_txt = new_label_stems - image_stems

if missing_txt:
    print(f"\n⚠️  有图像但缺少.txt: {len(missing_txt)} 个")
else:
    print(f"\n✅ 所有图像都有对应的.txt标签")

if missing_ft:
    print(f"⚠️  有.txt但缺少.ft: {len(missing_ft)} 个")
else:
    print(f"✅ 所有.txt都有对应的.ft标签")

if extra_txt:
    print(f"⚠️  有.txt但没有图像: {len(extra_txt)} 个")

# ===== Step 2: 类别分布对比 =====
print("\n" + "="*80)
print("📊 Step 2: 类别分布对比（旧 vs 新）")
print("="*80)

def count_classes(label_dir):
    """统计标签文件中的类别分布"""
    class_ids = []
    total_objects = 0
    
    for txt_file in label_dir.glob("*.txt"):
        try:
            with open(txt_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts and len(parts) >= 5:
                        cls_id = int(parts[0])
                        class_ids.append(cls_id)
                        total_objects += 1
        except:
            continue
    
    return Counter(class_ids), total_objects

if OLD_LABEL_DIR.exists():
    old_classes, old_total = count_classes(OLD_LABEL_DIR)
    print(f"\n旧标签 (datasets/labels):")
    print(f"  总目标数: {old_total}")
    for cls_id in sorted(old_classes.keys()):
        count = old_classes[cls_id]
        percentage = count / old_total * 100 if old_total > 0 else 0
        print(f"  class_id {cls_id}: {count:6d} ({percentage:5.2f}%)")

new_classes, new_total = count_classes(NEW_LABEL_DIR)
print(f"\n新标签 (datasets/labels_new):")
print(f"  总目标数: {new_total}")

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

for cls_id in sorted(new_classes.keys()):
    count = new_classes[cls_id]
    percentage = count / new_total * 100 if new_total > 0 else 0
    label_name = LABEL_NAMES.get(cls_id, 'unknown')
    print(f"  class_id {cls_id} ({label_name}): {count:6d} ({percentage:5.2f}%)")

# ===== Step 3: bbox正确性验证（随机抽查50个）=====
print("\n" + "="*80)
print("🔍 Step 3: bbox正确性验证（随机抽查50个）")
print("="*80)

sample_images = random.sample(images, min(50, len(images)))

bbox_issues = []
coord_out_of_range = 0
valid_checks = 0

for img_path in sample_images:
    try:
        # 读取图像
        img = cv2.imread(str(img_path))
        if img is None:
            bbox_issues.append(f"{img_path.name}: 无法读取图像")
            continue
        
        h, w = img.shape[:2]
        
        # 读取标签
        txt_path = NEW_LABEL_DIR / (img_path.stem + '.txt')
        if not txt_path.exists():
            bbox_issues.append(f"{img_path.name}: 缺少标签文件")
            continue
        
        with open(txt_path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                parts = line.strip().split()
                if not parts or len(parts) < 5:
                    continue
                
                try:
                    cls_id = int(parts[0])
                    x_norm, y_norm, w_norm, h_norm = map(float, parts[1:5])
                    
                    valid_checks += 1
                    
                    # 检查归一化坐标是否在[0,1]范围
                    if not (0 <= x_norm <= 1 and 0 <= y_norm <= 1 and 
                           0 < w_norm <= 1 and 0 < h_norm <= 1):
                        bbox_issues.append(
                            f"{img_path.name}:行{line_num}: 坐标超出[0,1]: "
                            f"[{x_norm:.3f}, {y_norm:.3f}, {w_norm:.3f}, {h_norm:.3f}]"
                        )
                        coord_out_of_range += 1
                    
                    # 检查类别ID
                    if cls_id not in LABEL_NAMES:
                        bbox_issues.append(
                            f"{img_path.name}:行{line_num}: 无效class_id={cls_id}"
                        )
                    
                    # 转换回像素坐标检查
                    x_pixel = x_norm * w
                    y_pixel = y_norm * h
                    w_pixel = w_norm * w
                    h_pixel = h_norm * h
                    
                    if w_pixel < 1 or h_pixel < 1:
                        bbox_issues.append(
                            f"{img_path.name}:行{line_num}: bbox太小 "
                            f"({w_pixel:.1f}x{h_pixel:.1f} pixels)"
                        )
                    
                except ValueError as e:
                    bbox_issues.append(f"{img_path.name}:行{line_num}: 解析错误 {e}")
                    
    except Exception as e:
        bbox_issues.append(f"{img_path.name}: {e}")

print(f"\n检查结果:")
print(f"  抽查图像: {len(sample_images)}")
print(f"  检查的bbox: {valid_checks}")
print(f"  发现问题: {len(bbox_issues)}")

if bbox_issues:
    print(f"\n⚠️  问题详情 (前20个):")
    for issue in bbox_issues[:20]:
        print(f"  - {issue}")
    if len(bbox_issues) > 20:
        print(f"  ... 还有 {len(bbox_issues)-20} 个问题")
else:
    print(f"\n✅ 所有检查的bbox都正确！")

# ===== Step 4: FT标签格式验证 =====
print("\n" + "="*80)
print("🔍 Step 4: FT标签格式验证（抽查10个）")
print("="*80)

sample_fts = random.sample(list(NEW_LABEL_DIR.glob("*.ft")), min(10, len(new_fts)))

ft_issues = []
for ft_path in sample_fts:
    try:
        with open(ft_path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                parts = line.strip().split()
                if not parts:
                    continue
                
                cls_id = int(parts[0])
                ft_coeffs = list(map(float, parts[1:]))
                
                # FT系数应该是 2 + 4*terms = 2 + 4*4 = 18 维
                expected_dims = 2 + 4 * 4
                if len(ft_coeffs) != expected_dims:
                    ft_issues.append(
                        f"{ft_path.name}:行{line_num}: FT系数维度错误 "
                        f"(期望{expected_dims}, 实际{len(ft_coeffs)})"
                    )
                
                # 检查类别ID
                if cls_id not in LABEL_NAMES:
                    ft_issues.append(f"{ft_path.name}:行{line_num}: 无效class_id={cls_id}")
                
    except Exception as e:
        ft_issues.append(f"{ft_path.name}: {e}")

if ft_issues:
    print(f"\n⚠️  发现 {len(ft_issues)} 个FT格式问题:")
    for issue in ft_issues:
        print(f"  - {issue}")
else:
    print(f"\n✅ FT标签格式全部正确（18维傅里叶系数）")

# ===== 总结 =====
print("\n" + "="*80)
print("📋 验证总结")
print("="*80)

all_ok = (
    len(missing_txt) == 0 and
    len(missing_ft) == 0 and
    len(bbox_issues) == 0 and
    len(ft_issues) == 0
)

if all_ok:
    print(f"""
✅ 转换完全成功！

统计:
  - 图像: {len(images)}
  - 新标签: {len(new_labels)} (.txt) + {len(new_fts)} (.ft)
  - 类别数: {len(new_classes)} (从2个增加到{len(new_classes)}个)
  - 总目标数: {new_total}
  - bbox检查: {valid_checks} 个全部正确
  - FT格式: 18维傅里叶系数正确

可以安全应用新标签！

下一步:
1. 备份并应用新标签:
   rm -rf datasets/labels_backup
   mv datasets/labels datasets/labels_backup
   mv datasets/labels_new datasets/labels

2. 应用新配置:
   cp datasets/safe_new.yaml datasets/safe.yaml

3. 删除缓存并训练:
   rm -f F:/PPE1/calibration_dataset/train/labels.cache
   rm -f datasets/labels.cache
   
   yolo detect train \\
     data=datasets/safe.yaml \\
     model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \\
     batch=4 \\
     epochs=100 \\
     device=0

预期效果:
  - nc=8 (正确的类别数)
  - cls_loss初始值会正常（~5-15）
  - 不再需要30轮收敛
""")
else:
    print(f"""
⚠️  发现一些问题，需要检查:

问题统计:
  - 缺少.txt: {len(missing_txt)}
  - 缺少.ft: {len(missing_ft)}
  - bbox问题: {len(bbox_issues)}
  - FT格式问题: {len(ft_issues)}

建议:
  1. 检查上面列出的具体问题
  2. 修复后重新运行转换脚本
  3. 再次运行此验证脚本
""")

print("="*80)


# -*- coding: utf-8 -*-
"""
详细验证转换结果：检查对应关系、bbox正确性、类别分布
"""

import cv2
import numpy as np
from pathlib import Path
from collections import Counter
import random

print("="*80)
print("🔍 详细验证转换结果")
print("="*80)

# ===== 配置 =====
IMAGE_DIR = Path("F:/PPE1/calibration_dataset/train/images")
OLD_LABEL_DIR = Path("datasets/labels")  # 旧标签（2类）
NEW_LABEL_DIR = Path("datasets/labels_new")  # 新标签（8类）

# ===== Step 1: 文件对应关系检查 =====
print("\n" + "="*80)
print("📂 Step 1: 文件对应关系检查")
print("="*80)

images = []
for ext in ['*.jpg', '*.JPG', '*.png', '*.PNG']:
    images.extend(list(IMAGE_DIR.glob(ext)))

old_labels = list(OLD_LABEL_DIR.glob("*.txt")) if OLD_LABEL_DIR.exists() else []
new_labels = list(NEW_LABEL_DIR.glob("*.txt"))
new_fts = list(NEW_LABEL_DIR.glob("*.ft"))

image_stems = set(f.stem for f in images)
old_label_stems = set(f.stem for f in old_labels)
new_label_stems = set(f.stem for f in new_labels)
new_ft_stems = set(f.stem for f in new_fts)

print(f"\n文件统计:")
print(f"  图像文件: {len(images)}")
print(f"  旧标签(.txt): {len(old_labels)}")
print(f"  新标签(.txt): {len(new_labels)}")
print(f"  新FT标签(.ft): {len(new_fts)}")

# 检查对应
missing_txt = image_stems - new_label_stems
missing_ft = new_label_stems - new_ft_stems
extra_txt = new_label_stems - image_stems

if missing_txt:
    print(f"\n⚠️  有图像但缺少.txt: {len(missing_txt)} 个")
else:
    print(f"\n✅ 所有图像都有对应的.txt标签")

if missing_ft:
    print(f"⚠️  有.txt但缺少.ft: {len(missing_ft)} 个")
else:
    print(f"✅ 所有.txt都有对应的.ft标签")

if extra_txt:
    print(f"⚠️  有.txt但没有图像: {len(extra_txt)} 个")

# ===== Step 2: 类别分布对比 =====
print("\n" + "="*80)
print("📊 Step 2: 类别分布对比（旧 vs 新）")
print("="*80)

def count_classes(label_dir):
    """统计标签文件中的类别分布"""
    class_ids = []
    total_objects = 0
    
    for txt_file in label_dir.glob("*.txt"):
        try:
            with open(txt_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts and len(parts) >= 5:
                        cls_id = int(parts[0])
                        class_ids.append(cls_id)
                        total_objects += 1
        except:
            continue
    
    return Counter(class_ids), total_objects

if OLD_LABEL_DIR.exists():
    old_classes, old_total = count_classes(OLD_LABEL_DIR)
    print(f"\n旧标签 (datasets/labels):")
    print(f"  总目标数: {old_total}")
    for cls_id in sorted(old_classes.keys()):
        count = old_classes[cls_id]
        percentage = count / old_total * 100 if old_total > 0 else 0
        print(f"  class_id {cls_id}: {count:6d} ({percentage:5.2f}%)")

new_classes, new_total = count_classes(NEW_LABEL_DIR)
print(f"\n新标签 (datasets/labels_new):")
print(f"  总目标数: {new_total}")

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

for cls_id in sorted(new_classes.keys()):
    count = new_classes[cls_id]
    percentage = count / new_total * 100 if new_total > 0 else 0
    label_name = LABEL_NAMES.get(cls_id, 'unknown')
    print(f"  class_id {cls_id} ({label_name}): {count:6d} ({percentage:5.2f}%)")

# ===== Step 3: bbox正确性验证（随机抽查50个）=====
print("\n" + "="*80)
print("🔍 Step 3: bbox正确性验证（随机抽查50个）")
print("="*80)

sample_images = random.sample(images, min(50, len(images)))

bbox_issues = []
coord_out_of_range = 0
valid_checks = 0

for img_path in sample_images:
    try:
        # 读取图像
        img = cv2.imread(str(img_path))
        if img is None:
            bbox_issues.append(f"{img_path.name}: 无法读取图像")
            continue
        
        h, w = img.shape[:2]
        
        # 读取标签
        txt_path = NEW_LABEL_DIR / (img_path.stem + '.txt')
        if not txt_path.exists():
            bbox_issues.append(f"{img_path.name}: 缺少标签文件")
            continue
        
        with open(txt_path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                parts = line.strip().split()
                if not parts or len(parts) < 5:
                    continue
                
                try:
                    cls_id = int(parts[0])
                    x_norm, y_norm, w_norm, h_norm = map(float, parts[1:5])
                    
                    valid_checks += 1
                    
                    # 检查归一化坐标是否在[0,1]范围
                    if not (0 <= x_norm <= 1 and 0 <= y_norm <= 1 and 
                           0 < w_norm <= 1 and 0 < h_norm <= 1):
                        bbox_issues.append(
                            f"{img_path.name}:行{line_num}: 坐标超出[0,1]: "
                            f"[{x_norm:.3f}, {y_norm:.3f}, {w_norm:.3f}, {h_norm:.3f}]"
                        )
                        coord_out_of_range += 1
                    
                    # 检查类别ID
                    if cls_id not in LABEL_NAMES:
                        bbox_issues.append(
                            f"{img_path.name}:行{line_num}: 无效class_id={cls_id}"
                        )
                    
                    # 转换回像素坐标检查
                    x_pixel = x_norm * w
                    y_pixel = y_norm * h
                    w_pixel = w_norm * w
                    h_pixel = h_norm * h
                    
                    if w_pixel < 1 or h_pixel < 1:
                        bbox_issues.append(
                            f"{img_path.name}:行{line_num}: bbox太小 "
                            f"({w_pixel:.1f}x{h_pixel:.1f} pixels)"
                        )
                    
                except ValueError as e:
                    bbox_issues.append(f"{img_path.name}:行{line_num}: 解析错误 {e}")
                    
    except Exception as e:
        bbox_issues.append(f"{img_path.name}: {e}")

print(f"\n检查结果:")
print(f"  抽查图像: {len(sample_images)}")
print(f"  检查的bbox: {valid_checks}")
print(f"  发现问题: {len(bbox_issues)}")

if bbox_issues:
    print(f"\n⚠️  问题详情 (前20个):")
    for issue in bbox_issues[:20]:
        print(f"  - {issue}")
    if len(bbox_issues) > 20:
        print(f"  ... 还有 {len(bbox_issues)-20} 个问题")
else:
    print(f"\n✅ 所有检查的bbox都正确！")

# ===== Step 4: FT标签格式验证 =====
print("\n" + "="*80)
print("🔍 Step 4: FT标签格式验证（抽查10个）")
print("="*80)

sample_fts = random.sample(list(NEW_LABEL_DIR.glob("*.ft")), min(10, len(new_fts)))

ft_issues = []
for ft_path in sample_fts:
    try:
        with open(ft_path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                parts = line.strip().split()
                if not parts:
                    continue
                
                cls_id = int(parts[0])
                ft_coeffs = list(map(float, parts[1:]))
                
                # FT系数应该是 2 + 4*terms = 2 + 4*4 = 18 维
                expected_dims = 2 + 4 * 4
                if len(ft_coeffs) != expected_dims:
                    ft_issues.append(
                        f"{ft_path.name}:行{line_num}: FT系数维度错误 "
                        f"(期望{expected_dims}, 实际{len(ft_coeffs)})"
                    )
                
                # 检查类别ID
                if cls_id not in LABEL_NAMES:
                    ft_issues.append(f"{ft_path.name}:行{line_num}: 无效class_id={cls_id}")
                
    except Exception as e:
        ft_issues.append(f"{ft_path.name}: {e}")

if ft_issues:
    print(f"\n⚠️  发现 {len(ft_issues)} 个FT格式问题:")
    for issue in ft_issues:
        print(f"  - {issue}")
else:
    print(f"\n✅ FT标签格式全部正确（18维傅里叶系数）")

# ===== 总结 =====
print("\n" + "="*80)
print("📋 验证总结")
print("="*80)

all_ok = (
    len(missing_txt) == 0 and
    len(missing_ft) == 0 and
    len(bbox_issues) == 0 and
    len(ft_issues) == 0
)

if all_ok:
    print(f"""
✅ 转换完全成功！

统计:
  - 图像: {len(images)}
  - 新标签: {len(new_labels)} (.txt) + {len(new_fts)} (.ft)
  - 类别数: {len(new_classes)} (从2个增加到{len(new_classes)}个)
  - 总目标数: {new_total}
  - bbox检查: {valid_checks} 个全部正确
  - FT格式: 18维傅里叶系数正确

可以安全应用新标签！

下一步:
1. 备份并应用新标签:
   rm -rf datasets/labels_backup
   mv datasets/labels datasets/labels_backup
   mv datasets/labels_new datasets/labels

2. 应用新配置:
   cp datasets/safe_new.yaml datasets/safe.yaml

3. 删除缓存并训练:
   rm -f F:/PPE1/calibration_dataset/train/labels.cache
   rm -f datasets/labels.cache
   
   yolo detect train \\
     data=datasets/safe.yaml \\
     model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \\
     batch=4 \\
     epochs=100 \\
     device=0

预期效果:
  - nc=8 (正确的类别数)
  - cls_loss初始值会正常（~5-15）
  - 不再需要30轮收敛
""")
else:
    print(f"""
⚠️  发现一些问题，需要检查:

问题统计:
  - 缺少.txt: {len(missing_txt)}
  - 缺少.ft: {len(missing_ft)}
  - bbox问题: {len(bbox_issues)}
  - FT格式问题: {len(ft_issues)}

建议:
  1. 检查上面列出的具体问题
  2. 修复后重新运行转换脚本
  3. 再次运行此验证脚本
""")

print("="*80)

