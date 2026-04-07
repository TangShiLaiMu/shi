#!/usr/bin/env python3
"""
检查两个数据集对应的图片尺寸是否一致
"""

from pathlib import Path
from PIL import Image
from collections import defaultdict

print("=" * 80)
print("🖼️  检查图片尺寸一致性")
print("=" * 80)

# 两个labels目录
labels_dir1 = Path(r'F:\PPE1\calibration_dataset\train\labels')
labels_dir2 = Path(r'F:\PPE1\train\labels')

# 推断对应的images目录
images_dir1 = labels_dir1.parent / 'images'
images_dir2 = labels_dir2.parent / 'images'

print(f"\n目录1 labels: {labels_dir1}")
print(f"目录1 images: {images_dir1} ({'存在' if images_dir1.exists() else '不存在'})")

print(f"\n目录2 labels: {labels_dir2}")
print(f"目录2 images: {images_dir2} ({'存在' if images_dir2.exists() else '不存在'})")

if not images_dir1.exists() and not images_dir2.exists():
    print("\n❌ 两个images目录都不存在，无法检查图片尺寸")
    print("\n可能的images目录位置：")
    print("  - F:\\PPE1\\calibration_dataset\\train\\images")
    print("  - F:\\PPE1\\train\\images")
    print("  - F:\\PPE1\\images")
    exit(1)

# 获取共同的label文件名
label_files1 = {f.stem: f for f in labels_dir1.glob('*.txt')}
label_files2 = {f.stem: f for f in labels_dir2.glob('*.txt')}
common_labels = set(label_files1.keys()) & set(label_files2.keys())

print(f"\n共同标注文件: {len(common_labels)}个")

# 检查图片尺寸
size_mismatches = []
size_stats_dir1 = defaultdict(int)
size_stats_dir2 = defaultdict(int)

print(f"\n检查前100个共同文件的图片尺寸...")

checked = 0
for label_name in sorted(list(common_labels)[:100]):
    # 尝试找到对应的图片文件
    img_extensions = ['.jpg', '.png', '.jpeg', '.JPG', '.PNG']
    
    img1_path = None
    img2_path = None
    
    if images_dir1.exists():
        for ext in img_extensions:
            candidate = images_dir1 / (label_name + ext)
            if candidate.exists():
                img1_path = candidate
                break
    
    if images_dir2.exists():
        for ext in img_extensions:
            candidate = images_dir2 / (label_name + ext)
            if candidate.exists():
                img2_path = candidate
                break
    
    if img1_path and img2_path:
        try:
            with Image.open(img1_path) as img1:
                size1 = img1.size  # (width, height)
            with Image.open(img2_path) as img2:
                size2 = img2.size
            
            size_stats_dir1[size1] += 1
            size_stats_dir2[size2] += 1
            
            if size1 != size2:
                size_mismatches.append({
                    'name': label_name,
                    'size1': size1,
                    'size2': size2
                })
            
            checked += 1
            
        except Exception as e:
            print(f"⚠️  读取图片失败: {label_name} - {e}")

print(f"\n【检查结果】")
print(f"  成功检查: {checked}个图片")
print(f"  尺寸不匹配: {len(size_mismatches)}个")

if size_mismatches:
    print(f"\n⚠️  发现{len(size_mismatches)}个图片尺寸不一致！")
    print(f"\n前10个尺寸不匹配的样本:")
    for i, mismatch in enumerate(size_mismatches[:10], 1):
        print(f"  {i}. {mismatch['name']}")
        print(f"     目录1: {mismatch['size1'][0]}x{mismatch['size1'][1]}")
        print(f"     目录2: {mismatch['size2'][0]}x{mismatch['size2'][1]}")
else:
    print(f"\n✅ 所有检查的图片尺寸完全一致！")

# 显示尺寸分布
print(f"\n【目录1图片尺寸分布】")
for size, count in sorted(size_stats_dir1.items(), key=lambda x: -x[1])[:5]:
    print(f"  {size[0]}x{size[1]}: {count}张")

if images_dir2.exists():
    print(f"\n【目录2图片尺寸分布】")
    for size, count in sorted(size_stats_dir2.items(), key=lambda x: -x[1])[:5]:
        print(f"  {size[0]}x{size[1]}: {count}张")

print(f"\n" + "=" * 80)
print(f"📋 结论")
print("=" * 80)

if len(size_mismatches) > 0:
    print(f"""
❌ 图片尺寸不一致！

这解释了为什么归一化坐标不同：
- 相同的像素坐标 / 不同的图片尺寸 = 不同的归一化坐标

建议：
1. 确认哪个目录的图片是正确的分辨率
2. 使用正确分辨率对应的labels目录
3. 如果需要统一，重新从原始JSON转换
""")
else:
    print(f"""
✅ 图片尺寸一致

坐标差异不是由图片尺寸引起的，可能原因：
1. 不同的polygon到bbox转换算法
2. 不同的原始JSON标注
3. 手动修正了部分标注

建议：
1. 运行analyze_coordinate_diff.py查看详细差异
2. 可视化几个样本，确认哪个bbox更准确
3. 选择类别更完整的目录1（7/8类别）
""")

print("=" * 80)


"""
检查两个数据集对应的图片尺寸是否一致
"""

from pathlib import Path
from PIL import Image
from collections import defaultdict

print("=" * 80)
print("🖼️  检查图片尺寸一致性")
print("=" * 80)

# 两个labels目录
labels_dir1 = Path(r'F:\PPE1\calibration_dataset\train\labels')
labels_dir2 = Path(r'F:\PPE1\train\labels')

# 推断对应的images目录
images_dir1 = labels_dir1.parent / 'images'
images_dir2 = labels_dir2.parent / 'images'

print(f"\n目录1 labels: {labels_dir1}")
print(f"目录1 images: {images_dir1} ({'存在' if images_dir1.exists() else '不存在'})")

print(f"\n目录2 labels: {labels_dir2}")
print(f"目录2 images: {images_dir2} ({'存在' if images_dir2.exists() else '不存在'})")

if not images_dir1.exists() and not images_dir2.exists():
    print("\n❌ 两个images目录都不存在，无法检查图片尺寸")
    print("\n可能的images目录位置：")
    print("  - F:\\PPE1\\calibration_dataset\\train\\images")
    print("  - F:\\PPE1\\train\\images")
    print("  - F:\\PPE1\\images")
    exit(1)

# 获取共同的label文件名
label_files1 = {f.stem: f for f in labels_dir1.glob('*.txt')}
label_files2 = {f.stem: f for f in labels_dir2.glob('*.txt')}
common_labels = set(label_files1.keys()) & set(label_files2.keys())

print(f"\n共同标注文件: {len(common_labels)}个")

# 检查图片尺寸
size_mismatches = []
size_stats_dir1 = defaultdict(int)
size_stats_dir2 = defaultdict(int)

print(f"\n检查前100个共同文件的图片尺寸...")

checked = 0
for label_name in sorted(list(common_labels)[:100]):
    # 尝试找到对应的图片文件
    img_extensions = ['.jpg', '.png', '.jpeg', '.JPG', '.PNG']
    
    img1_path = None
    img2_path = None
    
    if images_dir1.exists():
        for ext in img_extensions:
            candidate = images_dir1 / (label_name + ext)
            if candidate.exists():
                img1_path = candidate
                break
    
    if images_dir2.exists():
        for ext in img_extensions:
            candidate = images_dir2 / (label_name + ext)
            if candidate.exists():
                img2_path = candidate
                break
    
    if img1_path and img2_path:
        try:
            with Image.open(img1_path) as img1:
                size1 = img1.size  # (width, height)
            with Image.open(img2_path) as img2:
                size2 = img2.size
            
            size_stats_dir1[size1] += 1
            size_stats_dir2[size2] += 1
            
            if size1 != size2:
                size_mismatches.append({
                    'name': label_name,
                    'size1': size1,
                    'size2': size2
                })
            
            checked += 1
            
        except Exception as e:
            print(f"⚠️  读取图片失败: {label_name} - {e}")

print(f"\n【检查结果】")
print(f"  成功检查: {checked}个图片")
print(f"  尺寸不匹配: {len(size_mismatches)}个")

if size_mismatches:
    print(f"\n⚠️  发现{len(size_mismatches)}个图片尺寸不一致！")
    print(f"\n前10个尺寸不匹配的样本:")
    for i, mismatch in enumerate(size_mismatches[:10], 1):
        print(f"  {i}. {mismatch['name']}")
        print(f"     目录1: {mismatch['size1'][0]}x{mismatch['size1'][1]}")
        print(f"     目录2: {mismatch['size2'][0]}x{mismatch['size2'][1]}")
else:
    print(f"\n✅ 所有检查的图片尺寸完全一致！")

# 显示尺寸分布
print(f"\n【目录1图片尺寸分布】")
for size, count in sorted(size_stats_dir1.items(), key=lambda x: -x[1])[:5]:
    print(f"  {size[0]}x{size[1]}: {count}张")

if images_dir2.exists():
    print(f"\n【目录2图片尺寸分布】")
    for size, count in sorted(size_stats_dir2.items(), key=lambda x: -x[1])[:5]:
        print(f"  {size[0]}x{size[1]}: {count}张")

print(f"\n" + "=" * 80)
print(f"📋 结论")
print("=" * 80)

if len(size_mismatches) > 0:
    print(f"""
❌ 图片尺寸不一致！

这解释了为什么归一化坐标不同：
- 相同的像素坐标 / 不同的图片尺寸 = 不同的归一化坐标

建议：
1. 确认哪个目录的图片是正确的分辨率
2. 使用正确分辨率对应的labels目录
3. 如果需要统一，重新从原始JSON转换
""")
else:
    print(f"""
✅ 图片尺寸一致

坐标差异不是由图片尺寸引起的，可能原因：
1. 不同的polygon到bbox转换算法
2. 不同的原始JSON标注
3. 手动修正了部分标注

建议：
1. 运行analyze_coordinate_diff.py查看详细差异
2. 可视化几个样本，确认哪个bbox更准确
3. 选择类别更完整的目录1（7/8类别）
""")

print("=" * 80)

