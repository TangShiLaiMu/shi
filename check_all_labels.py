"""
检查所有训练数据的完整类别分布
"""
import yaml
import os
from pathlib import Path
from collections import defaultdict
import numpy as np

print("=" * 80)
print("🔍 完整数据集分析")
print("=" * 80)

# 读取数据配置
data_yaml = "/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml"

with open(data_yaml) as f:
    data = yaml.safe_load(f)

print(f"\n类别数: {data['nc']}")
print(f"类别名: {data['names']}")

# 读取训练集列表
train_txt = data['train']
if not os.path.isabs(train_txt):
    train_txt = os.path.join(os.path.dirname(data_yaml), train_txt)

print(f"\n训练集列表: {train_txt}")

with open(train_txt) as f:
    train_images = [line.strip() for line in f if line.strip()]

print(f"总图片数: {len(train_images)}")

# 统计所有标注
print("\n" + "=" * 80)
print("扫描所有标注文件...")
print("=" * 80)

class_counts = defaultdict(int)
bbox_per_image = []
missing_labels = 0
empty_labels = 0
invalid_coords = 0

for i, img_path in enumerate(train_images):
    if (i + 1) % 1000 == 0:
        print(f"  处理进度: {i+1}/{len(train_images)} ({100*(i+1)/len(train_images):.1f}%)")
    
    # 转换为标注文件路径
    label_path = img_path.replace('/images/', '/labels/').replace('.jpg', '.txt').replace('.png', '.txt')
    
    if not os.path.exists(label_path):
        missing_labels += 1
        bbox_per_image.append(0)
        continue
    
    try:
        with open(label_path) as f:
            labels = [line.strip().split() for line in f if line.strip()]
        
        if len(labels) == 0:
            empty_labels += 1
            bbox_per_image.append(0)
            continue
        
        bbox_per_image.append(len(labels))
        
        # 统计类别和检查坐标
        for label in labels:
            if len(label) >= 5:
                cls = int(label[0])
                class_counts[cls] += 1
                
                # 检查坐标范围
                x, y, w, h = map(float, label[1:5])
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                    invalid_coords += 1
    
    except Exception as e:
        print(f"  ⚠️  读取失败: {label_path}")
        bbox_per_image.append(0)

print("\n" + "=" * 80)
print("📊 完整统计结果")
print("=" * 80)

# 图片统计
print("\n图片统计:")
print(f"  总图片数: {len(train_images)}")
print(f"  标注文件缺失: {missing_labels} ({100*missing_labels/len(train_images):.2f}%)")
print(f"  空标注文件: {empty_labels} ({100*empty_labels/len(train_images):.2f}%)")
print(f"  有效图片: {len(train_images) - missing_labels - empty_labels}")

# 目标统计
print(f"\n目标统计:")
print(f"  总目标数: {sum(class_counts.values())}")
print(f"  平均每张图片目标数: {np.mean(bbox_per_image):.2f}")
print(f"  最少目标数: {min(bbox_per_image)}")
print(f"  最多目标数: {max(bbox_per_image)}")
print(f"  异常坐标数量: {invalid_coords}")

# 类别分布
print(f"\n类别分布:")
total_objects = sum(class_counts.values())
for cls_id in range(data['nc']):
    count = class_counts.get(cls_id, 0)
    percentage = 100 * count / total_objects if total_objects > 0 else 0
    cls_name = data['names'][cls_id]
    
    status = "✅" if count > 0 else "🔴"
    print(f"  {status} {cls_name:20s} (类别{cls_id}): {count:6d} ({percentage:5.2f}%)")

# 诊断
print("\n" + "=" * 80)
print("🔍 问题诊断")
print("=" * 80)

problems = []

if missing_labels > len(train_images) * 0.01:
    problems.append(f"🔴 严重: {missing_labels}个标注文件缺失")

if empty_labels > len(train_images) * 0.05:
    problems.append(f"⚠️  警告: {empty_labels}个空标注文件")

if invalid_coords > 0:
    problems.append(f"⚠️  警告: {invalid_coords}个异常坐标")

missing_classes = [data['names'][i] for i in range(data['nc']) if class_counts.get(i, 0) == 0]
if missing_classes:
    problems.append(f"🔴 严重: 缺失类别 {missing_classes}")

# 检查类别不平衡
if total_objects > 0:
    max_class_ratio = max(class_counts.values()) / total_objects
    if max_class_ratio > 0.8:
        dominant_class = max(class_counts, key=class_counts.get)
        problems.append(f"⚠️  警告: 类别极度不平衡，类别{dominant_class}占{max_class_ratio*100:.1f}%")

if problems:
    print("\n发现的问题:")
    for p in problems:
        print(f"  {p}")
else:
    print("\n✅ 数据集看起来正常")

# 如果类别0占比过高，进一步分析
if class_counts.get(0, 0) / total_objects > 0.5:
    print("\n" + "=" * 80)
    print("⚠️  类别0占比过高，可能的原因:")
    print("=" * 80)
    print("  1. 数据集本身类别不平衡（Hardhat是最常见的目标）")
    print("  2. 其他类别的标注较少")
    print("  3. 这可能导致模型偏向于预测类别0")
    print("\n建议:")
    print("  - 使用类别权重平衡loss")
    print("  - 或者增加其他类别的数据")

