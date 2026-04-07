#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修复标签类别ID超出范围的问题
"""

from pathlib import Path
from collections import Counter
import shutil

print("="*80)
print("🔧 修复标签类别ID问题")
print("="*80)

# 1. 检查当前labels目录的问题
label_dir = Path("datasets/labels")
txt_files = list(label_dir.glob("*.txt"))

print(f"\n📊 当前标签统计:")
print(f"  .txt文件数: {len(txt_files)}")

# 统计类别ID分布
class_counts = Counter()
invalid_files = []

for txt_file in txt_files:
    with open(txt_file, 'r') as f:
        for line_num, line in enumerate(f, 1):
            parts = line.strip().split()
            if parts and len(parts) >= 5:
                try:
                    cls_id = int(parts[0])
                    class_counts[cls_id] += 1
                    if cls_id >= 8:  # nc=8, 最大class_id=7
                        invalid_files.append((txt_file.name, line_num, cls_id))
                except ValueError:
                    pass

print(f"\n类别ID分布:")
for cls_id in sorted(class_counts.keys()):
    count = class_counts[cls_id]
    status = "✅" if cls_id < 8 else "❌"
    print(f"  {status} class_id {cls_id}: {count}")

print(f"\n⚠️  发现 {len(set(f[0] for f in invalid_files))} 个文件包含无效class_id (>= 8)")

# 2. 解决方案选择
print(f"\n" + "="*80)
print("🔍 问题诊断")
print("="*80)

if len(invalid_files) > 0:
    print(f"""
问题: datasets/labels 目录混合了旧标签和新标签
  - 旧标签: 14类 (class_id 0-13)
  - 新标签: 8类 (class_id 0-7)
  - 冲突文件: {len(set(f[0] for f in invalid_files))} 个

原因: 之前的转换没有完全覆盖旧标签
""")

# 3. 执行修复
print(f"\n" + "="*80)
print("🔄 执行修复方案")
print("="*80)

print(f"\n方案: 使用新转换的标签完全替换旧标签")

# 备份当前labels
backup_dir = Path("datasets/labels_backup_mixed")
if label_dir.exists():
    print(f"\n1. 备份当前labels到: {backup_dir}")
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    shutil.copytree(label_dir, backup_dir)
    print(f"   ✅ 备份完成")

# 检查新标签目录
new_label_sources = [
    Path("datasets/labels_train"),
    Path("datasets/labels_valid"),
]

if all(src.exists() for src in new_label_sources):
    print(f"\n2. 清空旧标签目录")
    shutil.rmtree(label_dir)
    label_dir.mkdir(parents=True, exist_ok=True)
    print(f"   ✅ 已清空")
    
    print(f"\n3. 复制新标签 (仅8类)")
    total_copied = 0
    for src_dir in new_label_sources:
        for ext in ['*.txt', '*.ft']:
            files = list(src_dir.glob(ext))
            for file in files:
                dest = label_dir / file.name
                shutil.copy2(file, dest)
                total_copied += 1
        print(f"   ✅ 从 {src_dir.name} 复制了文件")
    
    print(f"\n   总计复制: {total_copied} 个文件")
    
    # 验证修复结果
    print(f"\n4. 验证修复结果")
    new_txt_files = list(label_dir.glob("*.txt"))
    new_class_counts = Counter()
    new_invalid_count = 0
    
    for txt_file in new_txt_files:
        with open(txt_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if parts and len(parts) >= 5:
                    try:
                        cls_id = int(parts[0])
                        new_class_counts[cls_id] += 1
                        if cls_id >= 8:
                            new_invalid_count += 1
                    except ValueError:
                        pass
    
    print(f"\n   新标签统计:")
    print(f"   - .txt文件数: {len(new_txt_files)}")
    print(f"   - 类别ID范围: {min(new_class_counts.keys())} ~ {max(new_class_counts.keys())}")
    print(f"   - 无效class_id数量: {new_invalid_count}")
    
    if new_invalid_count == 0 and max(new_class_counts.keys()) < 8:
        print(f"\n   ✅ 所有类别ID都在有效范围内 (0-7)")
    else:
        print(f"\n   ❌ 仍有无效类别ID！")
        
else:
    print(f"\n❌ 新标签目录不存在，需要重新转换")
    print(f"\n请运行: python convert_all_splits_labelme.py")

# 5. 删除缓存
print(f"\n" + "="*80)
print("🗑️  删除所有缓存文件")
print("="*80)

cache_files = [
    "datasets/labels.cache",
    "F:/PPE1/calibration_dataset/train/labels.cache",
    "F:/PPE1/calibration_dataset/valid/labels.cache",
    "F:/PPE1/calibration_dataset/test/labels.cache",
]

for cache_file in cache_files:
    cache_path = Path(cache_file)
    if cache_path.exists():
        cache_path.unlink()
        print(f"✅ 已删除: {cache_file}")
    else:
        print(f"⏭️  不存在: {cache_file}")

print(f"\n" + "="*80)
print("✅ 修复完成！")
print("="*80)

print(f"""
下一步:

1. 重新训练（缓存已删除，会自动重建）:
   yolo detect train \\
     data=datasets/safe.yaml \\
     model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \\
     batch=4 \\
     epochs=100 \\
     device=0

2. 预期效果:
   - ✅ 不再出现 "Label class 13 exceeds" 警告
   - ✅ 不再出现 CUDA index out of bounds 错误
   - ✅ cls_loss正常 (~5-15)
""")

print("="*80)


# -*- coding: utf-8 -*-
"""
修复标签类别ID超出范围的问题
"""

from pathlib import Path
from collections import Counter
import shutil

print("="*80)
print("🔧 修复标签类别ID问题")
print("="*80)

# 1. 检查当前labels目录的问题
label_dir = Path("datasets/labels")
txt_files = list(label_dir.glob("*.txt"))

print(f"\n📊 当前标签统计:")
print(f"  .txt文件数: {len(txt_files)}")

# 统计类别ID分布
class_counts = Counter()
invalid_files = []

for txt_file in txt_files:
    with open(txt_file, 'r') as f:
        for line_num, line in enumerate(f, 1):
            parts = line.strip().split()
            if parts and len(parts) >= 5:
                try:
                    cls_id = int(parts[0])
                    class_counts[cls_id] += 1
                    if cls_id >= 8:  # nc=8, 最大class_id=7
                        invalid_files.append((txt_file.name, line_num, cls_id))
                except ValueError:
                    pass

print(f"\n类别ID分布:")
for cls_id in sorted(class_counts.keys()):
    count = class_counts[cls_id]
    status = "✅" if cls_id < 8 else "❌"
    print(f"  {status} class_id {cls_id}: {count}")

print(f"\n⚠️  发现 {len(set(f[0] for f in invalid_files))} 个文件包含无效class_id (>= 8)")

# 2. 解决方案选择
print(f"\n" + "="*80)
print("🔍 问题诊断")
print("="*80)

if len(invalid_files) > 0:
    print(f"""
问题: datasets/labels 目录混合了旧标签和新标签
  - 旧标签: 14类 (class_id 0-13)
  - 新标签: 8类 (class_id 0-7)
  - 冲突文件: {len(set(f[0] for f in invalid_files))} 个

原因: 之前的转换没有完全覆盖旧标签
""")

# 3. 执行修复
print(f"\n" + "="*80)
print("🔄 执行修复方案")
print("="*80)

print(f"\n方案: 使用新转换的标签完全替换旧标签")

# 备份当前labels
backup_dir = Path("datasets/labels_backup_mixed")
if label_dir.exists():
    print(f"\n1. 备份当前labels到: {backup_dir}")
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    shutil.copytree(label_dir, backup_dir)
    print(f"   ✅ 备份完成")

# 检查新标签目录
new_label_sources = [
    Path("datasets/labels_train"),
    Path("datasets/labels_valid"),
]

if all(src.exists() for src in new_label_sources):
    print(f"\n2. 清空旧标签目录")
    shutil.rmtree(label_dir)
    label_dir.mkdir(parents=True, exist_ok=True)
    print(f"   ✅ 已清空")
    
    print(f"\n3. 复制新标签 (仅8类)")
    total_copied = 0
    for src_dir in new_label_sources:
        for ext in ['*.txt', '*.ft']:
            files = list(src_dir.glob(ext))
            for file in files:
                dest = label_dir / file.name
                shutil.copy2(file, dest)
                total_copied += 1
        print(f"   ✅ 从 {src_dir.name} 复制了文件")
    
    print(f"\n   总计复制: {total_copied} 个文件")
    
    # 验证修复结果
    print(f"\n4. 验证修复结果")
    new_txt_files = list(label_dir.glob("*.txt"))
    new_class_counts = Counter()
    new_invalid_count = 0
    
    for txt_file in new_txt_files:
        with open(txt_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if parts and len(parts) >= 5:
                    try:
                        cls_id = int(parts[0])
                        new_class_counts[cls_id] += 1
                        if cls_id >= 8:
                            new_invalid_count += 1
                    except ValueError:
                        pass
    
    print(f"\n   新标签统计:")
    print(f"   - .txt文件数: {len(new_txt_files)}")
    print(f"   - 类别ID范围: {min(new_class_counts.keys())} ~ {max(new_class_counts.keys())}")
    print(f"   - 无效class_id数量: {new_invalid_count}")
    
    if new_invalid_count == 0 and max(new_class_counts.keys()) < 8:
        print(f"\n   ✅ 所有类别ID都在有效范围内 (0-7)")
    else:
        print(f"\n   ❌ 仍有无效类别ID！")
        
else:
    print(f"\n❌ 新标签目录不存在，需要重新转换")
    print(f"\n请运行: python convert_all_splits_labelme.py")

# 5. 删除缓存
print(f"\n" + "="*80)
print("🗑️  删除所有缓存文件")
print("="*80)

cache_files = [
    "datasets/labels.cache",
    "F:/PPE1/calibration_dataset/train/labels.cache",
    "F:/PPE1/calibration_dataset/valid/labels.cache",
    "F:/PPE1/calibration_dataset/test/labels.cache",
]

for cache_file in cache_files:
    cache_path = Path(cache_file)
    if cache_path.exists():
        cache_path.unlink()
        print(f"✅ 已删除: {cache_file}")
    else:
        print(f"⏭️  不存在: {cache_file}")

print(f"\n" + "="*80)
print("✅ 修复完成！")
print("="*80)

print(f"""
下一步:

1. 重新训练（缓存已删除，会自动重建）:
   yolo detect train \\
     data=datasets/safe.yaml \\
     model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \\
     batch=4 \\
     epochs=100 \\
     device=0

2. 预期效果:
   - ✅ 不再出现 "Label class 13 exceeds" 警告
   - ✅ 不再出现 CUDA index out of bounds 错误
   - ✅ cls_loss正常 (~5-15)
""")

print("="*80)

