#!/usr/bin/env python3
"""
从 F:\PPE1\valid\labels 复制 .txt 文件到 labels_mixed
保留 labels_mixed 中现有的 .ft 文件
"""

from pathlib import Path
import shutil

print("=" * 80)
print("📂 从参考目录复制 .txt 文件")
print("=" * 80)

# 路径配置
source_dir = Path(r'F:\PPE1\valid\labels')
target_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed')

# 检查target_dir的备选拼写
if not target_dir.exists():
    alt_target = Path(r'F:\PPE1\calibration_dataset\valid\label_mixed')
    if alt_target.exists():
        target_dir = alt_target

print(f"\n【目录】")
print(f"  源目录: {source_dir}")
print(f"  目标目录: {target_dir}")

# 检查目录
if not source_dir.exists():
    print(f"\n❌ 源目录不存在: {source_dir}")
    exit(1)

if not target_dir.exists():
    print(f"\n❌ 目标目录不存在: {target_dir}")
    print(f"   请先创建目录或运行 process_valid_from_json.py")
    exit(1)

# 获取源目录的.txt文件
source_txt_files = list(source_dir.glob('*.txt'))
print(f"\n源目录找到 {len(source_txt_files)} 个.txt文件")

# 获取目标目录现有的.ft文件（需要匹配的）
target_ft_files = {f.stem: f for f in target_dir.glob('*.ft')}
print(f"目标目录有 {len(target_ft_files)} 个.ft文件")

# 复制文件
copied_count = 0
skipped_count = 0
no_ft_count = 0

print(f"\n开始复制...")

for source_file in source_txt_files:
    stem = source_file.stem
    target_file = target_dir / f"{stem}.txt"
    
    # 检查是否有对应的.ft文件
    if stem not in target_ft_files:
        skipped_count += 1
        continue
    
    try:
        # 复制文件
        shutil.copy2(source_file, target_file)
        copied_count += 1
        
        if copied_count % 100 == 0:
            print(f"  已复制 {copied_count} 个文件...")
    
    except Exception as e:
        print(f"⚠️  复制失败: {stem} - {e}")

# 统计结果
print(f"\n" + "=" * 80)
print("📊 复制结果")
print("=" * 80)
print(f"\n  ✅ 成功复制: {copied_count} 个文件")
print(f"  ⚠️  跳过（无对应.ft）: {skipped_count} 个文件")

# 警告
print(f"\n" + "=" * 80)
print("⚠️  重要提醒")
print("=" * 80)
print(f"\n注意：F:\\PPE1\\valid\\labels 使用了不同的类别映射")
print(f"这可能导致 .txt 和 .ft 文件的类别不一致！")
print(f"\n建议运行以下脚本检查一致性:")
print(f"  python check_mixed_labels_source.py")
print(f"\n如果类别不一致，需要运行:")
print(f"  python sync_txt_ft_classes.py  # 同步类别")

print("=" * 80)


"""
从 F:\PPE1\valid\labels 复制 .txt 文件到 labels_mixed
保留 labels_mixed 中现有的 .ft 文件
"""

from pathlib import Path
import shutil

print("=" * 80)
print("📂 从参考目录复制 .txt 文件")
print("=" * 80)

# 路径配置
source_dir = Path(r'F:\PPE1\valid\labels')
target_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed')

# 检查target_dir的备选拼写
if not target_dir.exists():
    alt_target = Path(r'F:\PPE1\calibration_dataset\valid\label_mixed')
    if alt_target.exists():
        target_dir = alt_target

print(f"\n【目录】")
print(f"  源目录: {source_dir}")
print(f"  目标目录: {target_dir}")

# 检查目录
if not source_dir.exists():
    print(f"\n❌ 源目录不存在: {source_dir}")
    exit(1)

if not target_dir.exists():
    print(f"\n❌ 目标目录不存在: {target_dir}")
    print(f"   请先创建目录或运行 process_valid_from_json.py")
    exit(1)

# 获取源目录的.txt文件
source_txt_files = list(source_dir.glob('*.txt'))
print(f"\n源目录找到 {len(source_txt_files)} 个.txt文件")

# 获取目标目录现有的.ft文件（需要匹配的）
target_ft_files = {f.stem: f for f in target_dir.glob('*.ft')}
print(f"目标目录有 {len(target_ft_files)} 个.ft文件")

# 复制文件
copied_count = 0
skipped_count = 0
no_ft_count = 0

print(f"\n开始复制...")

for source_file in source_txt_files:
    stem = source_file.stem
    target_file = target_dir / f"{stem}.txt"
    
    # 检查是否有对应的.ft文件
    if stem not in target_ft_files:
        skipped_count += 1
        continue
    
    try:
        # 复制文件
        shutil.copy2(source_file, target_file)
        copied_count += 1
        
        if copied_count % 100 == 0:
            print(f"  已复制 {copied_count} 个文件...")
    
    except Exception as e:
        print(f"⚠️  复制失败: {stem} - {e}")

# 统计结果
print(f"\n" + "=" * 80)
print("📊 复制结果")
print("=" * 80)
print(f"\n  ✅ 成功复制: {copied_count} 个文件")
print(f"  ⚠️  跳过（无对应.ft）: {skipped_count} 个文件")

# 警告
print(f"\n" + "=" * 80)
print("⚠️  重要提醒")
print("=" * 80)
print(f"\n注意：F:\\PPE1\\valid\\labels 使用了不同的类别映射")
print(f"这可能导致 .txt 和 .ft 文件的类别不一致！")
print(f"\n建议运行以下脚本检查一致性:")
print(f"  python check_mixed_labels_source.py")
print(f"\n如果类别不一致，需要运行:")
print(f"  python sync_txt_ft_classes.py  # 同步类别")

print("=" * 80)

