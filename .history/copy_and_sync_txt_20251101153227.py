#!/usr/bin/env python3
"""
从 F:\PPE1\valid\labels 复制 .txt 文件到 labels_mixed
并将 .txt 的类别同步到对应的 .ft 文件
"""

from pathlib import Path
import shutil

print("=" * 80)
print("📂 复制 .txt 并同步类别到 .ft")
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
    exit(1)

# 获取源目录的.txt文件
source_txt_files = {f.stem: f for f in source_dir.glob('*.txt')}
print(f"\n源目录找到 {len(source_txt_files)} 个.txt文件")

# 获取目标目录现有的.ft文件
target_ft_files = {f.stem: f for f in target_dir.glob('*.ft')}
print(f"目标目录有 {len(target_ft_files)} 个.ft文件")

# 找到共同文件
common_stems = set(source_txt_files.keys()) & set(target_ft_files.keys())
print(f"共同文件: {len(common_stems)} 个")

# 处理文件
copied_count = 0
synced_count = 0
error_count = 0

print(f"\n开始处理...")

for stem in sorted(common_stems):
    try:
        source_txt = source_txt_files[stem]
        target_txt = target_dir / f"{stem}.txt"
        target_ft = target_ft_files[stem]
        
        # 1. 复制.txt文件
        shutil.copy2(source_txt, target_txt)
        copied_count += 1
        
        # 2. 读取.txt的类别
        txt_classes = []
        with open(target_txt, 'r') as f:
            txt_lines = f.readlines()
            for line in txt_lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    txt_classes.append(int(parts[0]))
        
        # 3. 读取.ft文件
        with open(target_ft, 'r') as f:
            ft_lines = f.readlines()
        
        # 4. 检查数量是否一致
        ft_bbox_count = len(ft_lines)
        txt_bbox_count = len(txt_classes)
        
        if ft_bbox_count != txt_bbox_count:
            print(f"⚠️  {stem}: bbox数量不一致 (.txt={txt_bbox_count}, .ft={ft_bbox_count})，跳过同步")
            continue
        
        # 5. 更新.ft的类别（第一列）
        updated_ft_lines = []
        for i, line in enumerate(ft_lines):
            parts = line.strip().split()
            if len(parts) >= 3 and i < len(txt_classes):
                # 替换第一列的类别ID
                parts[0] = str(txt_classes[i])
                updated_ft_lines.append(' '.join(parts) + '\n')
            else:
                updated_ft_lines.append(line)
        
        # 6. 写回.ft文件
        with open(target_ft, 'w') as f:
            f.writelines(updated_ft_lines)
        
        synced_count += 1
        
        if copied_count % 100 == 0:
            print(f"  已处理 {copied_count} 个文件...")
    
    except Exception as e:
        print(f"❌ 处理失败: {stem} - {e}")
        error_count += 1

# 统计结果
print(f"\n" + "=" * 80)
print("📊 处理结果")
print("=" * 80)
print(f"\n  ✅ 成功复制 .txt: {copied_count} 个")
print(f"  ✅ 成功同步 .ft 类别: {synced_count} 个")
print(f"  ❌ 处理失败: {error_count} 个")

# 结论
print(f"\n" + "=" * 80)
print("📋 完成")
print("=" * 80)
print(f"\n✅ 已将 .txt 文件从参考目录复制到 labels_mixed")
print(f"✅ 已将 .ft 文件的类别同步为 .txt 的类别")
print(f"\n下一步:")
print(f"  1. 运行 check_mixed_labels_source.py 验证类别一致性")
print(f"  2. 使用 labels_mixed 目录进行训练")

print("=" * 80)


"""
从 F:\PPE1\valid\labels 复制 .txt 文件到 labels_mixed
并将 .txt 的类别同步到对应的 .ft 文件
"""

from pathlib import Path
import shutil

print("=" * 80)
print("📂 复制 .txt 并同步类别到 .ft")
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
    exit(1)

# 获取源目录的.txt文件
source_txt_files = {f.stem: f for f in source_dir.glob('*.txt')}
print(f"\n源目录找到 {len(source_txt_files)} 个.txt文件")

# 获取目标目录现有的.ft文件
target_ft_files = {f.stem: f for f in target_dir.glob('*.ft')}
print(f"目标目录有 {len(target_ft_files)} 个.ft文件")

# 找到共同文件
common_stems = set(source_txt_files.keys()) & set(target_ft_files.keys())
print(f"共同文件: {len(common_stems)} 个")

# 处理文件
copied_count = 0
synced_count = 0
error_count = 0

print(f"\n开始处理...")

for stem in sorted(common_stems):
    try:
        source_txt = source_txt_files[stem]
        target_txt = target_dir / f"{stem}.txt"
        target_ft = target_ft_files[stem]
        
        # 1. 复制.txt文件
        shutil.copy2(source_txt, target_txt)
        copied_count += 1
        
        # 2. 读取.txt的类别
        txt_classes = []
        with open(target_txt, 'r') as f:
            txt_lines = f.readlines()
            for line in txt_lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    txt_classes.append(int(parts[0]))
        
        # 3. 读取.ft文件
        with open(target_ft, 'r') as f:
            ft_lines = f.readlines()
        
        # 4. 检查数量是否一致
        ft_bbox_count = len(ft_lines)
        txt_bbox_count = len(txt_classes)
        
        if ft_bbox_count != txt_bbox_count:
            print(f"⚠️  {stem}: bbox数量不一致 (.txt={txt_bbox_count}, .ft={ft_bbox_count})，跳过同步")
            continue
        
        # 5. 更新.ft的类别（第一列）
        updated_ft_lines = []
        for i, line in enumerate(ft_lines):
            parts = line.strip().split()
            if len(parts) >= 3 and i < len(txt_classes):
                # 替换第一列的类别ID
                parts[0] = str(txt_classes[i])
                updated_ft_lines.append(' '.join(parts) + '\n')
            else:
                updated_ft_lines.append(line)
        
        # 6. 写回.ft文件
        with open(target_ft, 'w') as f:
            f.writelines(updated_ft_lines)
        
        synced_count += 1
        
        if copied_count % 100 == 0:
            print(f"  已处理 {copied_count} 个文件...")
    
    except Exception as e:
        print(f"❌ 处理失败: {stem} - {e}")
        error_count += 1

# 统计结果
print(f"\n" + "=" * 80)
print("📊 处理结果")
print("=" * 80)
print(f"\n  ✅ 成功复制 .txt: {copied_count} 个")
print(f"  ✅ 成功同步 .ft 类别: {synced_count} 个")
print(f"  ❌ 处理失败: {error_count} 个")

# 结论
print(f"\n" + "=" * 80)
print("📋 完成")
print("=" * 80)
print(f"\n✅ 已将 .txt 文件从参考目录复制到 labels_mixed")
print(f"✅ 已将 .ft 文件的类别同步为 .txt 的类别")
print(f"\n下一步:")
print(f"  1. 运行 check_mixed_labels_source.py 验证类别一致性")
print(f"  2. 使用 labels_mixed 目录进行训练")

print("=" * 80)

