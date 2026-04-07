#!/usr/bin/env python3
"""
使用F:\PPE1\calibration_dataset\train\labels（正确类别）
修正F:\PPE1\calibration_dataset\train\labels_mixed（混乱类别）
"""

from pathlib import Path
from collections import defaultdict
import shutil

print("=" * 80)
print("🔧 使用参考labels修正labels_mixed的类别")
print("=" * 80)

# 配置路径
reference_dir = Path(r'F:\PPE1\calibration_dataset\train\labels')  # 正确的类别
target_dir = Path(r'F:\PPE1\calibration_dataset\train\labels_mixed')  # 需要修正的

print(f"\n【配置】")
print(f"  参考目录（正确类别）: {reference_dir}")
print(f"  目标目录（需要修正）: {target_dir}")

# 检查目录
if not reference_dir.exists():
    print(f"\n❌ 参考目录不存在: {reference_dir}")
    exit(1)

if not target_dir.exists():
    print(f"\n❌ 目标目录不存在: {target_dir}")
    exit(1)

# 获取文件列表
ref_txt_files = {f.stem: f for f in reference_dir.glob('*.txt')}
target_txt_files = {f.stem: f for f in target_dir.glob('*.txt')}
target_ft_files = {f.stem: f for f in target_dir.glob('*.ft')}

print(f"\n【文件统计】")
print(f"  参考目录.txt: {len(ref_txt_files)}个")
print(f"  目标目录.txt: {len(target_txt_files)}个")
print(f"  目标目录.ft:  {len(target_ft_files)}个")

# 找出共同文件
common_files = set(ref_txt_files.keys()) & set(target_txt_files.keys())
print(f"  共同文件: {len(common_files)}个")

if len(common_files) == 0:
    print("\n❌ 没有共同文件！请检查文件名是否一致")
    exit(1)

# 分析修正前的类别分布
print(f"\n" + "=" * 80)
print("📊 修正前的类别分布对比（前500个文件）")
print("=" * 80)

ref_class_dist = defaultdict(int)
target_class_dist = defaultdict(int)

for stem in sorted(list(common_files)[:500]):
    # 读取参考文件的类别
    try:
        with open(ref_txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    ref_class_dist[int(parts[0])] += 1
    except:
        pass
    
    # 读取目标文件的类别
    try:
        with open(target_txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    target_class_dist[int(parts[0])] += 1
    except:
        pass

print(f"\n【参考目录（正确）- 前500个文件】")
for cls_id in range(8):
    count = ref_class_dist.get(cls_id, 0)
    print(f"  类别{cls_id}: {count:4d}个")

print(f"\n【目标目录（修正前）- 前500个文件】")
for cls_id in range(8):
    count = target_class_dist.get(cls_id, 0)
    print(f"  类别{cls_id}: {count:4d}个")

# 询问是否继续
print("\n" + "=" * 80)
print("🔧 执行修正")
print("=" * 80)

user_input = input("\n是否执行类别修正？将创建备份并修正所有共同文件的类别 (y/n): ").strip().lower()

if user_input != 'y':
    print("\n❌ 已取消修正")
    exit(0)

# 创建备份
backup_dir = target_dir.parent / 'labels_mixed_backup'
if not backup_dir.exists():
    print(f"\n创建备份到: {backup_dir}")
    shutil.copytree(target_dir, backup_dir)
    print("✅ 备份完成")
else:
    print(f"\n备份已存在: {backup_dir}")

# 开始修正
print(f"\n开始修正 {len(common_files)} 个文件...")

success_count = 0
error_count = 0
bbox_mismatch_count = 0

for stem in common_files:
    try:
        # 读取参考文件的所有行（保留完整信息）
        with open(ref_txt_files[stem], 'r') as f:
            ref_lines = [line.strip() for line in f if line.strip()]
        
        # 提取参考文件的类别（按顺序）
        ref_classes = []
        for line in ref_lines:
            parts = line.split()
            if len(parts) >= 5:
                ref_classes.append(parts[0])  # 保存类别ID字符串
        
        # 读取目标.txt文件
        target_txt = target_txt_files[stem]
        with open(target_txt, 'r') as f:
            target_lines = [line.strip() for line in f if line.strip()]
        
        # 检查bbox数量是否一致
        if len(ref_classes) != len(target_lines):
            # print(f"⚠️  {stem}: bbox数量不一致 (参考:{len(ref_classes)}, 目标:{len(target_lines)})")
            bbox_mismatch_count += 1
            # 如果数量不一致，直接复制参考文件
            shutil.copy2(ref_txt_files[stem], target_txt)
        else:
            # 更新目标.txt文件的类别
            new_txt_lines = []
            for i, line in enumerate(target_lines):
                parts = line.split()
                if len(parts) >= 5:
                    # 替换类别ID
                    parts[0] = ref_classes[i]
                    new_txt_lines.append(' '.join(parts))
                else:
                    new_txt_lines.append(line)
            
            # 写回目标.txt文件
            with open(target_txt, 'w') as f:
                f.write('\n'.join(new_txt_lines))
        
        # 更新对应的.ft文件（如果存在）
        if stem in target_ft_files:
            target_ft = target_ft_files[stem]
            
            with open(target_ft, 'r') as f:
                ft_lines = [line.strip() for line in f if line.strip()]
            
            # 检查数量
            if len(ref_classes) != len(ft_lines):
                # print(f"⚠️  {stem}.ft: bbox数量不一致")
                bbox_mismatch_count += 1
            
            # 更新.ft文件的类别（取min长度）
            new_ft_lines = []
            for i, line in enumerate(ft_lines[:len(ref_classes)]):
                parts = line.split()
                if len(parts) >= 3:
                    # 替换类别ID
                    parts[0] = ref_classes[i] if i < len(ref_classes) else parts[0]
                    new_ft_lines.append(' '.join(parts))
                else:
                    new_ft_lines.append(line)
            
            # 写回.ft文件
            with open(target_ft, 'w') as f:
                f.write('\n'.join(new_ft_lines))
        
        success_count += 1
        
    except Exception as e:
        print(f"❌ {stem}: {e}")
        error_count += 1

print(f"\n" + "=" * 80)
print("📊 修正结果")
print("=" * 80)
print(f"  成功修正: {success_count}个文件")
print(f"  bbox数量不一致: {bbox_mismatch_count}个（已处理）")
print(f"  失败: {error_count}个文件")

# 重新统计修正后的类别分布
print(f"\n" + "=" * 80)
print("📊 修正后的类别分布")
print("=" * 80)

target_class_dist_new = defaultdict(int)
ft_class_dist_new = defaultdict(int)

for stem in common_files:
    # 统计.txt
    if stem in target_txt_files:
        try:
            with open(target_txt_files[stem], 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        target_class_dist_new[int(parts[0])] += 1
        except:
            pass
    
    # 统计.ft
    if stem in target_ft_files:
        try:
            with open(target_ft_files[stem], 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        ft_class_dist_new[int(parts[0])] += 1
        except:
            pass

print(f"\n【目标.txt文件（修正后）】")
total_txt = sum(target_class_dist_new.values())
for cls_id in range(8):
    count = target_class_dist_new.get(cls_id, 0)
    percentage = count / total_txt * 100 if total_txt > 0 else 0
    print(f"  类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")

print(f"\n【目标.ft文件（修正后）】")
total_ft = sum(ft_class_dist_new.values())
for cls_id in range(8):
    count = ft_class_dist_new.get(cls_id, 0)
    percentage = count / total_ft * 100 if total_ft > 0 else 0
    print(f"  类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")

print(f"\n✅ 类别修正完成！")
print(f"\n备份位置: {backup_dir}")
print(f"\n下一步:")
print(f"  1. 将 {target_dir} 上传到远程服务器")
print(f"  2. 替换 /root/autodl-tmp/calibration_dataset/train/labels")
print(f"  3. 运行 count_all_bboxes.py 验证")
print(f"  4. 运行 train_yolov8n_relaxed.py 训练")

print("=" * 80)


"""
使用F:\PPE1\calibration_dataset\train\labels（正确类别）
修正F:\PPE1\calibration_dataset\train\labels_mixed（混乱类别）
"""

from pathlib import Path
from collections import defaultdict
import shutil

print("=" * 80)
print("🔧 使用参考labels修正labels_mixed的类别")
print("=" * 80)

# 配置路径
reference_dir = Path(r'F:\PPE1\calibration_dataset\train\labels')  # 正确的类别
target_dir = Path(r'F:\PPE1\calibration_dataset\train\labels_mixed')  # 需要修正的

print(f"\n【配置】")
print(f"  参考目录（正确类别）: {reference_dir}")
print(f"  目标目录（需要修正）: {target_dir}")

# 检查目录
if not reference_dir.exists():
    print(f"\n❌ 参考目录不存在: {reference_dir}")
    exit(1)

if not target_dir.exists():
    print(f"\n❌ 目标目录不存在: {target_dir}")
    exit(1)

# 获取文件列表
ref_txt_files = {f.stem: f for f in reference_dir.glob('*.txt')}
target_txt_files = {f.stem: f for f in target_dir.glob('*.txt')}
target_ft_files = {f.stem: f for f in target_dir.glob('*.ft')}

print(f"\n【文件统计】")
print(f"  参考目录.txt: {len(ref_txt_files)}个")
print(f"  目标目录.txt: {len(target_txt_files)}个")
print(f"  目标目录.ft:  {len(target_ft_files)}个")

# 找出共同文件
common_files = set(ref_txt_files.keys()) & set(target_txt_files.keys())
print(f"  共同文件: {len(common_files)}个")

if len(common_files) == 0:
    print("\n❌ 没有共同文件！请检查文件名是否一致")
    exit(1)

# 分析修正前的类别分布
print(f"\n" + "=" * 80)
print("📊 修正前的类别分布对比（前500个文件）")
print("=" * 80)

ref_class_dist = defaultdict(int)
target_class_dist = defaultdict(int)

for stem in sorted(list(common_files)[:500]):
    # 读取参考文件的类别
    try:
        with open(ref_txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    ref_class_dist[int(parts[0])] += 1
    except:
        pass
    
    # 读取目标文件的类别
    try:
        with open(target_txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    target_class_dist[int(parts[0])] += 1
    except:
        pass

print(f"\n【参考目录（正确）- 前500个文件】")
for cls_id in range(8):
    count = ref_class_dist.get(cls_id, 0)
    print(f"  类别{cls_id}: {count:4d}个")

print(f"\n【目标目录（修正前）- 前500个文件】")
for cls_id in range(8):
    count = target_class_dist.get(cls_id, 0)
    print(f"  类别{cls_id}: {count:4d}个")

# 询问是否继续
print("\n" + "=" * 80)
print("🔧 执行修正")
print("=" * 80)

user_input = input("\n是否执行类别修正？将创建备份并修正所有共同文件的类别 (y/n): ").strip().lower()

if user_input != 'y':
    print("\n❌ 已取消修正")
    exit(0)

# 创建备份
backup_dir = target_dir.parent / 'labels_mixed_backup'
if not backup_dir.exists():
    print(f"\n创建备份到: {backup_dir}")
    shutil.copytree(target_dir, backup_dir)
    print("✅ 备份完成")
else:
    print(f"\n备份已存在: {backup_dir}")

# 开始修正
print(f"\n开始修正 {len(common_files)} 个文件...")

success_count = 0
error_count = 0
bbox_mismatch_count = 0

for stem in common_files:
    try:
        # 读取参考文件的所有行（保留完整信息）
        with open(ref_txt_files[stem], 'r') as f:
            ref_lines = [line.strip() for line in f if line.strip()]
        
        # 提取参考文件的类别（按顺序）
        ref_classes = []
        for line in ref_lines:
            parts = line.split()
            if len(parts) >= 5:
                ref_classes.append(parts[0])  # 保存类别ID字符串
        
        # 读取目标.txt文件
        target_txt = target_txt_files[stem]
        with open(target_txt, 'r') as f:
            target_lines = [line.strip() for line in f if line.strip()]
        
        # 检查bbox数量是否一致
        if len(ref_classes) != len(target_lines):
            # print(f"⚠️  {stem}: bbox数量不一致 (参考:{len(ref_classes)}, 目标:{len(target_lines)})")
            bbox_mismatch_count += 1
            # 如果数量不一致，直接复制参考文件
            shutil.copy2(ref_txt_files[stem], target_txt)
        else:
            # 更新目标.txt文件的类别
            new_txt_lines = []
            for i, line in enumerate(target_lines):
                parts = line.split()
                if len(parts) >= 5:
                    # 替换类别ID
                    parts[0] = ref_classes[i]
                    new_txt_lines.append(' '.join(parts))
                else:
                    new_txt_lines.append(line)
            
            # 写回目标.txt文件
            with open(target_txt, 'w') as f:
                f.write('\n'.join(new_txt_lines))
        
        # 更新对应的.ft文件（如果存在）
        if stem in target_ft_files:
            target_ft = target_ft_files[stem]
            
            with open(target_ft, 'r') as f:
                ft_lines = [line.strip() for line in f if line.strip()]
            
            # 检查数量
            if len(ref_classes) != len(ft_lines):
                # print(f"⚠️  {stem}.ft: bbox数量不一致")
                bbox_mismatch_count += 1
            
            # 更新.ft文件的类别（取min长度）
            new_ft_lines = []
            for i, line in enumerate(ft_lines[:len(ref_classes)]):
                parts = line.split()
                if len(parts) >= 3:
                    # 替换类别ID
                    parts[0] = ref_classes[i] if i < len(ref_classes) else parts[0]
                    new_ft_lines.append(' '.join(parts))
                else:
                    new_ft_lines.append(line)
            
            # 写回.ft文件
            with open(target_ft, 'w') as f:
                f.write('\n'.join(new_ft_lines))
        
        success_count += 1
        
    except Exception as e:
        print(f"❌ {stem}: {e}")
        error_count += 1

print(f"\n" + "=" * 80)
print("📊 修正结果")
print("=" * 80)
print(f"  成功修正: {success_count}个文件")
print(f"  bbox数量不一致: {bbox_mismatch_count}个（已处理）")
print(f"  失败: {error_count}个文件")

# 重新统计修正后的类别分布
print(f"\n" + "=" * 80)
print("📊 修正后的类别分布")
print("=" * 80)

target_class_dist_new = defaultdict(int)
ft_class_dist_new = defaultdict(int)

for stem in common_files:
    # 统计.txt
    if stem in target_txt_files:
        try:
            with open(target_txt_files[stem], 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        target_class_dist_new[int(parts[0])] += 1
        except:
            pass
    
    # 统计.ft
    if stem in target_ft_files:
        try:
            with open(target_ft_files[stem], 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        ft_class_dist_new[int(parts[0])] += 1
        except:
            pass

print(f"\n【目标.txt文件（修正后）】")
total_txt = sum(target_class_dist_new.values())
for cls_id in range(8):
    count = target_class_dist_new.get(cls_id, 0)
    percentage = count / total_txt * 100 if total_txt > 0 else 0
    print(f"  类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")

print(f"\n【目标.ft文件（修正后）】")
total_ft = sum(ft_class_dist_new.values())
for cls_id in range(8):
    count = ft_class_dist_new.get(cls_id, 0)
    percentage = count / total_ft * 100 if total_ft > 0 else 0
    print(f"  类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")

print(f"\n✅ 类别修正完成！")
print(f"\n备份位置: {backup_dir}")
print(f"\n下一步:")
print(f"  1. 将 {target_dir} 上传到远程服务器")
print(f"  2. 替换 /root/autodl-tmp/calibration_dataset/train/labels")
print(f"  3. 运行 count_all_bboxes.py 验证")
print(f"  4. 运行 train_yolov8n_relaxed.py 训练")

print("=" * 80)

