#!/usr/bin/env python3
"""
检查labels_mixed中的类别分布，并提供类别转换功能
"""

from pathlib import Path
from collections import defaultdict
import shutil

print("=" * 80)
print("🔍 检查labels_mixed的类别分布")
print("=" * 80)

labels_dir = Path(r'F:\PPE1\calibration_dataset\train\labels_mixed')

if not labels_dir.exists():
    print(f"❌ 目录不存在: {labels_dir}")
    exit(1)

txt_files = list(labels_dir.glob('*.txt'))
ft_files = list(labels_dir.glob('*.ft'))

print(f"\n【文件统计】")
print(f"  .txt文件: {len(txt_files)}个")
print(f"  .ft文件:  {len(ft_files)}个")

# 统计.txt中的类别分布
class_dist_txt = defaultdict(int)
total_bboxes = 0

print(f"\n正在扫描.txt文件的类别...")

for txt_file in txt_files:
    try:
        with open(txt_file, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                cls_id = int(parts[0])
                class_dist_txt[cls_id] += 1
                total_bboxes += 1
    except Exception as e:
        print(f"⚠️  读取失败: {txt_file.name} - {e}")

print(f"\n【.txt文件类别分布】")
for cls_id in range(max(class_dist_txt.keys()) + 1 if class_dist_txt else 0):
    count = class_dist_txt.get(cls_id, 0)
    percentage = count / total_bboxes * 100 if total_bboxes > 0 else 0
    print(f"  类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")

print(f"\n  总bbox: {total_bboxes}个")

# 统计.ft中的类别分布（应该都是0，因为脚本中设置的）
class_dist_ft = defaultdict(int)

print(f"\n正在扫描.ft文件的类别...")

for ft_file in ft_files[:100]:  # 只检查前100个
    try:
        with open(ft_file, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 3:  # 至少有 cls_id + a0 + c0
                cls_id = int(parts[0])
                class_dist_ft[cls_id] += 1
    except Exception as e:
        print(f"⚠️  读取失败: {ft_file.name} - {e}")

print(f"\n【.ft文件类别分布（前100个文件）】")
for cls_id in sorted(class_dist_ft.keys()):
    count = class_dist_ft.get(cls_id, 0)
    print(f"  类别{cls_id}: {count}个")

# 检查类别映射
print("\n" + "=" * 80)
print("📋 类别映射建议")
print("=" * 80)

# 根据F:\PPE1\train\labels的类别分布，推测类别映射
print("""
从之前的分析，F:\PPE1\train\labels的类别可能是：
  类别1: NO-Hardhat (应该映射到类别1)
  类别2: Safety Vest (应该映射到类别2)
  类别3: NO-Safety Vest (应该映射到类别3)
  类别6: Goggles (应该映射到类别6)
  类别7: NO-Goggles (应该映射到类别7)

但.ft文件中类别都是0（临时占位符）。

需要进行的操作：
1. 将.ft文件的类别ID同步为.txt文件的类别ID
2. 确保每个.ft文件和对应的.txt文件类别一致
""")

print("\n" + "=" * 80)
print("🔧 是否执行类别同步？")
print("=" * 80)

user_input = input("\n将.ft文件的类别同步为对应.txt文件的类别？(y/n): ").strip().lower()

if user_input == 'y':
    print("\n开始同步类别...")
    
    # 创建备份
    backup_dir = labels_dir.parent / 'labels_mixed_backup'
    if not backup_dir.exists():
        print(f"创建备份到: {backup_dir}")
        shutil.copytree(labels_dir, backup_dir)
        print("✅ 备份完成")
    
    synced_count = 0
    error_count = 0
    
    for txt_file in txt_files:
        ft_file = txt_file.with_suffix('.ft')
        
        if not ft_file.exists():
            error_count += 1
            continue
        
        try:
            # 读取.txt文件的类别
            with open(txt_file, 'r') as f:
                txt_lines = f.readlines()
            
            txt_classes = []
            for line in txt_lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    txt_classes.append(int(parts[0]))
            
            # 读取.ft文件
            with open(ft_file, 'r') as f:
                ft_lines = f.readlines()
            
            # 检查数量是否一致
            if len(txt_classes) != len(ft_lines):
                print(f"⚠️  {txt_file.name}: bbox数量不一致 (txt:{len(txt_classes)}, ft:{len(ft_lines)})")
                error_count += 1
                continue
            
            # 更新.ft文件的类别
            new_ft_lines = []
            for i, line in enumerate(ft_lines):
                parts = line.strip().split()
                if len(parts) >= 3:
                    # 替换类别ID为.txt中的类别
                    parts[0] = str(txt_classes[i])
                    new_ft_lines.append(' '.join(parts))
                else:
                    new_ft_lines.append(line.strip())
            
            # 写回.ft文件
            with open(ft_file, 'w') as f:
                f.write('\n'.join(new_ft_lines))
            
            synced_count += 1
            
        except Exception as e:
            print(f"❌ {txt_file.name}: {e}")
            error_count += 1
    
    print(f"\n" + "=" * 80)
    print(f"📊 同步结果")
    print("=" * 80)
    print(f"  成功同步: {synced_count}个文件")
    print(f"  失败: {error_count}个文件")
    print(f"  备份位置: {backup_dir}")
    
    # 重新统计类别
    print(f"\n重新统计类别分布...")
    class_dist_ft_new = defaultdict(int)
    
    for ft_file in ft_files:
        try:
            with open(ft_file, 'r') as f:
                lines = f.readlines()
            
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 3:
                    cls_id = int(parts[0])
                    class_dist_ft_new[cls_id] += 1
        except:
            pass
    
    print(f"\n【同步后.ft文件类别分布】")
    for cls_id in range(8):
        count = class_dist_ft_new.get(cls_id, 0)
        percentage = count / sum(class_dist_ft_new.values()) * 100 if sum(class_dist_ft_new.values()) > 0 else 0
        print(f"  类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")
    
    print(f"\n✅ 类别同步完成！")
    print(f"\n下一步:")
    print(f"  1. 将 {labels_dir} 上传到远程服务器")
    print(f"  2. 运行训练脚本")
    
else:
    print("\n❌ 已取消类别同步")

print("=" * 80)


"""
检查labels_mixed中的类别分布，并提供类别转换功能
"""

from pathlib import Path
from collections import defaultdict
import shutil

print("=" * 80)
print("🔍 检查labels_mixed的类别分布")
print("=" * 80)

labels_dir = Path(r'F:\PPE1\calibration_dataset\train\labels_mixed')

if not labels_dir.exists():
    print(f"❌ 目录不存在: {labels_dir}")
    exit(1)

txt_files = list(labels_dir.glob('*.txt'))
ft_files = list(labels_dir.glob('*.ft'))

print(f"\n【文件统计】")
print(f"  .txt文件: {len(txt_files)}个")
print(f"  .ft文件:  {len(ft_files)}个")

# 统计.txt中的类别分布
class_dist_txt = defaultdict(int)
total_bboxes = 0

print(f"\n正在扫描.txt文件的类别...")

for txt_file in txt_files:
    try:
        with open(txt_file, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                cls_id = int(parts[0])
                class_dist_txt[cls_id] += 1
                total_bboxes += 1
    except Exception as e:
        print(f"⚠️  读取失败: {txt_file.name} - {e}")

print(f"\n【.txt文件类别分布】")
for cls_id in range(max(class_dist_txt.keys()) + 1 if class_dist_txt else 0):
    count = class_dist_txt.get(cls_id, 0)
    percentage = count / total_bboxes * 100 if total_bboxes > 0 else 0
    print(f"  类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")

print(f"\n  总bbox: {total_bboxes}个")

# 统计.ft中的类别分布（应该都是0，因为脚本中设置的）
class_dist_ft = defaultdict(int)

print(f"\n正在扫描.ft文件的类别...")

for ft_file in ft_files[:100]:  # 只检查前100个
    try:
        with open(ft_file, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 3:  # 至少有 cls_id + a0 + c0
                cls_id = int(parts[0])
                class_dist_ft[cls_id] += 1
    except Exception as e:
        print(f"⚠️  读取失败: {ft_file.name} - {e}")

print(f"\n【.ft文件类别分布（前100个文件）】")
for cls_id in sorted(class_dist_ft.keys()):
    count = class_dist_ft.get(cls_id, 0)
    print(f"  类别{cls_id}: {count}个")

# 检查类别映射
print("\n" + "=" * 80)
print("📋 类别映射建议")
print("=" * 80)

# 根据F:\PPE1\train\labels的类别分布，推测类别映射
print("""
从之前的分析，F:\PPE1\train\labels的类别可能是：
  类别1: NO-Hardhat (应该映射到类别1)
  类别2: Safety Vest (应该映射到类别2)
  类别3: NO-Safety Vest (应该映射到类别3)
  类别6: Goggles (应该映射到类别6)
  类别7: NO-Goggles (应该映射到类别7)

但.ft文件中类别都是0（临时占位符）。

需要进行的操作：
1. 将.ft文件的类别ID同步为.txt文件的类别ID
2. 确保每个.ft文件和对应的.txt文件类别一致
""")

print("\n" + "=" * 80)
print("🔧 是否执行类别同步？")
print("=" * 80)

user_input = input("\n将.ft文件的类别同步为对应.txt文件的类别？(y/n): ").strip().lower()

if user_input == 'y':
    print("\n开始同步类别...")
    
    # 创建备份
    backup_dir = labels_dir.parent / 'labels_mixed_backup'
    if not backup_dir.exists():
        print(f"创建备份到: {backup_dir}")
        shutil.copytree(labels_dir, backup_dir)
        print("✅ 备份完成")
    
    synced_count = 0
    error_count = 0
    
    for txt_file in txt_files:
        ft_file = txt_file.with_suffix('.ft')
        
        if not ft_file.exists():
            error_count += 1
            continue
        
        try:
            # 读取.txt文件的类别
            with open(txt_file, 'r') as f:
                txt_lines = f.readlines()
            
            txt_classes = []
            for line in txt_lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    txt_classes.append(int(parts[0]))
            
            # 读取.ft文件
            with open(ft_file, 'r') as f:
                ft_lines = f.readlines()
            
            # 检查数量是否一致
            if len(txt_classes) != len(ft_lines):
                print(f"⚠️  {txt_file.name}: bbox数量不一致 (txt:{len(txt_classes)}, ft:{len(ft_lines)})")
                error_count += 1
                continue
            
            # 更新.ft文件的类别
            new_ft_lines = []
            for i, line in enumerate(ft_lines):
                parts = line.strip().split()
                if len(parts) >= 3:
                    # 替换类别ID为.txt中的类别
                    parts[0] = str(txt_classes[i])
                    new_ft_lines.append(' '.join(parts))
                else:
                    new_ft_lines.append(line.strip())
            
            # 写回.ft文件
            with open(ft_file, 'w') as f:
                f.write('\n'.join(new_ft_lines))
            
            synced_count += 1
            
        except Exception as e:
            print(f"❌ {txt_file.name}: {e}")
            error_count += 1
    
    print(f"\n" + "=" * 80)
    print(f"📊 同步结果")
    print("=" * 80)
    print(f"  成功同步: {synced_count}个文件")
    print(f"  失败: {error_count}个文件")
    print(f"  备份位置: {backup_dir}")
    
    # 重新统计类别
    print(f"\n重新统计类别分布...")
    class_dist_ft_new = defaultdict(int)
    
    for ft_file in ft_files:
        try:
            with open(ft_file, 'r') as f:
                lines = f.readlines()
            
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 3:
                    cls_id = int(parts[0])
                    class_dist_ft_new[cls_id] += 1
        except:
            pass
    
    print(f"\n【同步后.ft文件类别分布】")
    for cls_id in range(8):
        count = class_dist_ft_new.get(cls_id, 0)
        percentage = count / sum(class_dist_ft_new.values()) * 100 if sum(class_dist_ft_new.values()) > 0 else 0
        print(f"  类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")
    
    print(f"\n✅ 类别同步完成！")
    print(f"\n下一步:")
    print(f"  1. 将 {labels_dir} 上传到远程服务器")
    print(f"  2. 运行训练脚本")
    
else:
    print("\n❌ 已取消类别同步")

print("=" * 80)

