#!/usr/bin/env python3
"""
对比本地两个labels目录中同名文件的内容
"""

from pathlib import Path
from collections import defaultdict
import hashlib

print("=" * 80)
print("🔍 对比本地两个labels目录")
print("=" * 80)

# 两个目录路径
dir1 = Path(r'F:\PPE1\calibration_dataset\train\labels')
dir2 = Path(r'F:\PPE1\train\labels')

# 检查目录是否存在
if not dir1.exists():
    print(f"❌ 目录1不存在: {dir1}")
    exit(1)

if not dir2.exists():
    print(f"❌ 目录2不存在: {dir2}")
    exit(1)

print(f"\n✅ 目录1: {dir1}")
print(f"✅ 目录2: {dir2}")

# 获取所有txt文件
files1 = {f.name: f for f in dir1.glob('*.txt')}
files2 = {f.name: f for f in dir2.glob('*.txt')}

print(f"\n【文件数量】")
print(f"  目录1: {len(files1)} 个.txt文件")
print(f"  目录2: {len(files2)} 个.txt文件")

# 找出共同文件和独有文件
common_files = set(files1.keys()) & set(files2.keys())
only_in_dir1 = set(files1.keys()) - set(files2.keys())
only_in_dir2 = set(files2.keys()) - set(files1.keys())

print(f"\n【文件对比】")
print(f"  共同文件: {len(common_files)} 个")
print(f"  仅在目录1: {len(only_in_dir1)} 个")
print(f"  仅在目录2: {len(only_in_dir2)} 个")

if only_in_dir1:
    print(f"\n  仅在目录1的前10个文件:")
    for fname in list(only_in_dir1)[:10]:
        print(f"    - {fname}")

if only_in_dir2:
    print(f"\n  仅在目录2的前10个文件:")
    for fname in list(only_in_dir2)[:10]:
        print(f"    - {fname}")

# 对比共同文件的内容
print(f"\n" + "=" * 80)
print(f"📊 内容对比（共同文件）")
print("=" * 80)

identical_files = []
different_files = []
class_dist_dir1 = defaultdict(int)
class_dist_dir2 = defaultdict(int)

for fname in sorted(list(common_files)[:500]):  # 只检查前500个
    file1 = files1[fname]
    file2 = files2[fname]
    
    # 读取内容
    try:
        with open(file1, 'r') as f:
            content1 = f.read().strip()
        with open(file2, 'r') as f:
            content2 = f.read().strip()
        
        # 统计类别
        for line in content1.split('\n'):
            if line.strip():
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_dist_dir1[int(parts[0])] += 1
        
        for line in content2.split('\n'):
            if line.strip():
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_dist_dir2[int(parts[0])] += 1
        
        # 对比内容
        if content1 == content2:
            identical_files.append(fname)
        else:
            different_files.append({
                'name': fname,
                'content1': content1,
                'content2': content2
            })
            
    except Exception as e:
        print(f"⚠️  读取失败: {fname} - {e}")

print(f"\n【内容一致性（前500个共同文件）】")
print(f"  完全一致: {len(identical_files)} 个 ({len(identical_files)/500*100:.1f}%)")
print(f"  内容不同: {len(different_files)} 个 ({len(different_files)/500*100:.1f}%)")

# 显示类别分布
print(f"\n【目录1类别分布（前500个文件）】")
for cls_id in range(8):
    count = class_dist_dir1.get(cls_id, 0)
    print(f"  类别{cls_id}: {count:4d}个")

print(f"\n【目录2类别分布（前500个文件）】")
for cls_id in range(8):
    count = class_dist_dir2.get(cls_id, 0)
    print(f"  类别{cls_id}: {count:4d}个")

# 显示差异样本
if different_files:
    print(f"\n" + "=" * 80)
    print(f"📋 内容差异样本（前5个）")
    print("=" * 80)
    
    for i, diff in enumerate(different_files[:5], 1):
        print(f"\n【差异{i}】文件: {diff['name']}")
        print(f"  目录1内容:")
        for line in diff['content1'].split('\n')[:3]:
            print(f"    {line}")
        if diff['content1'].count('\n') > 2:
            print(f"    ... ({diff['content1'].count(chr(10)) + 1} 行)")
        
        print(f"  目录2内容:")
        for line in diff['content2'].split('\n')[:3]:
            print(f"    {line}")
        if diff['content2'].count('\n') > 2:
            print(f"    ... ({diff['content2'].count(chr(10)) + 1} 行)")

# 分析差异类型
if different_files:
    print(f"\n" + "=" * 80)
    print(f"🔍 差异分析")
    print("=" * 80)
    
    diff_types = defaultdict(int)
    
    for diff in different_files:
        lines1 = [l.strip() for l in diff['content1'].split('\n') if l.strip()]
        lines2 = [l.strip() for l in diff['content2'].split('\n') if l.strip()]
        
        if len(lines1) != len(lines2):
            diff_types['bbox数量不同'] += 1
        elif len(lines1) == 0 and len(lines2) == 0:
            diff_types['都是空文件'] += 1
        elif len(lines1) == 0:
            diff_types['目录1为空'] += 1
        elif len(lines2) == 0:
            diff_types['目录2为空'] += 1
        else:
            # 检查第一个bbox的类别
            cls1 = int(lines1[0].split()[0]) if lines1 else -1
            cls2 = int(lines2[0].split()[0]) if lines2 else -1
            if cls1 != cls2:
                diff_types['类别ID不同'] += 1
            else:
                diff_types['坐标不同'] += 1
    
    print(f"\n差异类型分布:")
    for diff_type, count in sorted(diff_types.items(), key=lambda x: -x[1]):
        print(f"  {diff_type}: {count}个")

print("\n" + "=" * 80)
print("📋 结论")
print("=" * 80)

if len(different_files) == 0:
    print("✅ 前500个共同文件的内容完全一致！")
elif len(different_files) < 10:
    print(f"⚠️  有{len(different_files)}个文件内容不同（{len(different_files)/500*100:.1f}%）")
    print("   建议手动检查差异文件")
else:
    print(f"❌ 有{len(different_files)}个文件内容不同（{len(different_files)/500*100:.1f}%）")
    print("   两个目录的标注可能来自不同的转换过程！")

# 对比类别分布
total_dir1 = sum(class_dist_dir1.values())
total_dir2 = sum(class_dist_dir2.values())
unique_classes_dir1 = len([c for c in range(8) if class_dist_dir1.get(c, 0) > 0])
unique_classes_dir2 = len([c for c in range(8) if class_dist_dir2.get(c, 0) > 0])

print(f"\n类别完整性:")
print(f"  目录1: {unique_classes_dir1}/8 个类别, 总bbox={total_dir1}")
print(f"  目录2: {unique_classes_dir2}/8 个类别, 总bbox={total_dir2}")

if unique_classes_dir1 > unique_classes_dir2:
    print(f"\n✅ 建议使用目录1（{dir1}）")
    print(f"   类别更完整：{unique_classes_dir1}/8 vs {unique_classes_dir2}/8")
elif unique_classes_dir2 > unique_classes_dir1:
    print(f"\n✅ 建议使用目录2（{dir2}）")
    print(f"   类别更完整：{unique_classes_dir2}/8 vs {unique_classes_dir1}/8")
elif total_dir1 > total_dir2:
    print(f"\n✅ 建议使用目录1（{dir1}）")
    print(f"   bbox数量更多：{total_dir1} vs {total_dir2}")
else:
    print(f"\n✅ 建议使用目录2（{dir2}）")
    print(f"   bbox数量更多或相等：{total_dir2} vs {total_dir1}")

print("=" * 80)


"""
对比本地两个labels目录中同名文件的内容
"""

from pathlib import Path
from collections import defaultdict
import hashlib

print("=" * 80)
print("🔍 对比本地两个labels目录")
print("=" * 80)

# 两个目录路径
dir1 = Path(r'F:\PPE1\calibration_dataset\train\labels')
dir2 = Path(r'F:\PPE1\train\labels')

# 检查目录是否存在
if not dir1.exists():
    print(f"❌ 目录1不存在: {dir1}")
    exit(1)

if not dir2.exists():
    print(f"❌ 目录2不存在: {dir2}")
    exit(1)

print(f"\n✅ 目录1: {dir1}")
print(f"✅ 目录2: {dir2}")

# 获取所有txt文件
files1 = {f.name: f for f in dir1.glob('*.txt')}
files2 = {f.name: f for f in dir2.glob('*.txt')}

print(f"\n【文件数量】")
print(f"  目录1: {len(files1)} 个.txt文件")
print(f"  目录2: {len(files2)} 个.txt文件")

# 找出共同文件和独有文件
common_files = set(files1.keys()) & set(files2.keys())
only_in_dir1 = set(files1.keys()) - set(files2.keys())
only_in_dir2 = set(files2.keys()) - set(files1.keys())

print(f"\n【文件对比】")
print(f"  共同文件: {len(common_files)} 个")
print(f"  仅在目录1: {len(only_in_dir1)} 个")
print(f"  仅在目录2: {len(only_in_dir2)} 个")

if only_in_dir1:
    print(f"\n  仅在目录1的前10个文件:")
    for fname in list(only_in_dir1)[:10]:
        print(f"    - {fname}")

if only_in_dir2:
    print(f"\n  仅在目录2的前10个文件:")
    for fname in list(only_in_dir2)[:10]:
        print(f"    - {fname}")

# 对比共同文件的内容
print(f"\n" + "=" * 80)
print(f"📊 内容对比（共同文件）")
print("=" * 80)

identical_files = []
different_files = []
class_dist_dir1 = defaultdict(int)
class_dist_dir2 = defaultdict(int)

for fname in sorted(list(common_files)[:500]):  # 只检查前500个
    file1 = files1[fname]
    file2 = files2[fname]
    
    # 读取内容
    try:
        with open(file1, 'r') as f:
            content1 = f.read().strip()
        with open(file2, 'r') as f:
            content2 = f.read().strip()
        
        # 统计类别
        for line in content1.split('\n'):
            if line.strip():
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_dist_dir1[int(parts[0])] += 1
        
        for line in content2.split('\n'):
            if line.strip():
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_dist_dir2[int(parts[0])] += 1
        
        # 对比内容
        if content1 == content2:
            identical_files.append(fname)
        else:
            different_files.append({
                'name': fname,
                'content1': content1,
                'content2': content2
            })
            
    except Exception as e:
        print(f"⚠️  读取失败: {fname} - {e}")

print(f"\n【内容一致性（前500个共同文件）】")
print(f"  完全一致: {len(identical_files)} 个 ({len(identical_files)/500*100:.1f}%)")
print(f"  内容不同: {len(different_files)} 个 ({len(different_files)/500*100:.1f}%)")

# 显示类别分布
print(f"\n【目录1类别分布（前500个文件）】")
for cls_id in range(8):
    count = class_dist_dir1.get(cls_id, 0)
    print(f"  类别{cls_id}: {count:4d}个")

print(f"\n【目录2类别分布（前500个文件）】")
for cls_id in range(8):
    count = class_dist_dir2.get(cls_id, 0)
    print(f"  类别{cls_id}: {count:4d}个")

# 显示差异样本
if different_files:
    print(f"\n" + "=" * 80)
    print(f"📋 内容差异样本（前5个）")
    print("=" * 80)
    
    for i, diff in enumerate(different_files[:5], 1):
        print(f"\n【差异{i}】文件: {diff['name']}")
        print(f"  目录1内容:")
        for line in diff['content1'].split('\n')[:3]:
            print(f"    {line}")
        if diff['content1'].count('\n') > 2:
            print(f"    ... ({diff['content1'].count(chr(10)) + 1} 行)")
        
        print(f"  目录2内容:")
        for line in diff['content2'].split('\n')[:3]:
            print(f"    {line}")
        if diff['content2'].count('\n') > 2:
            print(f"    ... ({diff['content2'].count(chr(10)) + 1} 行)")

# 分析差异类型
if different_files:
    print(f"\n" + "=" * 80)
    print(f"🔍 差异分析")
    print("=" * 80)
    
    diff_types = defaultdict(int)
    
    for diff in different_files:
        lines1 = [l.strip() for l in diff['content1'].split('\n') if l.strip()]
        lines2 = [l.strip() for l in diff['content2'].split('\n') if l.strip()]
        
        if len(lines1) != len(lines2):
            diff_types['bbox数量不同'] += 1
        elif len(lines1) == 0 and len(lines2) == 0:
            diff_types['都是空文件'] += 1
        elif len(lines1) == 0:
            diff_types['目录1为空'] += 1
        elif len(lines2) == 0:
            diff_types['目录2为空'] += 1
        else:
            # 检查第一个bbox的类别
            cls1 = int(lines1[0].split()[0]) if lines1 else -1
            cls2 = int(lines2[0].split()[0]) if lines2 else -1
            if cls1 != cls2:
                diff_types['类别ID不同'] += 1
            else:
                diff_types['坐标不同'] += 1
    
    print(f"\n差异类型分布:")
    for diff_type, count in sorted(diff_types.items(), key=lambda x: -x[1]):
        print(f"  {diff_type}: {count}个")

print("\n" + "=" * 80)
print("📋 结论")
print("=" * 80)

if len(different_files) == 0:
    print("✅ 前500个共同文件的内容完全一致！")
elif len(different_files) < 10:
    print(f"⚠️  有{len(different_files)}个文件内容不同（{len(different_files)/500*100:.1f}%）")
    print("   建议手动检查差异文件")
else:
    print(f"❌ 有{len(different_files)}个文件内容不同（{len(different_files)/500*100:.1f}%）")
    print("   两个目录的标注可能来自不同的转换过程！")

# 对比类别分布
total_dir1 = sum(class_dist_dir1.values())
total_dir2 = sum(class_dist_dir2.values())
unique_classes_dir1 = len([c for c in range(8) if class_dist_dir1.get(c, 0) > 0])
unique_classes_dir2 = len([c for c in range(8) if class_dist_dir2.get(c, 0) > 0])

print(f"\n类别完整性:")
print(f"  目录1: {unique_classes_dir1}/8 个类别, 总bbox={total_dir1}")
print(f"  目录2: {unique_classes_dir2}/8 个类别, 总bbox={total_dir2}")

if unique_classes_dir1 > unique_classes_dir2:
    print(f"\n✅ 建议使用目录1（{dir1}）")
    print(f"   类别更完整：{unique_classes_dir1}/8 vs {unique_classes_dir2}/8")
elif unique_classes_dir2 > unique_classes_dir1:
    print(f"\n✅ 建议使用目录2（{dir2}）")
    print(f"   类别更完整：{unique_classes_dir2}/8 vs {unique_classes_dir1}/8")
elif total_dir1 > total_dir2:
    print(f"\n✅ 建议使用目录1（{dir1}）")
    print(f"   bbox数量更多：{total_dir1} vs {total_dir2}")
else:
    print(f"\n✅ 建议使用目录2（{dir2}）")
    print(f"   bbox数量更多或相等：{total_dir2} vs {total_dir1}")

print("=" * 80)

