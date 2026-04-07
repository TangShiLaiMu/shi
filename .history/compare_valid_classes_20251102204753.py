#!/usr/bin/env python3
"""
对比F:\PPE1\calibration_dataset\valid\labels_mixed与F:\PPE1\valid\labels
中同名文件的类别是否一致
"""

from pathlib import Path
from collections import defaultdict

print("=" * 80)
print("🔍 对比Valid数据集类别一致性")
print("=" * 80)

# 类别名称映射（PPE数据集）
CLASS_NAMES = {
    0: 'Hardhat',
    1: 'NO-Hardhat',
    2: 'Safety Vest',
    3: 'NO-Safety Vest',
    4: 'Gloves',
    5: 'NO-Gloves',
    6: 'Goggles',
    7: 'NO-Goggles',
}

def get_class_name(class_id):
    """获取类别名称"""
    return CLASS_NAMES.get(class_id, f'Unknown-{class_id}')

def format_class(class_id):
    """格式化类别显示（ID + 名称）"""
    return f"类别{class_id}({get_class_name(class_id)})"

# 路径配置
mixed_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed')
ref_dir = Path(r'F:\PPE1\valid\labels')

# 检查两种可能的拼写
if not mixed_dir.exists():
    alt_mixed_dir = Path(r'F:\PPE1\calibration_dataset\valid\label_mixed')
    if alt_mixed_dir.exists():
        mixed_dir = alt_mixed_dir

print(f"\n【目录】")
print(f"  Mixed: {mixed_dir}")
print(f"  参考:  {ref_dir}")

# 检查目录是否存在
if not mixed_dir.exists():
    print(f"\n❌ Mixed目录不存在: {mixed_dir}")
    exit(1)

if not ref_dir.exists():
    print(f"\n❌ 参考目录不存在: {ref_dir}")
    exit(1)

# 获取文件列表
mixed_txt_files = {f.stem: f for f in mixed_dir.glob('*.txt')}
ref_txt_files = {f.stem: f for f in ref_dir.glob('*.txt')}

print(f"\n【文件统计】")
print(f"  Mixed目录: {len(mixed_txt_files)}个.txt文件")
print(f"  参考目录:  {len(ref_txt_files)}个.txt文件")

# 找出共同文件
common_files = set(mixed_txt_files.keys()) & set(ref_txt_files.keys())
only_mixed = set(mixed_txt_files.keys()) - set(ref_txt_files.keys())
only_ref = set(ref_txt_files.keys()) - set(mixed_txt_files.keys())

print(f"\n  共同文件: {len(common_files)}个")
print(f"  仅在Mixed: {len(only_mixed)}个")
print(f"  仅在参考: {len(only_ref)}个")

if only_mixed:
    print(f"\n  前10个仅在Mixed的文件:")
    for stem in list(only_mixed)[:10]:
        print(f"    - {stem}")

if only_ref:
    print(f"\n  前10个仅在参考的文件:")
    for stem in list(only_ref)[:10]:
        print(f"    - {stem}")

# 对比共同文件的类别
print(f"\n" + "=" * 80)
print("📊 类别对比分析")
print("=" * 80)

identical_files = []
different_files = []
bbox_count_diff = []

class_diff_stats = defaultdict(lambda: defaultdict(int))  # {file: {cls_ref: cls_mixed}}

for stem in sorted(common_files):
    mixed_file = mixed_txt_files[stem]
    ref_file = ref_txt_files[stem]
    
    try:
        # 读取Mixed文件的类别
        with open(mixed_file, 'r') as f:
            mixed_lines = [l.strip() for l in f if l.strip()]
        
        mixed_classes = []
        for line in mixed_lines:
            parts = line.split()
            if len(parts) >= 5:
                mixed_classes.append(int(parts[0]))
        
        # 读取参考文件的类别
        with open(ref_file, 'r') as f:
            ref_lines = [l.strip() for l in f if l.strip()]
        
        ref_classes = []
        for line in ref_lines:
            parts = line.split()
            if len(parts) >= 5:
                ref_classes.append(int(parts[0]))
        
        # 检查bbox数量是否一致
        if len(mixed_classes) != len(ref_classes):
            bbox_count_diff.append({
                'file': stem,
                'mixed_count': len(mixed_classes),
                'ref_count': len(ref_classes)
            })
            continue
        
        # 检查类别是否一致
        if mixed_classes == ref_classes:
            identical_files.append(stem)
        else:
            # 记录每个bbox的类别差异
            diff_detail = []
            for i, (ref_cls, mixed_cls) in enumerate(zip(ref_classes, mixed_classes)):
                if ref_cls != mixed_cls:
                    diff_detail.append({
                        'bbox_idx': i,
                        'ref_cls': ref_cls,
                        'mixed_cls': mixed_cls
                    })
                    class_diff_stats[ref_cls][mixed_cls] += 1
            
            different_files.append({
                'file': stem,
                'ref_classes': ref_classes,
                'mixed_classes': mixed_classes,
                'diff_detail': diff_detail
            })
    
    except Exception as e:
        print(f"⚠️  处理失败: {stem} - {e}")

# 显示统计结果
print(f"\n【对比结果】")
print(f"  类别完全一致: {len(identical_files)}个文件 ({len(identical_files)/len(common_files)*100:.1f}%)")
print(f"  类别有差异:   {len(different_files)}个文件 ({len(different_files)/len(common_files)*100:.1f}%)")
print(f"  bbox数量不同: {len(bbox_count_diff)}个文件 ({len(bbox_count_diff)/len(common_files)*100:.1f}%)")

# 显示bbox数量差异的样本
if bbox_count_diff:
    print(f"\n【bbox数量不同的文件（前10个）】")
    for item in bbox_count_diff[:10]:
        print(f"  {item['file']}")
        print(f"    Mixed: {item['mixed_count']}个bbox")
        print(f"    参考:  {item['ref_count']}个bbox")

# 显示类别差异的详细信息
if different_files:
    print(f"\n【类别差异详情（前10个文件）】")
    for i, item in enumerate(different_files[:10], 1):
        print(f"\n  [{i}] {item['file']}")
        print(f"    总bbox: {len(item['ref_classes'])}个")
        print(f"    差异数: {len(item['diff_detail'])}个")
        
        # 显示前3个差异
        for diff in item['diff_detail'][:3]:
            ref_label = format_class(diff['ref_cls'])
            mixed_label = format_class(diff['mixed_cls'])
            print(f"      bbox#{diff['bbox_idx']}: 参考={ref_label}, Mixed={mixed_label}")
        
        if len(item['diff_detail']) > 3:
            print(f"      ... 还有{len(item['diff_detail'])-3}个差异")

# 类别映射统计
if class_diff_stats:
    print(f"\n" + "=" * 80)
    print("📊 类别映射统计")
    print("=" * 80)
    print(f"\n参考类别 → Mixed类别 的映射关系:")
    
    for ref_cls in sorted(class_diff_stats.keys()):
        mixed_mappings = class_diff_stats[ref_cls]
        total_count = sum(mixed_mappings.values())
        ref_label = format_class(ref_cls)
        print(f"\n  参考{ref_label} ({total_count}个bbox):")
        for mixed_cls, count in sorted(mixed_mappings.items(), key=lambda x: -x[1]):
            percentage = count / total_count * 100
            mixed_label = format_class(mixed_cls)
            print(f"    → Mixed{mixed_label}: {count}个 ({percentage:.1f}%)")

# 整体类别分布对比
print(f"\n" + "=" * 80)
print("📊 整体类别分布对比")
print("=" * 80)

mixed_class_dist = defaultdict(int)
ref_class_dist = defaultdict(int)

for stem in common_files:
    # Mixed分布
    try:
        with open(mixed_txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    mixed_class_dist[int(parts[0])] += 1
    except:
        pass
    
    # 参考分布
    try:
        with open(ref_txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    ref_class_dist[int(parts[0])] += 1
    except:
        pass

total_mixed = sum(mixed_class_dist.values())
total_ref = sum(ref_class_dist.values())

print(f"\n【类别分布】")
print(f"  {'类别':<30} {'参考目录':<20} {'Mixed目录':<20} {'差异':<15}")
print(f"  {'-'*30} {'-'*20} {'-'*20} {'-'*15}")

for cls_id in range(8):
    ref_count = ref_class_dist.get(cls_id, 0)
    mixed_count = mixed_class_dist.get(cls_id, 0)
    
    ref_pct = ref_count / total_ref * 100 if total_ref > 0 else 0
    mixed_pct = mixed_count / total_mixed * 100 if total_mixed > 0 else 0
    
    diff = mixed_count - ref_count
    diff_str = f"{diff:+d}" if diff != 0 else "0"
    
    status = "✅" if diff == 0 else "⚠️ "
    
    # 格式化类别标签
    class_label = f"{cls_id}({get_class_name(cls_id)})"
    
    print(f"  {status} {class_label:<28} {ref_count:5d} ({ref_pct:5.1f}%)   {mixed_count:5d} ({mixed_pct:5.1f}%)   {diff_str:>6}")

print(f"\n  总计: 参考={total_ref}, Mixed={total_mixed}, 差异={total_mixed-total_ref:+d}")

# 结论
print(f"\n" + "=" * 80)
print("📋 结论")
print("=" * 80)

if len(different_files) == 0 and len(bbox_count_diff) == 0:
    print(f"\n✅ 所有文件的类别完全一致！")
    print(f"\n  检查文件数: {len(common_files)}")
    print(f"  类别一致率: 100%")
elif len(different_files) < len(common_files) * 0.05:  # 少于5%差异
    print(f"\n✅ 大部分文件类别一致")
    print(f"\n  一致文件: {len(identical_files)}/{len(common_files)} ({len(identical_files)/len(common_files)*100:.1f}%)")
    print(f"  差异文件: {len(different_files)}/{len(common_files)} ({len(different_files)/len(common_files)*100:.1f}%)")
    print(f"\n  建议: 差异较小，可以使用Mixed目录")
else:
    print(f"\n⚠️  存在较多类别差异")
    print(f"\n  一致文件: {len(identical_files)}/{len(common_files)} ({len(identical_files)/len(common_files)*100:.1f}%)")
    print(f"  差异文件: {len(different_files)}/{len(common_files)} ({len(different_files)/len(common_files)*100:.1f}%)")
    print(f"\n  建议:")
    print(f"    1. 检查Mixed生成脚本的类别映射")
    print(f"    2. 考虑直接使用参考目录的.txt文件")
    print(f"    3. 或者重新运行: python process_valid_from_json.py")

print("=" * 80)


对比F:\PPE1\calibration_dataset\valid\labels_mixed与F:\PPE1\valid\labels
中同名文件的类别是否一致
"""

from pathlib import Path
from collections import defaultdict

print("=" * 80)
print("🔍 对比Valid数据集类别一致性")
print("=" * 80)

# 类别名称映射（PPE数据集）
CLASS_NAMES = {
    0: 'Hardhat',
    1: 'NO-Hardhat',
    2: 'Safety Vest',
    3: 'NO-Safety Vest',
    4: 'Gloves',
    5: 'NO-Gloves',
    6: 'Goggles',
    7: 'NO-Goggles',
}

def get_class_name(class_id):
    """获取类别名称"""
    return CLASS_NAMES.get(class_id, f'Unknown-{class_id}')

def format_class(class_id):
    """格式化类别显示（ID + 名称）"""
    return f"类别{class_id}({get_class_name(class_id)})"

# 路径配置
mixed_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed')
ref_dir = Path(r'F:\PPE1\valid\labels')

# 检查两种可能的拼写
if not mixed_dir.exists():
    alt_mixed_dir = Path(r'F:\PPE1\calibration_dataset\valid\label_mixed')
    if alt_mixed_dir.exists():
        mixed_dir = alt_mixed_dir

print(f"\n【目录】")
print(f"  Mixed: {mixed_dir}")
print(f"  参考:  {ref_dir}")

# 检查目录是否存在
if not mixed_dir.exists():
    print(f"\n❌ Mixed目录不存在: {mixed_dir}")
    exit(1)

if not ref_dir.exists():
    print(f"\n❌ 参考目录不存在: {ref_dir}")
    exit(1)

# 获取文件列表
mixed_txt_files = {f.stem: f for f in mixed_dir.glob('*.txt')}
ref_txt_files = {f.stem: f for f in ref_dir.glob('*.txt')}

print(f"\n【文件统计】")
print(f"  Mixed目录: {len(mixed_txt_files)}个.txt文件")
print(f"  参考目录:  {len(ref_txt_files)}个.txt文件")

# 找出共同文件
common_files = set(mixed_txt_files.keys()) & set(ref_txt_files.keys())
only_mixed = set(mixed_txt_files.keys()) - set(ref_txt_files.keys())
only_ref = set(ref_txt_files.keys()) - set(mixed_txt_files.keys())

print(f"\n  共同文件: {len(common_files)}个")
print(f"  仅在Mixed: {len(only_mixed)}个")
print(f"  仅在参考: {len(only_ref)}个")

if only_mixed:
    print(f"\n  前10个仅在Mixed的文件:")
    for stem in list(only_mixed)[:10]:
        print(f"    - {stem}")

if only_ref:
    print(f"\n  前10个仅在参考的文件:")
    for stem in list(only_ref)[:10]:
        print(f"    - {stem}")

# 对比共同文件的类别
print(f"\n" + "=" * 80)
print("📊 类别对比分析")
print("=" * 80)

identical_files = []
different_files = []
bbox_count_diff = []

class_diff_stats = defaultdict(lambda: defaultdict(int))  # {file: {cls_ref: cls_mixed}}

for stem in sorted(common_files):
    mixed_file = mixed_txt_files[stem]
    ref_file = ref_txt_files[stem]
    
    try:
        # 读取Mixed文件的类别
        with open(mixed_file, 'r') as f:
            mixed_lines = [l.strip() for l in f if l.strip()]
        
        mixed_classes = []
        for line in mixed_lines:
            parts = line.split()
            if len(parts) >= 5:
                mixed_classes.append(int(parts[0]))
        
        # 读取参考文件的类别
        with open(ref_file, 'r') as f:
            ref_lines = [l.strip() for l in f if l.strip()]
        
        ref_classes = []
        for line in ref_lines:
            parts = line.split()
            if len(parts) >= 5:
                ref_classes.append(int(parts[0]))
        
        # 检查bbox数量是否一致
        if len(mixed_classes) != len(ref_classes):
            bbox_count_diff.append({
                'file': stem,
                'mixed_count': len(mixed_classes),
                'ref_count': len(ref_classes)
            })
            continue
        
        # 检查类别是否一致
        if mixed_classes == ref_classes:
            identical_files.append(stem)
        else:
            # 记录每个bbox的类别差异
            diff_detail = []
            for i, (ref_cls, mixed_cls) in enumerate(zip(ref_classes, mixed_classes)):
                if ref_cls != mixed_cls:
                    diff_detail.append({
                        'bbox_idx': i,
                        'ref_cls': ref_cls,
                        'mixed_cls': mixed_cls
                    })
                    class_diff_stats[ref_cls][mixed_cls] += 1
            
            different_files.append({
                'file': stem,
                'ref_classes': ref_classes,
                'mixed_classes': mixed_classes,
                'diff_detail': diff_detail
            })
    
    except Exception as e:
        print(f"⚠️  处理失败: {stem} - {e}")

# 显示统计结果
print(f"\n【对比结果】")
print(f"  类别完全一致: {len(identical_files)}个文件 ({len(identical_files)/len(common_files)*100:.1f}%)")
print(f"  类别有差异:   {len(different_files)}个文件 ({len(different_files)/len(common_files)*100:.1f}%)")
print(f"  bbox数量不同: {len(bbox_count_diff)}个文件 ({len(bbox_count_diff)/len(common_files)*100:.1f}%)")

# 显示bbox数量差异的样本
if bbox_count_diff:
    print(f"\n【bbox数量不同的文件（前10个）】")
    for item in bbox_count_diff[:10]:
        print(f"  {item['file']}")
        print(f"    Mixed: {item['mixed_count']}个bbox")
        print(f"    参考:  {item['ref_count']}个bbox")

# 显示类别差异的详细信息
if different_files:
    print(f"\n【类别差异详情（前10个文件）】")
    for i, item in enumerate(different_files[:10], 1):
        print(f"\n  [{i}] {item['file']}")
        print(f"    总bbox: {len(item['ref_classes'])}个")
        print(f"    差异数: {len(item['diff_detail'])}个")
        
        # 显示前3个差异
        for diff in item['diff_detail'][:3]:
            ref_label = format_class(diff['ref_cls'])
            mixed_label = format_class(diff['mixed_cls'])
            print(f"      bbox#{diff['bbox_idx']}: 参考={ref_label}, Mixed={mixed_label}")
        
        if len(item['diff_detail']) > 3:
            print(f"      ... 还有{len(item['diff_detail'])-3}个差异")

# 类别映射统计
if class_diff_stats:
    print(f"\n" + "=" * 80)
    print("📊 类别映射统计")
    print("=" * 80)
    print(f"\n参考类别 → Mixed类别 的映射关系:")
    
    for ref_cls in sorted(class_diff_stats.keys()):
        mixed_mappings = class_diff_stats[ref_cls]
        total_count = sum(mixed_mappings.values())
        ref_label = format_class(ref_cls)
        print(f"\n  参考{ref_label} ({total_count}个bbox):")
        for mixed_cls, count in sorted(mixed_mappings.items(), key=lambda x: -x[1]):
            percentage = count / total_count * 100
            mixed_label = format_class(mixed_cls)
            print(f"    → Mixed{mixed_label}: {count}个 ({percentage:.1f}%)")

# 整体类别分布对比
print(f"\n" + "=" * 80)
print("📊 整体类别分布对比")
print("=" * 80)

mixed_class_dist = defaultdict(int)
ref_class_dist = defaultdict(int)

for stem in common_files:
    # Mixed分布
    try:
        with open(mixed_txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    mixed_class_dist[int(parts[0])] += 1
    except:
        pass
    
    # 参考分布
    try:
        with open(ref_txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    ref_class_dist[int(parts[0])] += 1
    except:
        pass

total_mixed = sum(mixed_class_dist.values())
total_ref = sum(ref_class_dist.values())

print(f"\n【类别分布】")
print(f"  {'类别':<30} {'参考目录':<20} {'Mixed目录':<20} {'差异':<15}")
print(f"  {'-'*30} {'-'*20} {'-'*20} {'-'*15}")

for cls_id in range(8):
    ref_count = ref_class_dist.get(cls_id, 0)
    mixed_count = mixed_class_dist.get(cls_id, 0)
    
    ref_pct = ref_count / total_ref * 100 if total_ref > 0 else 0
    mixed_pct = mixed_count / total_mixed * 100 if total_mixed > 0 else 0
    
    diff = mixed_count - ref_count
    diff_str = f"{diff:+d}" if diff != 0 else "0"
    
    status = "✅" if diff == 0 else "⚠️ "
    
    # 格式化类别标签
    class_label = f"{cls_id}({get_class_name(cls_id)})"
    
    print(f"  {status} {class_label:<28} {ref_count:5d} ({ref_pct:5.1f}%)   {mixed_count:5d} ({mixed_pct:5.1f}%)   {diff_str:>6}")

print(f"\n  总计: 参考={total_ref}, Mixed={total_mixed}, 差异={total_mixed-total_ref:+d}")

# 结论
print(f"\n" + "=" * 80)
print("📋 结论")
print("=" * 80)

if len(different_files) == 0 and len(bbox_count_diff) == 0:
    print(f"\n✅ 所有文件的类别完全一致！")
    print(f"\n  检查文件数: {len(common_files)}")
    print(f"  类别一致率: 100%")
elif len(different_files) < len(common_files) * 0.05:  # 少于5%差异
    print(f"\n✅ 大部分文件类别一致")
    print(f"\n  一致文件: {len(identical_files)}/{len(common_files)} ({len(identical_files)/len(common_files)*100:.1f}%)")
    print(f"  差异文件: {len(different_files)}/{len(common_files)} ({len(different_files)/len(common_files)*100:.1f}%)")
    print(f"\n  建议: 差异较小，可以使用Mixed目录")
else:
    print(f"\n⚠️  存在较多类别差异")
    print(f"\n  一致文件: {len(identical_files)}/{len(common_files)} ({len(identical_files)/len(common_files)*100:.1f}%)")
    print(f"  差异文件: {len(different_files)}/{len(common_files)} ({len(different_files)/len(common_files)*100:.1f}%)")
    print(f"\n  建议:")
    print(f"    1. 检查Mixed生成脚本的类别映射")
    print(f"    2. 考虑直接使用参考目录的.txt文件")
    print(f"    3. 或者重新运行: python process_valid_from_json.py")

print("=" * 80)




对比F:\PPE1\calibration_dataset\valid\labels_mixed与F:\PPE1\valid\labels
中同名文件的类别是否一致
"""

from pathlib import Path
from collections import defaultdict

print("=" * 80)
print("🔍 对比Valid数据集类别一致性")
print("=" * 80)

# 类别名称映射（PPE数据集）
CLASS_NAMES = {
    0: 'Hardhat',
    1: 'NO-Hardhat',
    2: 'Safety Vest',
    3: 'NO-Safety Vest',
    4: 'Gloves',
    5: 'NO-Gloves',
    6: 'Goggles',
    7: 'NO-Goggles',
}

def get_class_name(class_id):
    """获取类别名称"""
    return CLASS_NAMES.get(class_id, f'Unknown-{class_id}')

def format_class(class_id):
    """格式化类别显示（ID + 名称）"""
    return f"类别{class_id}({get_class_name(class_id)})"

# 路径配置
mixed_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed')
ref_dir = Path(r'F:\PPE1\valid\labels')

# 检查两种可能的拼写
if not mixed_dir.exists():
    alt_mixed_dir = Path(r'F:\PPE1\calibration_dataset\valid\label_mixed')
    if alt_mixed_dir.exists():
        mixed_dir = alt_mixed_dir

print(f"\n【目录】")
print(f"  Mixed: {mixed_dir}")
print(f"  参考:  {ref_dir}")

# 检查目录是否存在
if not mixed_dir.exists():
    print(f"\n❌ Mixed目录不存在: {mixed_dir}")
    exit(1)

if not ref_dir.exists():
    print(f"\n❌ 参考目录不存在: {ref_dir}")
    exit(1)

# 获取文件列表
mixed_txt_files = {f.stem: f for f in mixed_dir.glob('*.txt')}
ref_txt_files = {f.stem: f for f in ref_dir.glob('*.txt')}

print(f"\n【文件统计】")
print(f"  Mixed目录: {len(mixed_txt_files)}个.txt文件")
print(f"  参考目录:  {len(ref_txt_files)}个.txt文件")

# 找出共同文件
common_files = set(mixed_txt_files.keys()) & set(ref_txt_files.keys())
only_mixed = set(mixed_txt_files.keys()) - set(ref_txt_files.keys())
only_ref = set(ref_txt_files.keys()) - set(mixed_txt_files.keys())

print(f"\n  共同文件: {len(common_files)}个")
print(f"  仅在Mixed: {len(only_mixed)}个")
print(f"  仅在参考: {len(only_ref)}个")

if only_mixed:
    print(f"\n  前10个仅在Mixed的文件:")
    for stem in list(only_mixed)[:10]:
        print(f"    - {stem}")

if only_ref:
    print(f"\n  前10个仅在参考的文件:")
    for stem in list(only_ref)[:10]:
        print(f"    - {stem}")

# 对比共同文件的类别
print(f"\n" + "=" * 80)
print("📊 类别对比分析")
print("=" * 80)

identical_files = []
different_files = []
bbox_count_diff = []

class_diff_stats = defaultdict(lambda: defaultdict(int))  # {file: {cls_ref: cls_mixed}}

for stem in sorted(common_files):
    mixed_file = mixed_txt_files[stem]
    ref_file = ref_txt_files[stem]
    
    try:
        # 读取Mixed文件的类别
        with open(mixed_file, 'r') as f:
            mixed_lines = [l.strip() for l in f if l.strip()]
        
        mixed_classes = []
        for line in mixed_lines:
            parts = line.split()
            if len(parts) >= 5:
                mixed_classes.append(int(parts[0]))
        
        # 读取参考文件的类别
        with open(ref_file, 'r') as f:
            ref_lines = [l.strip() for l in f if l.strip()]
        
        ref_classes = []
        for line in ref_lines:
            parts = line.split()
            if len(parts) >= 5:
                ref_classes.append(int(parts[0]))
        
        # 检查bbox数量是否一致
        if len(mixed_classes) != len(ref_classes):
            bbox_count_diff.append({
                'file': stem,
                'mixed_count': len(mixed_classes),
                'ref_count': len(ref_classes)
            })
            continue
        
        # 检查类别是否一致
        if mixed_classes == ref_classes:
            identical_files.append(stem)
        else:
            # 记录每个bbox的类别差异
            diff_detail = []
            for i, (ref_cls, mixed_cls) in enumerate(zip(ref_classes, mixed_classes)):
                if ref_cls != mixed_cls:
                    diff_detail.append({
                        'bbox_idx': i,
                        'ref_cls': ref_cls,
                        'mixed_cls': mixed_cls
                    })
                    class_diff_stats[ref_cls][mixed_cls] += 1
            
            different_files.append({
                'file': stem,
                'ref_classes': ref_classes,
                'mixed_classes': mixed_classes,
                'diff_detail': diff_detail
            })
    
    except Exception as e:
        print(f"⚠️  处理失败: {stem} - {e}")

# 显示统计结果
print(f"\n【对比结果】")
print(f"  类别完全一致: {len(identical_files)}个文件 ({len(identical_files)/len(common_files)*100:.1f}%)")
print(f"  类别有差异:   {len(different_files)}个文件 ({len(different_files)/len(common_files)*100:.1f}%)")
print(f"  bbox数量不同: {len(bbox_count_diff)}个文件 ({len(bbox_count_diff)/len(common_files)*100:.1f}%)")

# 显示bbox数量差异的样本
if bbox_count_diff:
    print(f"\n【bbox数量不同的文件（前10个）】")
    for item in bbox_count_diff[:10]:
        print(f"  {item['file']}")
        print(f"    Mixed: {item['mixed_count']}个bbox")
        print(f"    参考:  {item['ref_count']}个bbox")

# 显示类别差异的详细信息
if different_files:
    print(f"\n【类别差异详情（前10个文件）】")
    for i, item in enumerate(different_files[:10], 1):
        print(f"\n  [{i}] {item['file']}")
        print(f"    总bbox: {len(item['ref_classes'])}个")
        print(f"    差异数: {len(item['diff_detail'])}个")
        
        # 显示前3个差异
        for diff in item['diff_detail'][:3]:
            ref_label = format_class(diff['ref_cls'])
            mixed_label = format_class(diff['mixed_cls'])
            print(f"      bbox#{diff['bbox_idx']}: 参考={ref_label}, Mixed={mixed_label}")
        
        if len(item['diff_detail']) > 3:
            print(f"      ... 还有{len(item['diff_detail'])-3}个差异")

# 类别映射统计
if class_diff_stats:
    print(f"\n" + "=" * 80)
    print("📊 类别映射统计")
    print("=" * 80)
    print(f"\n参考类别 → Mixed类别 的映射关系:")
    
    for ref_cls in sorted(class_diff_stats.keys()):
        mixed_mappings = class_diff_stats[ref_cls]
        total_count = sum(mixed_mappings.values())
        ref_label = format_class(ref_cls)
        print(f"\n  参考{ref_label} ({total_count}个bbox):")
        for mixed_cls, count in sorted(mixed_mappings.items(), key=lambda x: -x[1]):
            percentage = count / total_count * 100
            mixed_label = format_class(mixed_cls)
            print(f"    → Mixed{mixed_label}: {count}个 ({percentage:.1f}%)")

# 整体类别分布对比
print(f"\n" + "=" * 80)
print("📊 整体类别分布对比")
print("=" * 80)

mixed_class_dist = defaultdict(int)
ref_class_dist = defaultdict(int)

for stem in common_files:
    # Mixed分布
    try:
        with open(mixed_txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    mixed_class_dist[int(parts[0])] += 1
    except:
        pass
    
    # 参考分布
    try:
        with open(ref_txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    ref_class_dist[int(parts[0])] += 1
    except:
        pass

total_mixed = sum(mixed_class_dist.values())
total_ref = sum(ref_class_dist.values())

print(f"\n【类别分布】")
print(f"  {'类别':<30} {'参考目录':<20} {'Mixed目录':<20} {'差异':<15}")
print(f"  {'-'*30} {'-'*20} {'-'*20} {'-'*15}")

for cls_id in range(8):
    ref_count = ref_class_dist.get(cls_id, 0)
    mixed_count = mixed_class_dist.get(cls_id, 0)
    
    ref_pct = ref_count / total_ref * 100 if total_ref > 0 else 0
    mixed_pct = mixed_count / total_mixed * 100 if total_mixed > 0 else 0
    
    diff = mixed_count - ref_count
    diff_str = f"{diff:+d}" if diff != 0 else "0"
    
    status = "✅" if diff == 0 else "⚠️ "
    
    # 格式化类别标签
    class_label = f"{cls_id}({get_class_name(cls_id)})"
    
    print(f"  {status} {class_label:<28} {ref_count:5d} ({ref_pct:5.1f}%)   {mixed_count:5d} ({mixed_pct:5.1f}%)   {diff_str:>6}")

print(f"\n  总计: 参考={total_ref}, Mixed={total_mixed}, 差异={total_mixed-total_ref:+d}")

# 结论
print(f"\n" + "=" * 80)
print("📋 结论")
print("=" * 80)

if len(different_files) == 0 and len(bbox_count_diff) == 0:
    print(f"\n✅ 所有文件的类别完全一致！")
    print(f"\n  检查文件数: {len(common_files)}")
    print(f"  类别一致率: 100%")
elif len(different_files) < len(common_files) * 0.05:  # 少于5%差异
    print(f"\n✅ 大部分文件类别一致")
    print(f"\n  一致文件: {len(identical_files)}/{len(common_files)} ({len(identical_files)/len(common_files)*100:.1f}%)")
    print(f"  差异文件: {len(different_files)}/{len(common_files)} ({len(different_files)/len(common_files)*100:.1f}%)")
    print(f"\n  建议: 差异较小，可以使用Mixed目录")
else:
    print(f"\n⚠️  存在较多类别差异")
    print(f"\n  一致文件: {len(identical_files)}/{len(common_files)} ({len(identical_files)/len(common_files)*100:.1f}%)")
    print(f"  差异文件: {len(different_files)}/{len(common_files)} ({len(different_files)/len(common_files)*100:.1f}%)")
    print(f"\n  建议:")
    print(f"    1. 检查Mixed生成脚本的类别映射")
    print(f"    2. 考虑直接使用参考目录的.txt文件")
    print(f"    3. 或者重新运行: python process_valid_from_json.py")

print("=" * 80)


对比F:\PPE1\calibration_dataset\valid\labels_mixed与F:\PPE1\valid\labels
中同名文件的类别是否一致
"""

from pathlib import Path
from collections import defaultdict

print("=" * 80)
print("🔍 对比Valid数据集类别一致性")
print("=" * 80)

# 类别名称映射（PPE数据集）
CLASS_NAMES = {
    0: 'Hardhat',
    1: 'NO-Hardhat',
    2: 'Safety Vest',
    3: 'NO-Safety Vest',
    4: 'Gloves',
    5: 'NO-Gloves',
    6: 'Goggles',
    7: 'NO-Goggles',
}

def get_class_name(class_id):
    """获取类别名称"""
    return CLASS_NAMES.get(class_id, f'Unknown-{class_id}')

def format_class(class_id):
    """格式化类别显示（ID + 名称）"""
    return f"类别{class_id}({get_class_name(class_id)})"

# 路径配置
mixed_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed')
ref_dir = Path(r'F:\PPE1\valid\labels')

# 检查两种可能的拼写
if not mixed_dir.exists():
    alt_mixed_dir = Path(r'F:\PPE1\calibration_dataset\valid\label_mixed')
    if alt_mixed_dir.exists():
        mixed_dir = alt_mixed_dir

print(f"\n【目录】")
print(f"  Mixed: {mixed_dir}")
print(f"  参考:  {ref_dir}")

# 检查目录是否存在
if not mixed_dir.exists():
    print(f"\n❌ Mixed目录不存在: {mixed_dir}")
    exit(1)

if not ref_dir.exists():
    print(f"\n❌ 参考目录不存在: {ref_dir}")
    exit(1)

# 获取文件列表
mixed_txt_files = {f.stem: f for f in mixed_dir.glob('*.txt')}
ref_txt_files = {f.stem: f for f in ref_dir.glob('*.txt')}

print(f"\n【文件统计】")
print(f"  Mixed目录: {len(mixed_txt_files)}个.txt文件")
print(f"  参考目录:  {len(ref_txt_files)}个.txt文件")

# 找出共同文件
common_files = set(mixed_txt_files.keys()) & set(ref_txt_files.keys())
only_mixed = set(mixed_txt_files.keys()) - set(ref_txt_files.keys())
only_ref = set(ref_txt_files.keys()) - set(mixed_txt_files.keys())

print(f"\n  共同文件: {len(common_files)}个")
print(f"  仅在Mixed: {len(only_mixed)}个")
print(f"  仅在参考: {len(only_ref)}个")

if only_mixed:
    print(f"\n  前10个仅在Mixed的文件:")
    for stem in list(only_mixed)[:10]:
        print(f"    - {stem}")

if only_ref:
    print(f"\n  前10个仅在参考的文件:")
    for stem in list(only_ref)[:10]:
        print(f"    - {stem}")

# 对比共同文件的类别
print(f"\n" + "=" * 80)
print("📊 类别对比分析")
print("=" * 80)

identical_files = []
different_files = []
bbox_count_diff = []

class_diff_stats = defaultdict(lambda: defaultdict(int))  # {file: {cls_ref: cls_mixed}}

for stem in sorted(common_files):
    mixed_file = mixed_txt_files[stem]
    ref_file = ref_txt_files[stem]
    
    try:
        # 读取Mixed文件的类别
        with open(mixed_file, 'r') as f:
            mixed_lines = [l.strip() for l in f if l.strip()]
        
        mixed_classes = []
        for line in mixed_lines:
            parts = line.split()
            if len(parts) >= 5:
                mixed_classes.append(int(parts[0]))
        
        # 读取参考文件的类别
        with open(ref_file, 'r') as f:
            ref_lines = [l.strip() for l in f if l.strip()]
        
        ref_classes = []
        for line in ref_lines:
            parts = line.split()
            if len(parts) >= 5:
                ref_classes.append(int(parts[0]))
        
        # 检查bbox数量是否一致
        if len(mixed_classes) != len(ref_classes):
            bbox_count_diff.append({
                'file': stem,
                'mixed_count': len(mixed_classes),
                'ref_count': len(ref_classes)
            })
            continue
        
        # 检查类别是否一致
        if mixed_classes == ref_classes:
            identical_files.append(stem)
        else:
            # 记录每个bbox的类别差异
            diff_detail = []
            for i, (ref_cls, mixed_cls) in enumerate(zip(ref_classes, mixed_classes)):
                if ref_cls != mixed_cls:
                    diff_detail.append({
                        'bbox_idx': i,
                        'ref_cls': ref_cls,
                        'mixed_cls': mixed_cls
                    })
                    class_diff_stats[ref_cls][mixed_cls] += 1
            
            different_files.append({
                'file': stem,
                'ref_classes': ref_classes,
                'mixed_classes': mixed_classes,
                'diff_detail': diff_detail
            })
    
    except Exception as e:
        print(f"⚠️  处理失败: {stem} - {e}")

# 显示统计结果
print(f"\n【对比结果】")
print(f"  类别完全一致: {len(identical_files)}个文件 ({len(identical_files)/len(common_files)*100:.1f}%)")
print(f"  类别有差异:   {len(different_files)}个文件 ({len(different_files)/len(common_files)*100:.1f}%)")
print(f"  bbox数量不同: {len(bbox_count_diff)}个文件 ({len(bbox_count_diff)/len(common_files)*100:.1f}%)")

# 显示bbox数量差异的样本
if bbox_count_diff:
    print(f"\n【bbox数量不同的文件（前10个）】")
    for item in bbox_count_diff[:10]:
        print(f"  {item['file']}")
        print(f"    Mixed: {item['mixed_count']}个bbox")
        print(f"    参考:  {item['ref_count']}个bbox")

# 显示类别差异的详细信息
if different_files:
    print(f"\n【类别差异详情（前10个文件）】")
    for i, item in enumerate(different_files[:10], 1):
        print(f"\n  [{i}] {item['file']}")
        print(f"    总bbox: {len(item['ref_classes'])}个")
        print(f"    差异数: {len(item['diff_detail'])}个")
        
        # 显示前3个差异
        for diff in item['diff_detail'][:3]:
            ref_label = format_class(diff['ref_cls'])
            mixed_label = format_class(diff['mixed_cls'])
            print(f"      bbox#{diff['bbox_idx']}: 参考={ref_label}, Mixed={mixed_label}")
        
        if len(item['diff_detail']) > 3:
            print(f"      ... 还有{len(item['diff_detail'])-3}个差异")

# 类别映射统计
if class_diff_stats:
    print(f"\n" + "=" * 80)
    print("📊 类别映射统计")
    print("=" * 80)
    print(f"\n参考类别 → Mixed类别 的映射关系:")
    
    for ref_cls in sorted(class_diff_stats.keys()):
        mixed_mappings = class_diff_stats[ref_cls]
        total_count = sum(mixed_mappings.values())
        ref_label = format_class(ref_cls)
        print(f"\n  参考{ref_label} ({total_count}个bbox):")
        for mixed_cls, count in sorted(mixed_mappings.items(), key=lambda x: -x[1]):
            percentage = count / total_count * 100
            mixed_label = format_class(mixed_cls)
            print(f"    → Mixed{mixed_label}: {count}个 ({percentage:.1f}%)")

# 整体类别分布对比
print(f"\n" + "=" * 80)
print("📊 整体类别分布对比")
print("=" * 80)

mixed_class_dist = defaultdict(int)
ref_class_dist = defaultdict(int)

for stem in common_files:
    # Mixed分布
    try:
        with open(mixed_txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    mixed_class_dist[int(parts[0])] += 1
    except:
        pass
    
    # 参考分布
    try:
        with open(ref_txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    ref_class_dist[int(parts[0])] += 1
    except:
        pass

total_mixed = sum(mixed_class_dist.values())
total_ref = sum(ref_class_dist.values())

print(f"\n【类别分布】")
print(f"  {'类别':<30} {'参考目录':<20} {'Mixed目录':<20} {'差异':<15}")
print(f"  {'-'*30} {'-'*20} {'-'*20} {'-'*15}")

for cls_id in range(8):
    ref_count = ref_class_dist.get(cls_id, 0)
    mixed_count = mixed_class_dist.get(cls_id, 0)
    
    ref_pct = ref_count / total_ref * 100 if total_ref > 0 else 0
    mixed_pct = mixed_count / total_mixed * 100 if total_mixed > 0 else 0
    
    diff = mixed_count - ref_count
    diff_str = f"{diff:+d}" if diff != 0 else "0"
    
    status = "✅" if diff == 0 else "⚠️ "
    
    # 格式化类别标签
    class_label = f"{cls_id}({get_class_name(cls_id)})"
    
    print(f"  {status} {class_label:<28} {ref_count:5d} ({ref_pct:5.1f}%)   {mixed_count:5d} ({mixed_pct:5.1f}%)   {diff_str:>6}")

print(f"\n  总计: 参考={total_ref}, Mixed={total_mixed}, 差异={total_mixed-total_ref:+d}")

# 结论
print(f"\n" + "=" * 80)
print("📋 结论")
print("=" * 80)

if len(different_files) == 0 and len(bbox_count_diff) == 0:
    print(f"\n✅ 所有文件的类别完全一致！")
    print(f"\n  检查文件数: {len(common_files)}")
    print(f"  类别一致率: 100%")
elif len(different_files) < len(common_files) * 0.05:  # 少于5%差异
    print(f"\n✅ 大部分文件类别一致")
    print(f"\n  一致文件: {len(identical_files)}/{len(common_files)} ({len(identical_files)/len(common_files)*100:.1f}%)")
    print(f"  差异文件: {len(different_files)}/{len(common_files)} ({len(different_files)/len(common_files)*100:.1f}%)")
    print(f"\n  建议: 差异较小，可以使用Mixed目录")
else:
    print(f"\n⚠️  存在较多类别差异")
    print(f"\n  一致文件: {len(identical_files)}/{len(common_files)} ({len(identical_files)/len(common_files)*100:.1f}%)")
    print(f"  差异文件: {len(different_files)}/{len(common_files)} ({len(different_files)/len(common_files)*100:.1f}%)")
    print(f"\n  建议:")
    print(f"    1. 检查Mixed生成脚本的类别映射")
    print(f"    2. 考虑直接使用参考目录的.txt文件")
    print(f"    3. 或者重新运行: python process_valid_from_json.py")

print("=" * 80)




对比F:\PPE1\calibration_dataset\valid\labels_mixed与F:\PPE1\valid\labels
中同名文件的类别是否一致
"""

from pathlib import Path
from collections import defaultdict

print("=" * 80)
print("🔍 对比Valid数据集类别一致性")
print("=" * 80)

# 类别名称映射（PPE数据集）
CLASS_NAMES = {
    0: 'Hardhat',
    1: 'NO-Hardhat',
    2: 'Safety Vest',
    3: 'NO-Safety Vest',
    4: 'Gloves',
    5: 'NO-Gloves',
    6: 'Goggles',
    7: 'NO-Goggles',
}

def get_class_name(class_id):
    """获取类别名称"""
    return CLASS_NAMES.get(class_id, f'Unknown-{class_id}')

def format_class(class_id):
    """格式化类别显示（ID + 名称）"""
    return f"类别{class_id}({get_class_name(class_id)})"

# 路径配置
mixed_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed')
ref_dir = Path(r'F:\PPE1\valid\labels')

# 检查两种可能的拼写
if not mixed_dir.exists():
    alt_mixed_dir = Path(r'F:\PPE1\calibration_dataset\valid\label_mixed')
    if alt_mixed_dir.exists():
        mixed_dir = alt_mixed_dir

print(f"\n【目录】")
print(f"  Mixed: {mixed_dir}")
print(f"  参考:  {ref_dir}")

# 检查目录是否存在
if not mixed_dir.exists():
    print(f"\n❌ Mixed目录不存在: {mixed_dir}")
    exit(1)

if not ref_dir.exists():
    print(f"\n❌ 参考目录不存在: {ref_dir}")
    exit(1)

# 获取文件列表
mixed_txt_files = {f.stem: f for f in mixed_dir.glob('*.txt')}
ref_txt_files = {f.stem: f for f in ref_dir.glob('*.txt')}

print(f"\n【文件统计】")
print(f"  Mixed目录: {len(mixed_txt_files)}个.txt文件")
print(f"  参考目录:  {len(ref_txt_files)}个.txt文件")

# 找出共同文件
common_files = set(mixed_txt_files.keys()) & set(ref_txt_files.keys())
only_mixed = set(mixed_txt_files.keys()) - set(ref_txt_files.keys())
only_ref = set(ref_txt_files.keys()) - set(mixed_txt_files.keys())

print(f"\n  共同文件: {len(common_files)}个")
print(f"  仅在Mixed: {len(only_mixed)}个")
print(f"  仅在参考: {len(only_ref)}个")

if only_mixed:
    print(f"\n  前10个仅在Mixed的文件:")
    for stem in list(only_mixed)[:10]:
        print(f"    - {stem}")

if only_ref:
    print(f"\n  前10个仅在参考的文件:")
    for stem in list(only_ref)[:10]:
        print(f"    - {stem}")

# 对比共同文件的类别
print(f"\n" + "=" * 80)
print("📊 类别对比分析")
print("=" * 80)

identical_files = []
different_files = []
bbox_count_diff = []

class_diff_stats = defaultdict(lambda: defaultdict(int))  # {file: {cls_ref: cls_mixed}}

for stem in sorted(common_files):
    mixed_file = mixed_txt_files[stem]
    ref_file = ref_txt_files[stem]
    
    try:
        # 读取Mixed文件的类别
        with open(mixed_file, 'r') as f:
            mixed_lines = [l.strip() for l in f if l.strip()]
        
        mixed_classes = []
        for line in mixed_lines:
            parts = line.split()
            if len(parts) >= 5:
                mixed_classes.append(int(parts[0]))
        
        # 读取参考文件的类别
        with open(ref_file, 'r') as f:
            ref_lines = [l.strip() for l in f if l.strip()]
        
        ref_classes = []
        for line in ref_lines:
            parts = line.split()
            if len(parts) >= 5:
                ref_classes.append(int(parts[0]))
        
        # 检查bbox数量是否一致
        if len(mixed_classes) != len(ref_classes):
            bbox_count_diff.append({
                'file': stem,
                'mixed_count': len(mixed_classes),
                'ref_count': len(ref_classes)
            })
            continue
        
        # 检查类别是否一致
        if mixed_classes == ref_classes:
            identical_files.append(stem)
        else:
            # 记录每个bbox的类别差异
            diff_detail = []
            for i, (ref_cls, mixed_cls) in enumerate(zip(ref_classes, mixed_classes)):
                if ref_cls != mixed_cls:
                    diff_detail.append({
                        'bbox_idx': i,
                        'ref_cls': ref_cls,
                        'mixed_cls': mixed_cls
                    })
                    class_diff_stats[ref_cls][mixed_cls] += 1
            
            different_files.append({
                'file': stem,
                'ref_classes': ref_classes,
                'mixed_classes': mixed_classes,
                'diff_detail': diff_detail
            })
    
    except Exception as e:
        print(f"⚠️  处理失败: {stem} - {e}")

# 显示统计结果
print(f"\n【对比结果】")
print(f"  类别完全一致: {len(identical_files)}个文件 ({len(identical_files)/len(common_files)*100:.1f}%)")
print(f"  类别有差异:   {len(different_files)}个文件 ({len(different_files)/len(common_files)*100:.1f}%)")
print(f"  bbox数量不同: {len(bbox_count_diff)}个文件 ({len(bbox_count_diff)/len(common_files)*100:.1f}%)")

# 显示bbox数量差异的样本
if bbox_count_diff:
    print(f"\n【bbox数量不同的文件（前10个）】")
    for item in bbox_count_diff[:10]:
        print(f"  {item['file']}")
        print(f"    Mixed: {item['mixed_count']}个bbox")
        print(f"    参考:  {item['ref_count']}个bbox")

# 显示类别差异的详细信息
if different_files:
    print(f"\n【类别差异详情（前10个文件）】")
    for i, item in enumerate(different_files[:10], 1):
        print(f"\n  [{i}] {item['file']}")
        print(f"    总bbox: {len(item['ref_classes'])}个")
        print(f"    差异数: {len(item['diff_detail'])}个")
        
        # 显示前3个差异
        for diff in item['diff_detail'][:3]:
            ref_label = format_class(diff['ref_cls'])
            mixed_label = format_class(diff['mixed_cls'])
            print(f"      bbox#{diff['bbox_idx']}: 参考={ref_label}, Mixed={mixed_label}")
        
        if len(item['diff_detail']) > 3:
            print(f"      ... 还有{len(item['diff_detail'])-3}个差异")

# 类别映射统计
if class_diff_stats:
    print(f"\n" + "=" * 80)
    print("📊 类别映射统计")
    print("=" * 80)
    print(f"\n参考类别 → Mixed类别 的映射关系:")
    
    for ref_cls in sorted(class_diff_stats.keys()):
        mixed_mappings = class_diff_stats[ref_cls]
        total_count = sum(mixed_mappings.values())
        ref_label = format_class(ref_cls)
        print(f"\n  参考{ref_label} ({total_count}个bbox):")
        for mixed_cls, count in sorted(mixed_mappings.items(), key=lambda x: -x[1]):
            percentage = count / total_count * 100
            mixed_label = format_class(mixed_cls)
            print(f"    → Mixed{mixed_label}: {count}个 ({percentage:.1f}%)")

# 整体类别分布对比
print(f"\n" + "=" * 80)
print("📊 整体类别分布对比")
print("=" * 80)

mixed_class_dist = defaultdict(int)
ref_class_dist = defaultdict(int)

for stem in common_files:
    # Mixed分布
    try:
        with open(mixed_txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    mixed_class_dist[int(parts[0])] += 1
    except:
        pass
    
    # 参考分布
    try:
        with open(ref_txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    ref_class_dist[int(parts[0])] += 1
    except:
        pass

total_mixed = sum(mixed_class_dist.values())
total_ref = sum(ref_class_dist.values())

print(f"\n【类别分布】")
print(f"  {'类别':<30} {'参考目录':<20} {'Mixed目录':<20} {'差异':<15}")
print(f"  {'-'*30} {'-'*20} {'-'*20} {'-'*15}")

for cls_id in range(8):
    ref_count = ref_class_dist.get(cls_id, 0)
    mixed_count = mixed_class_dist.get(cls_id, 0)
    
    ref_pct = ref_count / total_ref * 100 if total_ref > 0 else 0
    mixed_pct = mixed_count / total_mixed * 100 if total_mixed > 0 else 0
    
    diff = mixed_count - ref_count
    diff_str = f"{diff:+d}" if diff != 0 else "0"
    
    status = "✅" if diff == 0 else "⚠️ "
    
    # 格式化类别标签
    class_label = f"{cls_id}({get_class_name(cls_id)})"
    
    print(f"  {status} {class_label:<28} {ref_count:5d} ({ref_pct:5.1f}%)   {mixed_count:5d} ({mixed_pct:5.1f}%)   {diff_str:>6}")

print(f"\n  总计: 参考={total_ref}, Mixed={total_mixed}, 差异={total_mixed-total_ref:+d}")

# 结论
print(f"\n" + "=" * 80)
print("📋 结论")
print("=" * 80)

if len(different_files) == 0 and len(bbox_count_diff) == 0:
    print(f"\n✅ 所有文件的类别完全一致！")
    print(f"\n  检查文件数: {len(common_files)}")
    print(f"  类别一致率: 100%")
elif len(different_files) < len(common_files) * 0.05:  # 少于5%差异
    print(f"\n✅ 大部分文件类别一致")
    print(f"\n  一致文件: {len(identical_files)}/{len(common_files)} ({len(identical_files)/len(common_files)*100:.1f}%)")
    print(f"  差异文件: {len(different_files)}/{len(common_files)} ({len(different_files)/len(common_files)*100:.1f}%)")
    print(f"\n  建议: 差异较小，可以使用Mixed目录")
else:
    print(f"\n⚠️  存在较多类别差异")
    print(f"\n  一致文件: {len(identical_files)}/{len(common_files)} ({len(identical_files)/len(common_files)*100:.1f}%)")
    print(f"  差异文件: {len(different_files)}/{len(common_files)} ({len(different_files)/len(common_files)*100:.1f}%)")
    print(f"\n  建议:")
    print(f"    1. 检查Mixed生成脚本的类别映射")
    print(f"    2. 考虑直接使用参考目录的.txt文件")
    print(f"    3. 或者重新运行: python process_valid_from_json.py")

print("=" * 80)


对比F:\PPE1\calibration_dataset\valid\labels_mixed与F:\PPE1\valid\labels
中同名文件的类别是否一致
"""

from pathlib import Path
from collections import defaultdict

print("=" * 80)
print("🔍 对比Valid数据集类别一致性")
print("=" * 80)

# 类别名称映射（PPE数据集）
CLASS_NAMES = {
    0: 'Hardhat',
    1: 'NO-Hardhat',
    2: 'Safety Vest',
    3: 'NO-Safety Vest',
    4: 'Gloves',
    5: 'NO-Gloves',
    6: 'Goggles',
    7: 'NO-Goggles',
}

def get_class_name(class_id):
    """获取类别名称"""
    return CLASS_NAMES.get(class_id, f'Unknown-{class_id}')

def format_class(class_id):
    """格式化类别显示（ID + 名称）"""
    return f"类别{class_id}({get_class_name(class_id)})"

# 路径配置
mixed_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed')
ref_dir = Path(r'F:\PPE1\valid\labels')

# 检查两种可能的拼写
if not mixed_dir.exists():
    alt_mixed_dir = Path(r'F:\PPE1\calibration_dataset\valid\label_mixed')
    if alt_mixed_dir.exists():
        mixed_dir = alt_mixed_dir

print(f"\n【目录】")
print(f"  Mixed: {mixed_dir}")
print(f"  参考:  {ref_dir}")

# 检查目录是否存在
if not mixed_dir.exists():
    print(f"\n❌ Mixed目录不存在: {mixed_dir}")
    exit(1)

if not ref_dir.exists():
    print(f"\n❌ 参考目录不存在: {ref_dir}")
    exit(1)

# 获取文件列表
mixed_txt_files = {f.stem: f for f in mixed_dir.glob('*.txt')}
ref_txt_files = {f.stem: f for f in ref_dir.glob('*.txt')}

print(f"\n【文件统计】")
print(f"  Mixed目录: {len(mixed_txt_files)}个.txt文件")
print(f"  参考目录:  {len(ref_txt_files)}个.txt文件")

# 找出共同文件
common_files = set(mixed_txt_files.keys()) & set(ref_txt_files.keys())
only_mixed = set(mixed_txt_files.keys()) - set(ref_txt_files.keys())
only_ref = set(ref_txt_files.keys()) - set(mixed_txt_files.keys())

print(f"\n  共同文件: {len(common_files)}个")
print(f"  仅在Mixed: {len(only_mixed)}个")
print(f"  仅在参考: {len(only_ref)}个")

if only_mixed:
    print(f"\n  前10个仅在Mixed的文件:")
    for stem in list(only_mixed)[:10]:
        print(f"    - {stem}")

if only_ref:
    print(f"\n  前10个仅在参考的文件:")
    for stem in list(only_ref)[:10]:
        print(f"    - {stem}")

# 对比共同文件的类别
print(f"\n" + "=" * 80)
print("📊 类别对比分析")
print("=" * 80)

identical_files = []
different_files = []
bbox_count_diff = []

class_diff_stats = defaultdict(lambda: defaultdict(int))  # {file: {cls_ref: cls_mixed}}

for stem in sorted(common_files):
    mixed_file = mixed_txt_files[stem]
    ref_file = ref_txt_files[stem]
    
    try:
        # 读取Mixed文件的类别
        with open(mixed_file, 'r') as f:
            mixed_lines = [l.strip() for l in f if l.strip()]
        
        mixed_classes = []
        for line in mixed_lines:
            parts = line.split()
            if len(parts) >= 5:
                mixed_classes.append(int(parts[0]))
        
        # 读取参考文件的类别
        with open(ref_file, 'r') as f:
            ref_lines = [l.strip() for l in f if l.strip()]
        
        ref_classes = []
        for line in ref_lines:
            parts = line.split()
            if len(parts) >= 5:
                ref_classes.append(int(parts[0]))
        
        # 检查bbox数量是否一致
        if len(mixed_classes) != len(ref_classes):
            bbox_count_diff.append({
                'file': stem,
                'mixed_count': len(mixed_classes),
                'ref_count': len(ref_classes)
            })
            continue
        
        # 检查类别是否一致
        if mixed_classes == ref_classes:
            identical_files.append(stem)
        else:
            # 记录每个bbox的类别差异
            diff_detail = []
            for i, (ref_cls, mixed_cls) in enumerate(zip(ref_classes, mixed_classes)):
                if ref_cls != mixed_cls:
                    diff_detail.append({
                        'bbox_idx': i,
                        'ref_cls': ref_cls,
                        'mixed_cls': mixed_cls
                    })
                    class_diff_stats[ref_cls][mixed_cls] += 1
            
            different_files.append({
                'file': stem,
                'ref_classes': ref_classes,
                'mixed_classes': mixed_classes,
                'diff_detail': diff_detail
            })
    
    except Exception as e:
        print(f"⚠️  处理失败: {stem} - {e}")

# 显示统计结果
print(f"\n【对比结果】")
print(f"  类别完全一致: {len(identical_files)}个文件 ({len(identical_files)/len(common_files)*100:.1f}%)")
print(f"  类别有差异:   {len(different_files)}个文件 ({len(different_files)/len(common_files)*100:.1f}%)")
print(f"  bbox数量不同: {len(bbox_count_diff)}个文件 ({len(bbox_count_diff)/len(common_files)*100:.1f}%)")

# 显示bbox数量差异的样本
if bbox_count_diff:
    print(f"\n【bbox数量不同的文件（前10个）】")
    for item in bbox_count_diff[:10]:
        print(f"  {item['file']}")
        print(f"    Mixed: {item['mixed_count']}个bbox")
        print(f"    参考:  {item['ref_count']}个bbox")

# 显示类别差异的详细信息
if different_files:
    print(f"\n【类别差异详情（前10个文件）】")
    for i, item in enumerate(different_files[:10], 1):
        print(f"\n  [{i}] {item['file']}")
        print(f"    总bbox: {len(item['ref_classes'])}个")
        print(f"    差异数: {len(item['diff_detail'])}个")
        
        # 显示前3个差异
        for diff in item['diff_detail'][:3]:
            ref_label = format_class(diff['ref_cls'])
            mixed_label = format_class(diff['mixed_cls'])
            print(f"      bbox#{diff['bbox_idx']}: 参考={ref_label}, Mixed={mixed_label}")
        
        if len(item['diff_detail']) > 3:
            print(f"      ... 还有{len(item['diff_detail'])-3}个差异")

# 类别映射统计
if class_diff_stats:
    print(f"\n" + "=" * 80)
    print("📊 类别映射统计")
    print("=" * 80)
    print(f"\n参考类别 → Mixed类别 的映射关系:")
    
    for ref_cls in sorted(class_diff_stats.keys()):
        mixed_mappings = class_diff_stats[ref_cls]
        total_count = sum(mixed_mappings.values())
        ref_label = format_class(ref_cls)
        print(f"\n  参考{ref_label} ({total_count}个bbox):")
        for mixed_cls, count in sorted(mixed_mappings.items(), key=lambda x: -x[1]):
            percentage = count / total_count * 100
            mixed_label = format_class(mixed_cls)
            print(f"    → Mixed{mixed_label}: {count}个 ({percentage:.1f}%)")

# 整体类别分布对比
print(f"\n" + "=" * 80)
print("📊 整体类别分布对比")
print("=" * 80)

mixed_class_dist = defaultdict(int)
ref_class_dist = defaultdict(int)

for stem in common_files:
    # Mixed分布
    try:
        with open(mixed_txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    mixed_class_dist[int(parts[0])] += 1
    except:
        pass
    
    # 参考分布
    try:
        with open(ref_txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    ref_class_dist[int(parts[0])] += 1
    except:
        pass

total_mixed = sum(mixed_class_dist.values())
total_ref = sum(ref_class_dist.values())

print(f"\n【类别分布】")
print(f"  {'类别':<30} {'参考目录':<20} {'Mixed目录':<20} {'差异':<15}")
print(f"  {'-'*30} {'-'*20} {'-'*20} {'-'*15}")

for cls_id in range(8):
    ref_count = ref_class_dist.get(cls_id, 0)
    mixed_count = mixed_class_dist.get(cls_id, 0)
    
    ref_pct = ref_count / total_ref * 100 if total_ref > 0 else 0
    mixed_pct = mixed_count / total_mixed * 100 if total_mixed > 0 else 0
    
    diff = mixed_count - ref_count
    diff_str = f"{diff:+d}" if diff != 0 else "0"
    
    status = "✅" if diff == 0 else "⚠️ "
    
    # 格式化类别标签
    class_label = f"{cls_id}({get_class_name(cls_id)})"
    
    print(f"  {status} {class_label:<28} {ref_count:5d} ({ref_pct:5.1f}%)   {mixed_count:5d} ({mixed_pct:5.1f}%)   {diff_str:>6}")

print(f"\n  总计: 参考={total_ref}, Mixed={total_mixed}, 差异={total_mixed-total_ref:+d}")

# 结论
print(f"\n" + "=" * 80)
print("📋 结论")
print("=" * 80)

if len(different_files) == 0 and len(bbox_count_diff) == 0:
    print(f"\n✅ 所有文件的类别完全一致！")
    print(f"\n  检查文件数: {len(common_files)}")
    print(f"  类别一致率: 100%")
elif len(different_files) < len(common_files) * 0.05:  # 少于5%差异
    print(f"\n✅ 大部分文件类别一致")
    print(f"\n  一致文件: {len(identical_files)}/{len(common_files)} ({len(identical_files)/len(common_files)*100:.1f}%)")
    print(f"  差异文件: {len(different_files)}/{len(common_files)} ({len(different_files)/len(common_files)*100:.1f}%)")
    print(f"\n  建议: 差异较小，可以使用Mixed目录")
else:
    print(f"\n⚠️  存在较多类别差异")
    print(f"\n  一致文件: {len(identical_files)}/{len(common_files)} ({len(identical_files)/len(common_files)*100:.1f}%)")
    print(f"  差异文件: {len(different_files)}/{len(common_files)} ({len(different_files)/len(common_files)*100:.1f}%)")
    print(f"\n  建议:")
    print(f"    1. 检查Mixed生成脚本的类别映射")
    print(f"    2. 考虑直接使用参考目录的.txt文件")
    print(f"    3. 或者重新运行: python process_valid_from_json.py")

print("=" * 80)



