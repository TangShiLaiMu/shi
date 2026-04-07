#!/usr/bin/env python3
"""
检查 F:\PPE1\calibration_dataset\valid\labels 中 .txt 文件的类别分布
并与 labels_mixed 进行对比
"""

from pathlib import Path
from collections import Counter

print("=" * 80)
print("🔍 检查 calibration_dataset/valid/labels 的类别")
print("=" * 80)

# 路径配置
labels_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels')
mixed_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed')

# 类别名称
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

def analyze_txt_directory(dir_path, name):
    """分析一个目录中的 .txt 文件类别分布"""
    print(f"\n{'='*80}")
    print(f"📊 分析目录: {name}")
    print(f"路径: {dir_path}")
    print(f"{'='*80}")
    
    if not dir_path.exists():
        print(f"❌ 目录不存在")
        return None
    
    txt_files = list(dir_path.glob('*.txt'))
    print(f"\n找到 {len(txt_files)} 个 .txt 文件")
    
    if len(txt_files) == 0:
        return None
    
    # 统计类别
    class_counter = Counter()
    total_bboxes = 0
    files_with_content = 0
    
    for txt_file in txt_files:
        try:
            with open(txt_file, 'r') as f:
                lines = [l.strip() for l in f if l.strip()]
            
            if lines:
                files_with_content += 1
                for line in lines:
                    parts = line.split()
                    if len(parts) >= 5:
                        cls_id = int(parts[0])
                        class_counter[cls_id] += 1
                        total_bboxes += 1
        except Exception as e:
            print(f"⚠️  读取失败: {txt_file.name} - {e}")
    
    print(f"\n【统计结果】")
    print(f"  有效文件: {files_with_content}/{len(txt_files)}")
    print(f"  总bbox数: {total_bboxes}")
    
    # 显示类别分布
    print(f"\n【类别分布】")
    print(f"  {'类别':<30} {'数量':<15} {'占比':<10}")
    print(f"  {'-'*30} {'-'*15} {'-'*10}")
    
    for cls_id in range(8):
        count = class_counter.get(cls_id, 0)
        percentage = count / total_bboxes * 100 if total_bboxes > 0 else 0
        class_name = CLASS_NAMES.get(cls_id, f'Unknown-{cls_id}')
        status = "✅" if count > 0 else "⚠️ "
        label_str = f"{cls_id}({class_name})"
        print(f"  {status} {label_str:<28} {count:<14} {percentage:>5.1f}%")
    
    # 检查超出范围的类别
    out_of_range = {k: v for k, v in class_counter.items() if k < 0 or k > 7}
    if out_of_range:
        print(f"\n⚠️  【超出范围的类别】")
        for cls_id, count in sorted(out_of_range.items()):
            percentage = count / total_bboxes * 100
            print(f"  类别{cls_id}: {count}个 ({percentage:.1f}%)")
    
    return class_counter

# 分析两个目录
print("\n" + "="*80)
print("🔍 开始对比分析")
print("="*80)

labels_stats = analyze_txt_directory(labels_dir, "calibration_dataset/valid/labels")
mixed_stats = analyze_txt_directory(mixed_dir, "calibration_dataset/valid/labels_mixed")

# 对比两个目录
if labels_stats is not None and mixed_stats is not None:
    print(f"\n" + "="*80)
    print("📊 两个目录的类别分布对比")
    print("="*80)
    
    total_labels = sum(labels_stats.values())
    total_mixed = sum(mixed_stats.values())
    
    print(f"\n{'类别':<30} {'labels':<20} {'labels_mixed':<20} {'差异':<15}")
    print(f"{'-'*30} {'-'*20} {'-'*20} {'-'*15}")
    
    for cls_id in range(8):
        labels_count = labels_stats.get(cls_id, 0)
        mixed_count = mixed_stats.get(cls_id, 0)
        
        labels_pct = labels_count / total_labels * 100 if total_labels > 0 else 0
        mixed_pct = mixed_count / total_mixed * 100 if total_mixed > 0 else 0
        
        diff = mixed_count - labels_count
        diff_str = f"{diff:+d}" if diff != 0 else "0"
        
        status = "✅" if diff == 0 else "⚠️ "
        class_name = CLASS_NAMES.get(cls_id, f'Unknown-{cls_id}')
        label_str = f"{cls_id}({class_name})"
        
        print(f"{status} {label_str:<28} {labels_count:5d} ({labels_pct:5.1f}%)  {mixed_count:5d} ({mixed_pct:5.1f}%)  {diff_str:>6}")
    
    print(f"\n总计: labels={total_labels}, mixed={total_mixed}, 差异={total_mixed-total_labels:+d}")
    
    # 结论
    print(f"\n" + "="*80)
    print("📋 结论")
    print("="*80)
    
    if labels_stats == mixed_stats:
        print(f"\n✅ 两个目录的类别分布完全一致！")
    else:
        print(f"\n⚠️  两个目录的类别分布不一致")
        
        # 检查是否缺少labels目录的类别
        labels_missing = {k for k in range(8) if labels_stats.get(k, 0) == 0}
        mixed_missing = {k for k in range(8) if mixed_stats.get(k, 0) == 0}
        
        if labels_missing:
            print(f"\n  labels目录缺少的类别:")
            for cls_id in sorted(labels_missing):
                print(f"    - 类别{cls_id}({CLASS_NAMES[cls_id]})")
        
        if mixed_missing:
            print(f"\n  labels_mixed目录缺少的类别:")
            for cls_id in sorted(mixed_missing):
                print(f"    - 类别{cls_id}({CLASS_NAMES[cls_id]})")
        
        # 判断哪个目录更完整
        labels_classes = len([k for k in range(8) if labels_stats.get(k, 0) > 0])
        mixed_classes = len([k for k in range(8) if mixed_stats.get(k, 0) > 0])
        
        print(f"\n  类别完整度:")
        print(f"    labels: {labels_classes}/8 类")
        print(f"    labels_mixed: {mixed_classes}/8 类")
        
        if mixed_classes > labels_classes:
            print(f"\n  ✅ 推荐使用: labels_mixed (类别更完整)")
        elif labels_classes > mixed_classes:
            print(f"\n  ✅ 推荐使用: labels (类别更完整)")
        else:
            print(f"\n  ⚠️  两个目录的类别完整度相同，需进一步检查JSON源文件")

print("="*80)

