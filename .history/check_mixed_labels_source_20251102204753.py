#!/usr/bin/env python3
"""
检查 F:\PPE1\calibration_dataset\valid\labels_mixed 目录
1. .txt 和 .ft 文件的类别是否一致
2. 追踪 .txt 文件的来源
"""

import json
from pathlib import Path
from collections import Counter
import os

print("=" * 80)
print("🔍 检查 labels_mixed 目录")
print("=" * 80)

# 路径配置
mixed_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed')
json_dir = Path(r'F:\PPE1\calibration_dataset\valid')
ref_dir = Path(r'F:\PPE1\valid\labels')  # 旧的参考目录
calibration_labels_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels')  # JSON同级的labels

# 检查mixed目录
if not mixed_dir.exists():
    # 尝试label_mixed
    alt_dir = Path(r'F:\PPE1\calibration_dataset\valid\label_mixed')
    if alt_dir.exists():
        mixed_dir = alt_dir

print(f"\n【目录】")
print(f"  Mixed目录: {mixed_dir}")
print(f"  JSON源:    {json_dir}")
print(f"  参考目录1: {ref_dir}")
print(f"  参考目录2: {calibration_labels_dir}")

# 获取文件列表
txt_files = {f.stem: f for f in mixed_dir.glob('*.txt')}
ft_files = {f.stem: f for f in mixed_dir.glob('*.ft')}

print(f"\n【文件统计】")
print(f"  .txt文件: {len(txt_files)}个")
print(f"  .ft文件:  {len(ft_files)}个")

common_stems = set(txt_files.keys()) & set(ft_files.keys())
only_txt = set(txt_files.keys()) - set(ft_files.keys())
only_ft = set(ft_files.keys()) - set(txt_files.keys())

print(f"  配对文件: {len(common_stems)}个")
if only_txt:
    print(f"  仅.txt:   {len(only_txt)}个")
if only_ft:
    print(f"  仅.ft:    {len(only_ft)}个")

# 对比 .txt 和 .ft 的类别
print(f"\n" + "=" * 80)
print("📊 .txt 与 .ft 类别一致性检查")
print("=" * 80)

consistent_files = []
inconsistent_files = []

for stem in sorted(common_stems)[:100]:  # 先检查前100个
    txt_file = txt_files[stem]
    ft_file = ft_files[stem]
    
    try:
        # 读取.txt的类别
        txt_classes = []
        with open(txt_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    txt_classes.append(int(parts[0]))
        
        # 读取.ft的类别（第一列）
        ft_classes = []
        with open(ft_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:  # .ft文件至少有 cls x y ...
                    ft_classes.append(int(parts[0]))
        
        # 对比
        if txt_classes == ft_classes:
            consistent_files.append(stem)
        else:
            inconsistent_files.append({
                'file': stem,
                'txt_classes': txt_classes,
                'ft_classes': ft_classes
            })
    
    except Exception as e:
        print(f"⚠️  处理失败: {stem} - {e}")

print(f"\n【检查结果（前100个文件）】")
print(f"  类别一致: {len(consistent_files)}个 ({len(consistent_files)/100*100:.1f}%)")
print(f"  类别不一致: {len(inconsistent_files)}个 ({len(inconsistent_files)/100*100:.1f}%)")

# 类别名称映射
CLASS_NAMES = {
    0: 'Hardhat', 1: 'NO-Hardhat', 2: 'Safety Vest', 3: 'NO-Safety Vest',
    4: 'Gloves', 5: 'NO-Gloves', 6: 'Goggles', 7: 'NO-Goggles',
}

# 显示不一致的文件
if inconsistent_files:
    print(f"\n【类别不一致的文件（前10个）】")
    
    for i, item in enumerate(inconsistent_files[:10], 1):
        print(f"\n  [{i}] {item['file']}")
        txt_class_labels = [f"{c}({CLASS_NAMES.get(c, '?')})" for c in item['txt_classes']]
        ft_class_labels = [f"{c}({CLASS_NAMES.get(c, '?')})" for c in item['ft_classes']]
        print(f"    .txt类别: {txt_class_labels}")
        print(f"    .ft类别:  {ft_class_labels}")

# 追踪 .txt 文件的来源
print(f"\n" + "=" * 80)
print("🔍 追踪 .txt 文件来源")
print("=" * 80)

# 方法1：检查文件修改时间
sample_txt = list(txt_files.values())[0]
sample_ft = list(ft_files.values())[0]

txt_mtime = os.path.getmtime(sample_txt)
ft_mtime = os.path.getmtime(sample_ft)

from datetime import datetime
txt_time = datetime.fromtimestamp(txt_mtime)
ft_time = datetime.fromtimestamp(ft_mtime)

print(f"\n【文件时间戳（第一个文件）】")
print(f"  .txt: {txt_time.strftime('%Y-%m-%d %H:%M:%S')}")
print(f"  .ft:  {ft_time.strftime('%Y-%m-%d %H:%M:%S')}")

time_diff = abs(txt_mtime - ft_mtime)
if time_diff < 10:  # 10秒内
    print(f"  ⏱️  时间差: {time_diff:.1f}秒 → 可能是同一脚本生成")
else:
    print(f"  ⏱️  时间差: {time_diff/60:.1f}分钟 → 可能来自不同来源")

# 方法2：对比内容来推断来源
print(f"\n【内容分析】")

# 随机检查几个文件，对比JSON、calibration_labels、ref_dir
sample_stems = list(common_stems)[:5]

json_match_count = 0
ref_match_count = 0
calibration_match_count = 0

for stem in sample_stems:
    txt_file = txt_files[stem]
    
    # 读取mixed的.txt
    with open(txt_file, 'r') as f:
        mixed_content = f.read().strip()
    
    # 检查JSON
    json_file = json_dir / f"{stem}.json"
    if not json_file.exists():
        json_file = json_dir / 'labels' / f"{stem}.json"
    
    if json_file.exists():
        # 从JSON生成的应该有哪些类别
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            json_labels = [shape.get('label', '') for shape in data.get('shapes', [])]
            # 判断是否匹配（这里只是粗略判断）
            json_match_count += 1
        except:
            pass
    
    # 检查ref_dir
    ref_file = ref_dir / f"{stem}.txt"
    if ref_file.exists():
        with open(ref_file, 'r') as f:
            ref_content = f.read().strip()
        if mixed_content == ref_content:
            ref_match_count += 1
    
    # 检查calibration_labels
    calibration_file = calibration_labels_dir / f"{stem}.txt"
    if calibration_file.exists():
        with open(calibration_file, 'r') as f:
            cal_content = f.read().strip()
        if mixed_content == cal_content:
            calibration_match_count += 1

print(f"\n检查了 {len(sample_stems)} 个样本文件：")
print(f"  与 {ref_dir.name} 内容完全一致: {ref_match_count}个")
print(f"  与 {calibration_labels_dir.name} 内容完全一致: {calibration_match_count}个")

# 方法3：检查类别分布对比JSON
print(f"\n" + "=" * 80)
print("📊 类别分布对比（验证来源）")
print("=" * 80)

# 统计mixed .txt的类别分布
mixed_txt_class_dist = Counter()
for stem in common_stems:
    try:
        with open(txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    mixed_txt_class_dist[int(parts[0])] += 1
    except:
        pass

# 统计JSON的标签分布
json_files_list = list(json_dir.glob('*.json'))
if len(json_files_list) == 0:
    json_files_list = list((json_dir / 'labels').glob('*.json'))

json_label_counter = Counter()
CLASS_MAPPING = {
    'Hardhat': 0, 'NO-Hardhat': 1, 'Safety Vest': 2, 'NO-Safety Vest': 3,
    'Gloves': 4, 'NO-Gloves': 5, 'Goggles': 6, 'NO-Goggles': 7,
}

# 只统计有对应mixed文件的JSON
for json_file in json_files_list:
    if json_file.stem not in common_stems:
        continue
    
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for shape in data.get('shapes', []):
            label = shape.get('label', '')
            if label in CLASS_MAPPING:
                json_label_counter[CLASS_MAPPING[label]] += 1
    except:
        pass

# 对比
print(f"\n类别分布对比（Mixed .txt vs JSON源）:")
print(f"  {'类别':<25} {'Mixed .txt':<15} {'JSON源':<15} {'差异':<10}")
print(f"  {'-'*25} {'-'*15} {'-'*15} {'-'*10}")

total_mixed = sum(mixed_txt_class_dist.values())
total_json = sum(json_label_counter.values())

for cls_id in range(8):
    cls_name = CLASS_NAMES.get(cls_id, '?')
    mixed_count = mixed_txt_class_dist.get(cls_id, 0)
    json_count = json_label_counter.get(cls_id, 0)
    
    diff = mixed_count - json_count
    diff_str = f"{diff:+d}" if diff != 0 else "0"
    
    if abs(diff) < json_count * 0.2 if json_count > 0 else diff == 0:  # 20%误差
        status = "✅"
    else:
        status = "⚠️ "
    
    cls_label = f"{cls_id}({cls_name})"
    print(f"  {status} {cls_label:<25} {mixed_count:<15} {json_count:<15} {diff_str:<10}")

print(f"\n  总计: Mixed={total_mixed}, JSON={total_json}, 差异={total_mixed-total_json:+d}")

# 结论
print(f"\n" + "=" * 80)
print("📋 结论")
print("=" * 80)

if len(inconsistent_files) == 0:
    print(f"\n✅ .txt 和 .ft 文件类别完全一致！")
else:
    print(f"\n⚠️  {len(inconsistent_files)}/{len(common_stems)} 个文件的 .txt 和 .ft 类别不一致")

# 判断来源
if ref_match_count > calibration_match_count and ref_match_count > len(sample_stems) * 0.5:
    print(f"\n📂 .txt文件来源：很可能从 {ref_dir} 复制")
    print(f"   ⚠️  这个目录使用了错误的类别映射！")
elif calibration_match_count > len(sample_stems) * 0.5:
    print(f"\n📂 .txt文件来源：很可能从 {calibration_labels_dir} 复制")
elif total_mixed > 0 and total_json > 0 and abs(total_mixed - total_json) < total_json * 0.2:
    print(f"\n📂 .txt文件来源：很可能直接从JSON生成（类别分布匹配）")
    print(f"   ✅ 这是正确的来源！")
else:
    print(f"\n📂 .txt文件来源：无法确定")
    print(f"   建议：运行 process_valid_from_json.py 重新生成")

print("=" * 80)


检查 F:\PPE1\calibration_dataset\valid\labels_mixed 目录
1. .txt 和 .ft 文件的类别是否一致
2. 追踪 .txt 文件的来源
"""

import json
from pathlib import Path
from collections import Counter
import os

print("=" * 80)
print("🔍 检查 labels_mixed 目录")
print("=" * 80)

# 路径配置
mixed_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed')
json_dir = Path(r'F:\PPE1\calibration_dataset\valid')
ref_dir = Path(r'F:\PPE1\valid\labels')  # 旧的参考目录
calibration_labels_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels')  # JSON同级的labels

# 检查mixed目录
if not mixed_dir.exists():
    # 尝试label_mixed
    alt_dir = Path(r'F:\PPE1\calibration_dataset\valid\label_mixed')
    if alt_dir.exists():
        mixed_dir = alt_dir

print(f"\n【目录】")
print(f"  Mixed目录: {mixed_dir}")
print(f"  JSON源:    {json_dir}")
print(f"  参考目录1: {ref_dir}")
print(f"  参考目录2: {calibration_labels_dir}")

# 获取文件列表
txt_files = {f.stem: f for f in mixed_dir.glob('*.txt')}
ft_files = {f.stem: f for f in mixed_dir.glob('*.ft')}

print(f"\n【文件统计】")
print(f"  .txt文件: {len(txt_files)}个")
print(f"  .ft文件:  {len(ft_files)}个")

common_stems = set(txt_files.keys()) & set(ft_files.keys())
only_txt = set(txt_files.keys()) - set(ft_files.keys())
only_ft = set(ft_files.keys()) - set(txt_files.keys())

print(f"  配对文件: {len(common_stems)}个")
if only_txt:
    print(f"  仅.txt:   {len(only_txt)}个")
if only_ft:
    print(f"  仅.ft:    {len(only_ft)}个")

# 对比 .txt 和 .ft 的类别
print(f"\n" + "=" * 80)
print("📊 .txt 与 .ft 类别一致性检查")
print("=" * 80)

consistent_files = []
inconsistent_files = []

for stem in sorted(common_stems)[:100]:  # 先检查前100个
    txt_file = txt_files[stem]
    ft_file = ft_files[stem]
    
    try:
        # 读取.txt的类别
        txt_classes = []
        with open(txt_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    txt_classes.append(int(parts[0]))
        
        # 读取.ft的类别（第一列）
        ft_classes = []
        with open(ft_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:  # .ft文件至少有 cls x y ...
                    ft_classes.append(int(parts[0]))
        
        # 对比
        if txt_classes == ft_classes:
            consistent_files.append(stem)
        else:
            inconsistent_files.append({
                'file': stem,
                'txt_classes': txt_classes,
                'ft_classes': ft_classes
            })
    
    except Exception as e:
        print(f"⚠️  处理失败: {stem} - {e}")

print(f"\n【检查结果（前100个文件）】")
print(f"  类别一致: {len(consistent_files)}个 ({len(consistent_files)/100*100:.1f}%)")
print(f"  类别不一致: {len(inconsistent_files)}个 ({len(inconsistent_files)/100*100:.1f}%)")

# 类别名称映射
CLASS_NAMES = {
    0: 'Hardhat', 1: 'NO-Hardhat', 2: 'Safety Vest', 3: 'NO-Safety Vest',
    4: 'Gloves', 5: 'NO-Gloves', 6: 'Goggles', 7: 'NO-Goggles',
}

# 显示不一致的文件
if inconsistent_files:
    print(f"\n【类别不一致的文件（前10个）】")
    
    for i, item in enumerate(inconsistent_files[:10], 1):
        print(f"\n  [{i}] {item['file']}")
        txt_class_labels = [f"{c}({CLASS_NAMES.get(c, '?')})" for c in item['txt_classes']]
        ft_class_labels = [f"{c}({CLASS_NAMES.get(c, '?')})" for c in item['ft_classes']]
        print(f"    .txt类别: {txt_class_labels}")
        print(f"    .ft类别:  {ft_class_labels}")

# 追踪 .txt 文件的来源
print(f"\n" + "=" * 80)
print("🔍 追踪 .txt 文件来源")
print("=" * 80)

# 方法1：检查文件修改时间
sample_txt = list(txt_files.values())[0]
sample_ft = list(ft_files.values())[0]

txt_mtime = os.path.getmtime(sample_txt)
ft_mtime = os.path.getmtime(sample_ft)

from datetime import datetime
txt_time = datetime.fromtimestamp(txt_mtime)
ft_time = datetime.fromtimestamp(ft_mtime)

print(f"\n【文件时间戳（第一个文件）】")
print(f"  .txt: {txt_time.strftime('%Y-%m-%d %H:%M:%S')}")
print(f"  .ft:  {ft_time.strftime('%Y-%m-%d %H:%M:%S')}")

time_diff = abs(txt_mtime - ft_mtime)
if time_diff < 10:  # 10秒内
    print(f"  ⏱️  时间差: {time_diff:.1f}秒 → 可能是同一脚本生成")
else:
    print(f"  ⏱️  时间差: {time_diff/60:.1f}分钟 → 可能来自不同来源")

# 方法2：对比内容来推断来源
print(f"\n【内容分析】")

# 随机检查几个文件，对比JSON、calibration_labels、ref_dir
sample_stems = list(common_stems)[:5]

json_match_count = 0
ref_match_count = 0
calibration_match_count = 0

for stem in sample_stems:
    txt_file = txt_files[stem]
    
    # 读取mixed的.txt
    with open(txt_file, 'r') as f:
        mixed_content = f.read().strip()
    
    # 检查JSON
    json_file = json_dir / f"{stem}.json"
    if not json_file.exists():
        json_file = json_dir / 'labels' / f"{stem}.json"
    
    if json_file.exists():
        # 从JSON生成的应该有哪些类别
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            json_labels = [shape.get('label', '') for shape in data.get('shapes', [])]
            # 判断是否匹配（这里只是粗略判断）
            json_match_count += 1
        except:
            pass
    
    # 检查ref_dir
    ref_file = ref_dir / f"{stem}.txt"
    if ref_file.exists():
        with open(ref_file, 'r') as f:
            ref_content = f.read().strip()
        if mixed_content == ref_content:
            ref_match_count += 1
    
    # 检查calibration_labels
    calibration_file = calibration_labels_dir / f"{stem}.txt"
    if calibration_file.exists():
        with open(calibration_file, 'r') as f:
            cal_content = f.read().strip()
        if mixed_content == cal_content:
            calibration_match_count += 1

print(f"\n检查了 {len(sample_stems)} 个样本文件：")
print(f"  与 {ref_dir.name} 内容完全一致: {ref_match_count}个")
print(f"  与 {calibration_labels_dir.name} 内容完全一致: {calibration_match_count}个")

# 方法3：检查类别分布对比JSON
print(f"\n" + "=" * 80)
print("📊 类别分布对比（验证来源）")
print("=" * 80)

# 统计mixed .txt的类别分布
mixed_txt_class_dist = Counter()
for stem in common_stems:
    try:
        with open(txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    mixed_txt_class_dist[int(parts[0])] += 1
    except:
        pass

# 统计JSON的标签分布
json_files_list = list(json_dir.glob('*.json'))
if len(json_files_list) == 0:
    json_files_list = list((json_dir / 'labels').glob('*.json'))

json_label_counter = Counter()
CLASS_MAPPING = {
    'Hardhat': 0, 'NO-Hardhat': 1, 'Safety Vest': 2, 'NO-Safety Vest': 3,
    'Gloves': 4, 'NO-Gloves': 5, 'Goggles': 6, 'NO-Goggles': 7,
}

# 只统计有对应mixed文件的JSON
for json_file in json_files_list:
    if json_file.stem not in common_stems:
        continue
    
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for shape in data.get('shapes', []):
            label = shape.get('label', '')
            if label in CLASS_MAPPING:
                json_label_counter[CLASS_MAPPING[label]] += 1
    except:
        pass

# 对比
print(f"\n类别分布对比（Mixed .txt vs JSON源）:")
print(f"  {'类别':<25} {'Mixed .txt':<15} {'JSON源':<15} {'差异':<10}")
print(f"  {'-'*25} {'-'*15} {'-'*15} {'-'*10}")

total_mixed = sum(mixed_txt_class_dist.values())
total_json = sum(json_label_counter.values())

for cls_id in range(8):
    cls_name = CLASS_NAMES.get(cls_id, '?')
    mixed_count = mixed_txt_class_dist.get(cls_id, 0)
    json_count = json_label_counter.get(cls_id, 0)
    
    diff = mixed_count - json_count
    diff_str = f"{diff:+d}" if diff != 0 else "0"
    
    if abs(diff) < json_count * 0.2 if json_count > 0 else diff == 0:  # 20%误差
        status = "✅"
    else:
        status = "⚠️ "
    
    cls_label = f"{cls_id}({cls_name})"
    print(f"  {status} {cls_label:<25} {mixed_count:<15} {json_count:<15} {diff_str:<10}")

print(f"\n  总计: Mixed={total_mixed}, JSON={total_json}, 差异={total_mixed-total_json:+d}")

# 结论
print(f"\n" + "=" * 80)
print("📋 结论")
print("=" * 80)

if len(inconsistent_files) == 0:
    print(f"\n✅ .txt 和 .ft 文件类别完全一致！")
else:
    print(f"\n⚠️  {len(inconsistent_files)}/{len(common_stems)} 个文件的 .txt 和 .ft 类别不一致")

# 判断来源
if ref_match_count > calibration_match_count and ref_match_count > len(sample_stems) * 0.5:
    print(f"\n📂 .txt文件来源：很可能从 {ref_dir} 复制")
    print(f"   ⚠️  这个目录使用了错误的类别映射！")
elif calibration_match_count > len(sample_stems) * 0.5:
    print(f"\n📂 .txt文件来源：很可能从 {calibration_labels_dir} 复制")
elif total_mixed > 0 and total_json > 0 and abs(total_mixed - total_json) < total_json * 0.2:
    print(f"\n📂 .txt文件来源：很可能直接从JSON生成（类别分布匹配）")
    print(f"   ✅ 这是正确的来源！")
else:
    print(f"\n📂 .txt文件来源：无法确定")
    print(f"   建议：运行 process_valid_from_json.py 重新生成")

print("=" * 80)




检查 F:\PPE1\calibration_dataset\valid\labels_mixed 目录
1. .txt 和 .ft 文件的类别是否一致
2. 追踪 .txt 文件的来源
"""

import json
from pathlib import Path
from collections import Counter
import os

print("=" * 80)
print("🔍 检查 labels_mixed 目录")
print("=" * 80)

# 路径配置
mixed_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed')
json_dir = Path(r'F:\PPE1\calibration_dataset\valid')
ref_dir = Path(r'F:\PPE1\valid\labels')  # 旧的参考目录
calibration_labels_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels')  # JSON同级的labels

# 检查mixed目录
if not mixed_dir.exists():
    # 尝试label_mixed
    alt_dir = Path(r'F:\PPE1\calibration_dataset\valid\label_mixed')
    if alt_dir.exists():
        mixed_dir = alt_dir

print(f"\n【目录】")
print(f"  Mixed目录: {mixed_dir}")
print(f"  JSON源:    {json_dir}")
print(f"  参考目录1: {ref_dir}")
print(f"  参考目录2: {calibration_labels_dir}")

# 获取文件列表
txt_files = {f.stem: f for f in mixed_dir.glob('*.txt')}
ft_files = {f.stem: f for f in mixed_dir.glob('*.ft')}

print(f"\n【文件统计】")
print(f"  .txt文件: {len(txt_files)}个")
print(f"  .ft文件:  {len(ft_files)}个")

common_stems = set(txt_files.keys()) & set(ft_files.keys())
only_txt = set(txt_files.keys()) - set(ft_files.keys())
only_ft = set(ft_files.keys()) - set(txt_files.keys())

print(f"  配对文件: {len(common_stems)}个")
if only_txt:
    print(f"  仅.txt:   {len(only_txt)}个")
if only_ft:
    print(f"  仅.ft:    {len(only_ft)}个")

# 对比 .txt 和 .ft 的类别
print(f"\n" + "=" * 80)
print("📊 .txt 与 .ft 类别一致性检查")
print("=" * 80)

consistent_files = []
inconsistent_files = []

for stem in sorted(common_stems)[:100]:  # 先检查前100个
    txt_file = txt_files[stem]
    ft_file = ft_files[stem]
    
    try:
        # 读取.txt的类别
        txt_classes = []
        with open(txt_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    txt_classes.append(int(parts[0]))
        
        # 读取.ft的类别（第一列）
        ft_classes = []
        with open(ft_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:  # .ft文件至少有 cls x y ...
                    ft_classes.append(int(parts[0]))
        
        # 对比
        if txt_classes == ft_classes:
            consistent_files.append(stem)
        else:
            inconsistent_files.append({
                'file': stem,
                'txt_classes': txt_classes,
                'ft_classes': ft_classes
            })
    
    except Exception as e:
        print(f"⚠️  处理失败: {stem} - {e}")

print(f"\n【检查结果（前100个文件）】")
print(f"  类别一致: {len(consistent_files)}个 ({len(consistent_files)/100*100:.1f}%)")
print(f"  类别不一致: {len(inconsistent_files)}个 ({len(inconsistent_files)/100*100:.1f}%)")

# 类别名称映射
CLASS_NAMES = {
    0: 'Hardhat', 1: 'NO-Hardhat', 2: 'Safety Vest', 3: 'NO-Safety Vest',
    4: 'Gloves', 5: 'NO-Gloves', 6: 'Goggles', 7: 'NO-Goggles',
}

# 显示不一致的文件
if inconsistent_files:
    print(f"\n【类别不一致的文件（前10个）】")
    
    for i, item in enumerate(inconsistent_files[:10], 1):
        print(f"\n  [{i}] {item['file']}")
        txt_class_labels = [f"{c}({CLASS_NAMES.get(c, '?')})" for c in item['txt_classes']]
        ft_class_labels = [f"{c}({CLASS_NAMES.get(c, '?')})" for c in item['ft_classes']]
        print(f"    .txt类别: {txt_class_labels}")
        print(f"    .ft类别:  {ft_class_labels}")

# 追踪 .txt 文件的来源
print(f"\n" + "=" * 80)
print("🔍 追踪 .txt 文件来源")
print("=" * 80)

# 方法1：检查文件修改时间
sample_txt = list(txt_files.values())[0]
sample_ft = list(ft_files.values())[0]

txt_mtime = os.path.getmtime(sample_txt)
ft_mtime = os.path.getmtime(sample_ft)

from datetime import datetime
txt_time = datetime.fromtimestamp(txt_mtime)
ft_time = datetime.fromtimestamp(ft_mtime)

print(f"\n【文件时间戳（第一个文件）】")
print(f"  .txt: {txt_time.strftime('%Y-%m-%d %H:%M:%S')}")
print(f"  .ft:  {ft_time.strftime('%Y-%m-%d %H:%M:%S')}")

time_diff = abs(txt_mtime - ft_mtime)
if time_diff < 10:  # 10秒内
    print(f"  ⏱️  时间差: {time_diff:.1f}秒 → 可能是同一脚本生成")
else:
    print(f"  ⏱️  时间差: {time_diff/60:.1f}分钟 → 可能来自不同来源")

# 方法2：对比内容来推断来源
print(f"\n【内容分析】")

# 随机检查几个文件，对比JSON、calibration_labels、ref_dir
sample_stems = list(common_stems)[:5]

json_match_count = 0
ref_match_count = 0
calibration_match_count = 0

for stem in sample_stems:
    txt_file = txt_files[stem]
    
    # 读取mixed的.txt
    with open(txt_file, 'r') as f:
        mixed_content = f.read().strip()
    
    # 检查JSON
    json_file = json_dir / f"{stem}.json"
    if not json_file.exists():
        json_file = json_dir / 'labels' / f"{stem}.json"
    
    if json_file.exists():
        # 从JSON生成的应该有哪些类别
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            json_labels = [shape.get('label', '') for shape in data.get('shapes', [])]
            # 判断是否匹配（这里只是粗略判断）
            json_match_count += 1
        except:
            pass
    
    # 检查ref_dir
    ref_file = ref_dir / f"{stem}.txt"
    if ref_file.exists():
        with open(ref_file, 'r') as f:
            ref_content = f.read().strip()
        if mixed_content == ref_content:
            ref_match_count += 1
    
    # 检查calibration_labels
    calibration_file = calibration_labels_dir / f"{stem}.txt"
    if calibration_file.exists():
        with open(calibration_file, 'r') as f:
            cal_content = f.read().strip()
        if mixed_content == cal_content:
            calibration_match_count += 1

print(f"\n检查了 {len(sample_stems)} 个样本文件：")
print(f"  与 {ref_dir.name} 内容完全一致: {ref_match_count}个")
print(f"  与 {calibration_labels_dir.name} 内容完全一致: {calibration_match_count}个")

# 方法3：检查类别分布对比JSON
print(f"\n" + "=" * 80)
print("📊 类别分布对比（验证来源）")
print("=" * 80)

# 统计mixed .txt的类别分布
mixed_txt_class_dist = Counter()
for stem in common_stems:
    try:
        with open(txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    mixed_txt_class_dist[int(parts[0])] += 1
    except:
        pass

# 统计JSON的标签分布
json_files_list = list(json_dir.glob('*.json'))
if len(json_files_list) == 0:
    json_files_list = list((json_dir / 'labels').glob('*.json'))

json_label_counter = Counter()
CLASS_MAPPING = {
    'Hardhat': 0, 'NO-Hardhat': 1, 'Safety Vest': 2, 'NO-Safety Vest': 3,
    'Gloves': 4, 'NO-Gloves': 5, 'Goggles': 6, 'NO-Goggles': 7,
}

# 只统计有对应mixed文件的JSON
for json_file in json_files_list:
    if json_file.stem not in common_stems:
        continue
    
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for shape in data.get('shapes', []):
            label = shape.get('label', '')
            if label in CLASS_MAPPING:
                json_label_counter[CLASS_MAPPING[label]] += 1
    except:
        pass

# 对比
print(f"\n类别分布对比（Mixed .txt vs JSON源）:")
print(f"  {'类别':<25} {'Mixed .txt':<15} {'JSON源':<15} {'差异':<10}")
print(f"  {'-'*25} {'-'*15} {'-'*15} {'-'*10}")

total_mixed = sum(mixed_txt_class_dist.values())
total_json = sum(json_label_counter.values())

for cls_id in range(8):
    cls_name = CLASS_NAMES.get(cls_id, '?')
    mixed_count = mixed_txt_class_dist.get(cls_id, 0)
    json_count = json_label_counter.get(cls_id, 0)
    
    diff = mixed_count - json_count
    diff_str = f"{diff:+d}" if diff != 0 else "0"
    
    if abs(diff) < json_count * 0.2 if json_count > 0 else diff == 0:  # 20%误差
        status = "✅"
    else:
        status = "⚠️ "
    
    cls_label = f"{cls_id}({cls_name})"
    print(f"  {status} {cls_label:<25} {mixed_count:<15} {json_count:<15} {diff_str:<10}")

print(f"\n  总计: Mixed={total_mixed}, JSON={total_json}, 差异={total_mixed-total_json:+d}")

# 结论
print(f"\n" + "=" * 80)
print("📋 结论")
print("=" * 80)

if len(inconsistent_files) == 0:
    print(f"\n✅ .txt 和 .ft 文件类别完全一致！")
else:
    print(f"\n⚠️  {len(inconsistent_files)}/{len(common_stems)} 个文件的 .txt 和 .ft 类别不一致")

# 判断来源
if ref_match_count > calibration_match_count and ref_match_count > len(sample_stems) * 0.5:
    print(f"\n📂 .txt文件来源：很可能从 {ref_dir} 复制")
    print(f"   ⚠️  这个目录使用了错误的类别映射！")
elif calibration_match_count > len(sample_stems) * 0.5:
    print(f"\n📂 .txt文件来源：很可能从 {calibration_labels_dir} 复制")
elif total_mixed > 0 and total_json > 0 and abs(total_mixed - total_json) < total_json * 0.2:
    print(f"\n📂 .txt文件来源：很可能直接从JSON生成（类别分布匹配）")
    print(f"   ✅ 这是正确的来源！")
else:
    print(f"\n📂 .txt文件来源：无法确定")
    print(f"   建议：运行 process_valid_from_json.py 重新生成")

print("=" * 80)


检查 F:\PPE1\calibration_dataset\valid\labels_mixed 目录
1. .txt 和 .ft 文件的类别是否一致
2. 追踪 .txt 文件的来源
"""

import json
from pathlib import Path
from collections import Counter
import os

print("=" * 80)
print("🔍 检查 labels_mixed 目录")
print("=" * 80)

# 路径配置
mixed_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed')
json_dir = Path(r'F:\PPE1\calibration_dataset\valid')
ref_dir = Path(r'F:\PPE1\valid\labels')  # 旧的参考目录
calibration_labels_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels')  # JSON同级的labels

# 检查mixed目录
if not mixed_dir.exists():
    # 尝试label_mixed
    alt_dir = Path(r'F:\PPE1\calibration_dataset\valid\label_mixed')
    if alt_dir.exists():
        mixed_dir = alt_dir

print(f"\n【目录】")
print(f"  Mixed目录: {mixed_dir}")
print(f"  JSON源:    {json_dir}")
print(f"  参考目录1: {ref_dir}")
print(f"  参考目录2: {calibration_labels_dir}")

# 获取文件列表
txt_files = {f.stem: f for f in mixed_dir.glob('*.txt')}
ft_files = {f.stem: f for f in mixed_dir.glob('*.ft')}

print(f"\n【文件统计】")
print(f"  .txt文件: {len(txt_files)}个")
print(f"  .ft文件:  {len(ft_files)}个")

common_stems = set(txt_files.keys()) & set(ft_files.keys())
only_txt = set(txt_files.keys()) - set(ft_files.keys())
only_ft = set(ft_files.keys()) - set(txt_files.keys())

print(f"  配对文件: {len(common_stems)}个")
if only_txt:
    print(f"  仅.txt:   {len(only_txt)}个")
if only_ft:
    print(f"  仅.ft:    {len(only_ft)}个")

# 对比 .txt 和 .ft 的类别
print(f"\n" + "=" * 80)
print("📊 .txt 与 .ft 类别一致性检查")
print("=" * 80)

consistent_files = []
inconsistent_files = []

for stem in sorted(common_stems)[:100]:  # 先检查前100个
    txt_file = txt_files[stem]
    ft_file = ft_files[stem]
    
    try:
        # 读取.txt的类别
        txt_classes = []
        with open(txt_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    txt_classes.append(int(parts[0]))
        
        # 读取.ft的类别（第一列）
        ft_classes = []
        with open(ft_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:  # .ft文件至少有 cls x y ...
                    ft_classes.append(int(parts[0]))
        
        # 对比
        if txt_classes == ft_classes:
            consistent_files.append(stem)
        else:
            inconsistent_files.append({
                'file': stem,
                'txt_classes': txt_classes,
                'ft_classes': ft_classes
            })
    
    except Exception as e:
        print(f"⚠️  处理失败: {stem} - {e}")

print(f"\n【检查结果（前100个文件）】")
print(f"  类别一致: {len(consistent_files)}个 ({len(consistent_files)/100*100:.1f}%)")
print(f"  类别不一致: {len(inconsistent_files)}个 ({len(inconsistent_files)/100*100:.1f}%)")

# 类别名称映射
CLASS_NAMES = {
    0: 'Hardhat', 1: 'NO-Hardhat', 2: 'Safety Vest', 3: 'NO-Safety Vest',
    4: 'Gloves', 5: 'NO-Gloves', 6: 'Goggles', 7: 'NO-Goggles',
}

# 显示不一致的文件
if inconsistent_files:
    print(f"\n【类别不一致的文件（前10个）】")
    
    for i, item in enumerate(inconsistent_files[:10], 1):
        print(f"\n  [{i}] {item['file']}")
        txt_class_labels = [f"{c}({CLASS_NAMES.get(c, '?')})" for c in item['txt_classes']]
        ft_class_labels = [f"{c}({CLASS_NAMES.get(c, '?')})" for c in item['ft_classes']]
        print(f"    .txt类别: {txt_class_labels}")
        print(f"    .ft类别:  {ft_class_labels}")

# 追踪 .txt 文件的来源
print(f"\n" + "=" * 80)
print("🔍 追踪 .txt 文件来源")
print("=" * 80)

# 方法1：检查文件修改时间
sample_txt = list(txt_files.values())[0]
sample_ft = list(ft_files.values())[0]

txt_mtime = os.path.getmtime(sample_txt)
ft_mtime = os.path.getmtime(sample_ft)

from datetime import datetime
txt_time = datetime.fromtimestamp(txt_mtime)
ft_time = datetime.fromtimestamp(ft_mtime)

print(f"\n【文件时间戳（第一个文件）】")
print(f"  .txt: {txt_time.strftime('%Y-%m-%d %H:%M:%S')}")
print(f"  .ft:  {ft_time.strftime('%Y-%m-%d %H:%M:%S')}")

time_diff = abs(txt_mtime - ft_mtime)
if time_diff < 10:  # 10秒内
    print(f"  ⏱️  时间差: {time_diff:.1f}秒 → 可能是同一脚本生成")
else:
    print(f"  ⏱️  时间差: {time_diff/60:.1f}分钟 → 可能来自不同来源")

# 方法2：对比内容来推断来源
print(f"\n【内容分析】")

# 随机检查几个文件，对比JSON、calibration_labels、ref_dir
sample_stems = list(common_stems)[:5]

json_match_count = 0
ref_match_count = 0
calibration_match_count = 0

for stem in sample_stems:
    txt_file = txt_files[stem]
    
    # 读取mixed的.txt
    with open(txt_file, 'r') as f:
        mixed_content = f.read().strip()
    
    # 检查JSON
    json_file = json_dir / f"{stem}.json"
    if not json_file.exists():
        json_file = json_dir / 'labels' / f"{stem}.json"
    
    if json_file.exists():
        # 从JSON生成的应该有哪些类别
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            json_labels = [shape.get('label', '') for shape in data.get('shapes', [])]
            # 判断是否匹配（这里只是粗略判断）
            json_match_count += 1
        except:
            pass
    
    # 检查ref_dir
    ref_file = ref_dir / f"{stem}.txt"
    if ref_file.exists():
        with open(ref_file, 'r') as f:
            ref_content = f.read().strip()
        if mixed_content == ref_content:
            ref_match_count += 1
    
    # 检查calibration_labels
    calibration_file = calibration_labels_dir / f"{stem}.txt"
    if calibration_file.exists():
        with open(calibration_file, 'r') as f:
            cal_content = f.read().strip()
        if mixed_content == cal_content:
            calibration_match_count += 1

print(f"\n检查了 {len(sample_stems)} 个样本文件：")
print(f"  与 {ref_dir.name} 内容完全一致: {ref_match_count}个")
print(f"  与 {calibration_labels_dir.name} 内容完全一致: {calibration_match_count}个")

# 方法3：检查类别分布对比JSON
print(f"\n" + "=" * 80)
print("📊 类别分布对比（验证来源）")
print("=" * 80)

# 统计mixed .txt的类别分布
mixed_txt_class_dist = Counter()
for stem in common_stems:
    try:
        with open(txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    mixed_txt_class_dist[int(parts[0])] += 1
    except:
        pass

# 统计JSON的标签分布
json_files_list = list(json_dir.glob('*.json'))
if len(json_files_list) == 0:
    json_files_list = list((json_dir / 'labels').glob('*.json'))

json_label_counter = Counter()
CLASS_MAPPING = {
    'Hardhat': 0, 'NO-Hardhat': 1, 'Safety Vest': 2, 'NO-Safety Vest': 3,
    'Gloves': 4, 'NO-Gloves': 5, 'Goggles': 6, 'NO-Goggles': 7,
}

# 只统计有对应mixed文件的JSON
for json_file in json_files_list:
    if json_file.stem not in common_stems:
        continue
    
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for shape in data.get('shapes', []):
            label = shape.get('label', '')
            if label in CLASS_MAPPING:
                json_label_counter[CLASS_MAPPING[label]] += 1
    except:
        pass

# 对比
print(f"\n类别分布对比（Mixed .txt vs JSON源）:")
print(f"  {'类别':<25} {'Mixed .txt':<15} {'JSON源':<15} {'差异':<10}")
print(f"  {'-'*25} {'-'*15} {'-'*15} {'-'*10}")

total_mixed = sum(mixed_txt_class_dist.values())
total_json = sum(json_label_counter.values())

for cls_id in range(8):
    cls_name = CLASS_NAMES.get(cls_id, '?')
    mixed_count = mixed_txt_class_dist.get(cls_id, 0)
    json_count = json_label_counter.get(cls_id, 0)
    
    diff = mixed_count - json_count
    diff_str = f"{diff:+d}" if diff != 0 else "0"
    
    if abs(diff) < json_count * 0.2 if json_count > 0 else diff == 0:  # 20%误差
        status = "✅"
    else:
        status = "⚠️ "
    
    cls_label = f"{cls_id}({cls_name})"
    print(f"  {status} {cls_label:<25} {mixed_count:<15} {json_count:<15} {diff_str:<10}")

print(f"\n  总计: Mixed={total_mixed}, JSON={total_json}, 差异={total_mixed-total_json:+d}")

# 结论
print(f"\n" + "=" * 80)
print("📋 结论")
print("=" * 80)

if len(inconsistent_files) == 0:
    print(f"\n✅ .txt 和 .ft 文件类别完全一致！")
else:
    print(f"\n⚠️  {len(inconsistent_files)}/{len(common_stems)} 个文件的 .txt 和 .ft 类别不一致")

# 判断来源
if ref_match_count > calibration_match_count and ref_match_count > len(sample_stems) * 0.5:
    print(f"\n📂 .txt文件来源：很可能从 {ref_dir} 复制")
    print(f"   ⚠️  这个目录使用了错误的类别映射！")
elif calibration_match_count > len(sample_stems) * 0.5:
    print(f"\n📂 .txt文件来源：很可能从 {calibration_labels_dir} 复制")
elif total_mixed > 0 and total_json > 0 and abs(total_mixed - total_json) < total_json * 0.2:
    print(f"\n📂 .txt文件来源：很可能直接从JSON生成（类别分布匹配）")
    print(f"   ✅ 这是正确的来源！")
else:
    print(f"\n📂 .txt文件来源：无法确定")
    print(f"   建议：运行 process_valid_from_json.py 重新生成")

print("=" * 80)




检查 F:\PPE1\calibration_dataset\valid\labels_mixed 目录
1. .txt 和 .ft 文件的类别是否一致
2. 追踪 .txt 文件的来源
"""

import json
from pathlib import Path
from collections import Counter
import os

print("=" * 80)
print("🔍 检查 labels_mixed 目录")
print("=" * 80)

# 路径配置
mixed_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed')
json_dir = Path(r'F:\PPE1\calibration_dataset\valid')
ref_dir = Path(r'F:\PPE1\valid\labels')  # 旧的参考目录
calibration_labels_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels')  # JSON同级的labels

# 检查mixed目录
if not mixed_dir.exists():
    # 尝试label_mixed
    alt_dir = Path(r'F:\PPE1\calibration_dataset\valid\label_mixed')
    if alt_dir.exists():
        mixed_dir = alt_dir

print(f"\n【目录】")
print(f"  Mixed目录: {mixed_dir}")
print(f"  JSON源:    {json_dir}")
print(f"  参考目录1: {ref_dir}")
print(f"  参考目录2: {calibration_labels_dir}")

# 获取文件列表
txt_files = {f.stem: f for f in mixed_dir.glob('*.txt')}
ft_files = {f.stem: f for f in mixed_dir.glob('*.ft')}

print(f"\n【文件统计】")
print(f"  .txt文件: {len(txt_files)}个")
print(f"  .ft文件:  {len(ft_files)}个")

common_stems = set(txt_files.keys()) & set(ft_files.keys())
only_txt = set(txt_files.keys()) - set(ft_files.keys())
only_ft = set(ft_files.keys()) - set(txt_files.keys())

print(f"  配对文件: {len(common_stems)}个")
if only_txt:
    print(f"  仅.txt:   {len(only_txt)}个")
if only_ft:
    print(f"  仅.ft:    {len(only_ft)}个")

# 对比 .txt 和 .ft 的类别
print(f"\n" + "=" * 80)
print("📊 .txt 与 .ft 类别一致性检查")
print("=" * 80)

consistent_files = []
inconsistent_files = []

for stem in sorted(common_stems)[:100]:  # 先检查前100个
    txt_file = txt_files[stem]
    ft_file = ft_files[stem]
    
    try:
        # 读取.txt的类别
        txt_classes = []
        with open(txt_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    txt_classes.append(int(parts[0]))
        
        # 读取.ft的类别（第一列）
        ft_classes = []
        with open(ft_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:  # .ft文件至少有 cls x y ...
                    ft_classes.append(int(parts[0]))
        
        # 对比
        if txt_classes == ft_classes:
            consistent_files.append(stem)
        else:
            inconsistent_files.append({
                'file': stem,
                'txt_classes': txt_classes,
                'ft_classes': ft_classes
            })
    
    except Exception as e:
        print(f"⚠️  处理失败: {stem} - {e}")

print(f"\n【检查结果（前100个文件）】")
print(f"  类别一致: {len(consistent_files)}个 ({len(consistent_files)/100*100:.1f}%)")
print(f"  类别不一致: {len(inconsistent_files)}个 ({len(inconsistent_files)/100*100:.1f}%)")

# 类别名称映射
CLASS_NAMES = {
    0: 'Hardhat', 1: 'NO-Hardhat', 2: 'Safety Vest', 3: 'NO-Safety Vest',
    4: 'Gloves', 5: 'NO-Gloves', 6: 'Goggles', 7: 'NO-Goggles',
}

# 显示不一致的文件
if inconsistent_files:
    print(f"\n【类别不一致的文件（前10个）】")
    
    for i, item in enumerate(inconsistent_files[:10], 1):
        print(f"\n  [{i}] {item['file']}")
        txt_class_labels = [f"{c}({CLASS_NAMES.get(c, '?')})" for c in item['txt_classes']]
        ft_class_labels = [f"{c}({CLASS_NAMES.get(c, '?')})" for c in item['ft_classes']]
        print(f"    .txt类别: {txt_class_labels}")
        print(f"    .ft类别:  {ft_class_labels}")

# 追踪 .txt 文件的来源
print(f"\n" + "=" * 80)
print("🔍 追踪 .txt 文件来源")
print("=" * 80)

# 方法1：检查文件修改时间
sample_txt = list(txt_files.values())[0]
sample_ft = list(ft_files.values())[0]

txt_mtime = os.path.getmtime(sample_txt)
ft_mtime = os.path.getmtime(sample_ft)

from datetime import datetime
txt_time = datetime.fromtimestamp(txt_mtime)
ft_time = datetime.fromtimestamp(ft_mtime)

print(f"\n【文件时间戳（第一个文件）】")
print(f"  .txt: {txt_time.strftime('%Y-%m-%d %H:%M:%S')}")
print(f"  .ft:  {ft_time.strftime('%Y-%m-%d %H:%M:%S')}")

time_diff = abs(txt_mtime - ft_mtime)
if time_diff < 10:  # 10秒内
    print(f"  ⏱️  时间差: {time_diff:.1f}秒 → 可能是同一脚本生成")
else:
    print(f"  ⏱️  时间差: {time_diff/60:.1f}分钟 → 可能来自不同来源")

# 方法2：对比内容来推断来源
print(f"\n【内容分析】")

# 随机检查几个文件，对比JSON、calibration_labels、ref_dir
sample_stems = list(common_stems)[:5]

json_match_count = 0
ref_match_count = 0
calibration_match_count = 0

for stem in sample_stems:
    txt_file = txt_files[stem]
    
    # 读取mixed的.txt
    with open(txt_file, 'r') as f:
        mixed_content = f.read().strip()
    
    # 检查JSON
    json_file = json_dir / f"{stem}.json"
    if not json_file.exists():
        json_file = json_dir / 'labels' / f"{stem}.json"
    
    if json_file.exists():
        # 从JSON生成的应该有哪些类别
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            json_labels = [shape.get('label', '') for shape in data.get('shapes', [])]
            # 判断是否匹配（这里只是粗略判断）
            json_match_count += 1
        except:
            pass
    
    # 检查ref_dir
    ref_file = ref_dir / f"{stem}.txt"
    if ref_file.exists():
        with open(ref_file, 'r') as f:
            ref_content = f.read().strip()
        if mixed_content == ref_content:
            ref_match_count += 1
    
    # 检查calibration_labels
    calibration_file = calibration_labels_dir / f"{stem}.txt"
    if calibration_file.exists():
        with open(calibration_file, 'r') as f:
            cal_content = f.read().strip()
        if mixed_content == cal_content:
            calibration_match_count += 1

print(f"\n检查了 {len(sample_stems)} 个样本文件：")
print(f"  与 {ref_dir.name} 内容完全一致: {ref_match_count}个")
print(f"  与 {calibration_labels_dir.name} 内容完全一致: {calibration_match_count}个")

# 方法3：检查类别分布对比JSON
print(f"\n" + "=" * 80)
print("📊 类别分布对比（验证来源）")
print("=" * 80)

# 统计mixed .txt的类别分布
mixed_txt_class_dist = Counter()
for stem in common_stems:
    try:
        with open(txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    mixed_txt_class_dist[int(parts[0])] += 1
    except:
        pass

# 统计JSON的标签分布
json_files_list = list(json_dir.glob('*.json'))
if len(json_files_list) == 0:
    json_files_list = list((json_dir / 'labels').glob('*.json'))

json_label_counter = Counter()
CLASS_MAPPING = {
    'Hardhat': 0, 'NO-Hardhat': 1, 'Safety Vest': 2, 'NO-Safety Vest': 3,
    'Gloves': 4, 'NO-Gloves': 5, 'Goggles': 6, 'NO-Goggles': 7,
}

# 只统计有对应mixed文件的JSON
for json_file in json_files_list:
    if json_file.stem not in common_stems:
        continue
    
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for shape in data.get('shapes', []):
            label = shape.get('label', '')
            if label in CLASS_MAPPING:
                json_label_counter[CLASS_MAPPING[label]] += 1
    except:
        pass

# 对比
print(f"\n类别分布对比（Mixed .txt vs JSON源）:")
print(f"  {'类别':<25} {'Mixed .txt':<15} {'JSON源':<15} {'差异':<10}")
print(f"  {'-'*25} {'-'*15} {'-'*15} {'-'*10}")

total_mixed = sum(mixed_txt_class_dist.values())
total_json = sum(json_label_counter.values())

for cls_id in range(8):
    cls_name = CLASS_NAMES.get(cls_id, '?')
    mixed_count = mixed_txt_class_dist.get(cls_id, 0)
    json_count = json_label_counter.get(cls_id, 0)
    
    diff = mixed_count - json_count
    diff_str = f"{diff:+d}" if diff != 0 else "0"
    
    if abs(diff) < json_count * 0.2 if json_count > 0 else diff == 0:  # 20%误差
        status = "✅"
    else:
        status = "⚠️ "
    
    cls_label = f"{cls_id}({cls_name})"
    print(f"  {status} {cls_label:<25} {mixed_count:<15} {json_count:<15} {diff_str:<10}")

print(f"\n  总计: Mixed={total_mixed}, JSON={total_json}, 差异={total_mixed-total_json:+d}")

# 结论
print(f"\n" + "=" * 80)
print("📋 结论")
print("=" * 80)

if len(inconsistent_files) == 0:
    print(f"\n✅ .txt 和 .ft 文件类别完全一致！")
else:
    print(f"\n⚠️  {len(inconsistent_files)}/{len(common_stems)} 个文件的 .txt 和 .ft 类别不一致")

# 判断来源
if ref_match_count > calibration_match_count and ref_match_count > len(sample_stems) * 0.5:
    print(f"\n📂 .txt文件来源：很可能从 {ref_dir} 复制")
    print(f"   ⚠️  这个目录使用了错误的类别映射！")
elif calibration_match_count > len(sample_stems) * 0.5:
    print(f"\n📂 .txt文件来源：很可能从 {calibration_labels_dir} 复制")
elif total_mixed > 0 and total_json > 0 and abs(total_mixed - total_json) < total_json * 0.2:
    print(f"\n📂 .txt文件来源：很可能直接从JSON生成（类别分布匹配）")
    print(f"   ✅ 这是正确的来源！")
else:
    print(f"\n📂 .txt文件来源：无法确定")
    print(f"   建议：运行 process_valid_from_json.py 重新生成")

print("=" * 80)


检查 F:\PPE1\calibration_dataset\valid\labels_mixed 目录
1. .txt 和 .ft 文件的类别是否一致
2. 追踪 .txt 文件的来源
"""

import json
from pathlib import Path
from collections import Counter
import os

print("=" * 80)
print("🔍 检查 labels_mixed 目录")
print("=" * 80)

# 路径配置
mixed_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed')
json_dir = Path(r'F:\PPE1\calibration_dataset\valid')
ref_dir = Path(r'F:\PPE1\valid\labels')  # 旧的参考目录
calibration_labels_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels')  # JSON同级的labels

# 检查mixed目录
if not mixed_dir.exists():
    # 尝试label_mixed
    alt_dir = Path(r'F:\PPE1\calibration_dataset\valid\label_mixed')
    if alt_dir.exists():
        mixed_dir = alt_dir

print(f"\n【目录】")
print(f"  Mixed目录: {mixed_dir}")
print(f"  JSON源:    {json_dir}")
print(f"  参考目录1: {ref_dir}")
print(f"  参考目录2: {calibration_labels_dir}")

# 获取文件列表
txt_files = {f.stem: f for f in mixed_dir.glob('*.txt')}
ft_files = {f.stem: f for f in mixed_dir.glob('*.ft')}

print(f"\n【文件统计】")
print(f"  .txt文件: {len(txt_files)}个")
print(f"  .ft文件:  {len(ft_files)}个")

common_stems = set(txt_files.keys()) & set(ft_files.keys())
only_txt = set(txt_files.keys()) - set(ft_files.keys())
only_ft = set(ft_files.keys()) - set(txt_files.keys())

print(f"  配对文件: {len(common_stems)}个")
if only_txt:
    print(f"  仅.txt:   {len(only_txt)}个")
if only_ft:
    print(f"  仅.ft:    {len(only_ft)}个")

# 对比 .txt 和 .ft 的类别
print(f"\n" + "=" * 80)
print("📊 .txt 与 .ft 类别一致性检查")
print("=" * 80)

consistent_files = []
inconsistent_files = []

for stem in sorted(common_stems)[:100]:  # 先检查前100个
    txt_file = txt_files[stem]
    ft_file = ft_files[stem]
    
    try:
        # 读取.txt的类别
        txt_classes = []
        with open(txt_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    txt_classes.append(int(parts[0]))
        
        # 读取.ft的类别（第一列）
        ft_classes = []
        with open(ft_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:  # .ft文件至少有 cls x y ...
                    ft_classes.append(int(parts[0]))
        
        # 对比
        if txt_classes == ft_classes:
            consistent_files.append(stem)
        else:
            inconsistent_files.append({
                'file': stem,
                'txt_classes': txt_classes,
                'ft_classes': ft_classes
            })
    
    except Exception as e:
        print(f"⚠️  处理失败: {stem} - {e}")

print(f"\n【检查结果（前100个文件）】")
print(f"  类别一致: {len(consistent_files)}个 ({len(consistent_files)/100*100:.1f}%)")
print(f"  类别不一致: {len(inconsistent_files)}个 ({len(inconsistent_files)/100*100:.1f}%)")

# 类别名称映射
CLASS_NAMES = {
    0: 'Hardhat', 1: 'NO-Hardhat', 2: 'Safety Vest', 3: 'NO-Safety Vest',
    4: 'Gloves', 5: 'NO-Gloves', 6: 'Goggles', 7: 'NO-Goggles',
}

# 显示不一致的文件
if inconsistent_files:
    print(f"\n【类别不一致的文件（前10个）】")
    
    for i, item in enumerate(inconsistent_files[:10], 1):
        print(f"\n  [{i}] {item['file']}")
        txt_class_labels = [f"{c}({CLASS_NAMES.get(c, '?')})" for c in item['txt_classes']]
        ft_class_labels = [f"{c}({CLASS_NAMES.get(c, '?')})" for c in item['ft_classes']]
        print(f"    .txt类别: {txt_class_labels}")
        print(f"    .ft类别:  {ft_class_labels}")

# 追踪 .txt 文件的来源
print(f"\n" + "=" * 80)
print("🔍 追踪 .txt 文件来源")
print("=" * 80)

# 方法1：检查文件修改时间
sample_txt = list(txt_files.values())[0]
sample_ft = list(ft_files.values())[0]

txt_mtime = os.path.getmtime(sample_txt)
ft_mtime = os.path.getmtime(sample_ft)

from datetime import datetime
txt_time = datetime.fromtimestamp(txt_mtime)
ft_time = datetime.fromtimestamp(ft_mtime)

print(f"\n【文件时间戳（第一个文件）】")
print(f"  .txt: {txt_time.strftime('%Y-%m-%d %H:%M:%S')}")
print(f"  .ft:  {ft_time.strftime('%Y-%m-%d %H:%M:%S')}")

time_diff = abs(txt_mtime - ft_mtime)
if time_diff < 10:  # 10秒内
    print(f"  ⏱️  时间差: {time_diff:.1f}秒 → 可能是同一脚本生成")
else:
    print(f"  ⏱️  时间差: {time_diff/60:.1f}分钟 → 可能来自不同来源")

# 方法2：对比内容来推断来源
print(f"\n【内容分析】")

# 随机检查几个文件，对比JSON、calibration_labels、ref_dir
sample_stems = list(common_stems)[:5]

json_match_count = 0
ref_match_count = 0
calibration_match_count = 0

for stem in sample_stems:
    txt_file = txt_files[stem]
    
    # 读取mixed的.txt
    with open(txt_file, 'r') as f:
        mixed_content = f.read().strip()
    
    # 检查JSON
    json_file = json_dir / f"{stem}.json"
    if not json_file.exists():
        json_file = json_dir / 'labels' / f"{stem}.json"
    
    if json_file.exists():
        # 从JSON生成的应该有哪些类别
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            json_labels = [shape.get('label', '') for shape in data.get('shapes', [])]
            # 判断是否匹配（这里只是粗略判断）
            json_match_count += 1
        except:
            pass
    
    # 检查ref_dir
    ref_file = ref_dir / f"{stem}.txt"
    if ref_file.exists():
        with open(ref_file, 'r') as f:
            ref_content = f.read().strip()
        if mixed_content == ref_content:
            ref_match_count += 1
    
    # 检查calibration_labels
    calibration_file = calibration_labels_dir / f"{stem}.txt"
    if calibration_file.exists():
        with open(calibration_file, 'r') as f:
            cal_content = f.read().strip()
        if mixed_content == cal_content:
            calibration_match_count += 1

print(f"\n检查了 {len(sample_stems)} 个样本文件：")
print(f"  与 {ref_dir.name} 内容完全一致: {ref_match_count}个")
print(f"  与 {calibration_labels_dir.name} 内容完全一致: {calibration_match_count}个")

# 方法3：检查类别分布对比JSON
print(f"\n" + "=" * 80)
print("📊 类别分布对比（验证来源）")
print("=" * 80)

# 统计mixed .txt的类别分布
mixed_txt_class_dist = Counter()
for stem in common_stems:
    try:
        with open(txt_files[stem], 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    mixed_txt_class_dist[int(parts[0])] += 1
    except:
        pass

# 统计JSON的标签分布
json_files_list = list(json_dir.glob('*.json'))
if len(json_files_list) == 0:
    json_files_list = list((json_dir / 'labels').glob('*.json'))

json_label_counter = Counter()
CLASS_MAPPING = {
    'Hardhat': 0, 'NO-Hardhat': 1, 'Safety Vest': 2, 'NO-Safety Vest': 3,
    'Gloves': 4, 'NO-Gloves': 5, 'Goggles': 6, 'NO-Goggles': 7,
}

# 只统计有对应mixed文件的JSON
for json_file in json_files_list:
    if json_file.stem not in common_stems:
        continue
    
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for shape in data.get('shapes', []):
            label = shape.get('label', '')
            if label in CLASS_MAPPING:
                json_label_counter[CLASS_MAPPING[label]] += 1
    except:
        pass

# 对比
print(f"\n类别分布对比（Mixed .txt vs JSON源）:")
print(f"  {'类别':<25} {'Mixed .txt':<15} {'JSON源':<15} {'差异':<10}")
print(f"  {'-'*25} {'-'*15} {'-'*15} {'-'*10}")

total_mixed = sum(mixed_txt_class_dist.values())
total_json = sum(json_label_counter.values())

for cls_id in range(8):
    cls_name = CLASS_NAMES.get(cls_id, '?')
    mixed_count = mixed_txt_class_dist.get(cls_id, 0)
    json_count = json_label_counter.get(cls_id, 0)
    
    diff = mixed_count - json_count
    diff_str = f"{diff:+d}" if diff != 0 else "0"
    
    if abs(diff) < json_count * 0.2 if json_count > 0 else diff == 0:  # 20%误差
        status = "✅"
    else:
        status = "⚠️ "
    
    cls_label = f"{cls_id}({cls_name})"
    print(f"  {status} {cls_label:<25} {mixed_count:<15} {json_count:<15} {diff_str:<10}")

print(f"\n  总计: Mixed={total_mixed}, JSON={total_json}, 差异={total_mixed-total_json:+d}")

# 结论
print(f"\n" + "=" * 80)
print("📋 结论")
print("=" * 80)

if len(inconsistent_files) == 0:
    print(f"\n✅ .txt 和 .ft 文件类别完全一致！")
else:
    print(f"\n⚠️  {len(inconsistent_files)}/{len(common_stems)} 个文件的 .txt 和 .ft 类别不一致")

# 判断来源
if ref_match_count > calibration_match_count and ref_match_count > len(sample_stems) * 0.5:
    print(f"\n📂 .txt文件来源：很可能从 {ref_dir} 复制")
    print(f"   ⚠️  这个目录使用了错误的类别映射！")
elif calibration_match_count > len(sample_stems) * 0.5:
    print(f"\n📂 .txt文件来源：很可能从 {calibration_labels_dir} 复制")
elif total_mixed > 0 and total_json > 0 and abs(total_mixed - total_json) < total_json * 0.2:
    print(f"\n📂 .txt文件来源：很可能直接从JSON生成（类别分布匹配）")
    print(f"   ✅ 这是正确的来源！")
else:
    print(f"\n📂 .txt文件来源：无法确定")
    print(f"   建议：运行 process_valid_from_json.py 重新生成")

print("=" * 80)



