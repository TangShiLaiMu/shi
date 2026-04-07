#!/usr/bin/env python3
"""
检查F:\PPE1\calibration_dataset\valid\labels_mixed数据集状态
"""

from pathlib import Path
from collections import defaultdict

print("=" * 80)
print("🔍 检查VALID/labels_mixed数据集")
print("=" * 80)

# 检查两个可能的路径（label_mixed 和 labels_mixed）
possible_paths = [
    Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed'),
    Path(r'F:\PPE1\calibration_dataset\valid\label_mixed'),
]

target_dir = None
for path in possible_paths:
    if path.exists():
        target_dir = path
        break

if target_dir is None:
    print("\n❌ 目录不存在！")
    print("检查过的路径:")
    for path in possible_paths:
        print(f"  - {path}")
    print("\n建议:")
    print("  运行 python process_valid_from_json.py 生成数据")
    exit(1)

print(f"\n✅ 找到目录: {target_dir}")

# 统计文件数量
json_files = list(target_dir.glob('*.json'))
txt_files = list(target_dir.glob('*.txt'))
ft_files = list(target_dir.glob('*.ft'))

print(f"\n" + "=" * 80)
print("📊 文件数量统计")
print("=" * 80)
print(f"  .json文件: {len(json_files)}个")
print(f"  .txt文件:  {len(txt_files)}个")
print(f"  .ft文件:   {len(ft_files)}个")

# 检查文件名一致性
if txt_files and ft_files:
    txt_stems = {f.stem for f in txt_files}
    ft_stems = {f.stem for f in ft_files}
    
    only_txt = txt_stems - ft_stems
    only_ft = ft_stems - txt_stems
    common = txt_stems & ft_stems
    
    print(f"\n【文件名一致性】")
    print(f"  共同文件: {len(common)}个")
    print(f"  仅有.txt: {len(only_txt)}个")
    print(f"  仅有.ft:  {len(only_ft)}个")
    
    if only_txt:
        print(f"\n  前10个仅有.txt的文件:")
        for stem in list(only_txt)[:10]:
            print(f"    - {stem}")
    
    if only_ft:
        print(f"\n  前10个仅有.ft的文件:")
        for stem in list(only_ft)[:10]:
            print(f"    - {stem}")

# 统计.txt类别分布
print(f"\n" + "=" * 80)
print("📊 .txt类别分布")
print("=" * 80)

txt_class_dist = defaultdict(int)
txt_bbox_counts = []  # 每个文件的bbox数量

for txt_file in txt_files:
    try:
        with open(txt_file, 'r') as f:
            lines = [l.strip() for l in f if l.strip()]
        
        file_bbox_count = 0
        for line in lines:
            parts = line.split()
            if len(parts) >= 5:
                cls_id = int(parts[0])
                txt_class_dist[cls_id] += 1
                file_bbox_count += 1
        
        txt_bbox_counts.append(file_bbox_count)
    except Exception as e:
        print(f"⚠️  读取失败: {txt_file.name} - {e}")

total_txt = sum(txt_class_dist.values())

print(f"\n总bbox数: {total_txt}")
print(f"平均bbox/文件: {total_txt/len(txt_files):.2f}" if txt_files else "N/A")

print(f"\n类别分布:")
for cls_id in range(8):
    count = txt_class_dist.get(cls_id, 0)
    percentage = count / total_txt * 100 if total_txt > 0 else 0
    status = "✅" if count > 0 else "❌"
    print(f"  {status} 类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")

unique_classes = len([c for c in range(8) if txt_class_dist.get(c, 0) > 0])
print(f"\n类别完整性: {unique_classes}/8")

if unique_classes < 8:
    missing_classes = [c for c in range(8) if txt_class_dist.get(c, 0) == 0]
    print(f"缺失类别: {missing_classes}")

# 统计.ft类别分布
if ft_files:
    print(f"\n" + "=" * 80)
    print("📊 .ft类别分布")
    print("=" * 80)
    
    ft_class_dist = defaultdict(int)
    ft_bbox_counts = []
    
    for ft_file in ft_files:
        try:
            with open(ft_file, 'r') as f:
                lines = [l.strip() for l in f if l.strip()]
            
            file_bbox_count = 0
            for line in lines:
                parts = line.split()
                if len(parts) >= 3:  # 至少有 cls_id + a0 + c0
                    cls_id = int(parts[0])
                    ft_class_dist[cls_id] += 1
                    file_bbox_count += 1
                    
                    # 检查Fourier系数维度
                    if file_bbox_count == 1:  # 只检查第一个
                        ft_dim = len(parts) - 1  # 减去cls_id
                        if ft_dim != 18:
                            print(f"⚠️  {ft_file.name}: Fourier系数维度={ft_dim} (应该是18)")
            
            ft_bbox_counts.append(file_bbox_count)
        except Exception as e:
            print(f"⚠️  读取失败: {ft_file.name} - {e}")
    
    total_ft = sum(ft_class_dist.values())
    
    print(f"\n总bbox数: {total_ft}")
    print(f"平均bbox/文件: {total_ft/len(ft_files):.2f}" if ft_files else "N/A")
    
    print(f"\n类别分布:")
    for cls_id in range(8):
        count = ft_class_dist.get(cls_id, 0)
        percentage = count / total_ft * 100 if total_ft > 0 else 0
        status = "✅" if count > 0 else "❌"
        print(f"  {status} 类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")
    
    # 对比.txt和.ft的类别分布
    print(f"\n" + "=" * 80)
    print("🔍 .txt vs .ft 对比")
    print("=" * 80)
    
    if txt_class_dist == ft_class_dist:
        print(f"\n✅ 类别分布完全一致！")
    else:
        print(f"\n⚠️  类别分布不一致：")
        for cls_id in range(8):
            txt_count = txt_class_dist.get(cls_id, 0)
            ft_count = ft_class_dist.get(cls_id, 0)
            if txt_count != ft_count:
                print(f"  类别{cls_id}: .txt={txt_count}, .ft={ft_count} (差异: {txt_count - ft_count})")

# 随机检查几个样本
print(f"\n" + "=" * 80)
print("📋 样本检查（前3个文件）")
print("=" * 80)

for i, txt_file in enumerate(txt_files[:3], 1):
    ft_file = txt_file.with_suffix('.ft')
    
    print(f"\n【样本{i}】{txt_file.name}")
    
    # 读取.txt
    try:
        with open(txt_file, 'r') as f:
            txt_lines = [l.strip() for l in f if l.strip()]
        print(f"  .txt: {len(txt_lines)}个bbox")
        if txt_lines:
            first_parts = txt_lines[0].split()
            print(f"    第1行: 类别{first_parts[0]}, bbox={first_parts[1:5]}")
    except Exception as e:
        print(f"  .txt读取失败: {e}")
    
    # 读取.ft
    if ft_file.exists():
        try:
            with open(ft_file, 'r') as f:
                ft_lines = [l.strip() for l in f if l.strip()]
            print(f"  .ft:  {len(ft_lines)}个bbox")
            if ft_lines:
                first_parts = ft_lines[0].split()
                ft_dim = len(first_parts) - 1
                print(f"    第1行: 类别{first_parts[0]}, Fourier系数={ft_dim}维")
                
                if len(txt_lines) == len(ft_lines):
                    print(f"  ✅ bbox数量一致")
                else:
                    print(f"  ⚠️  bbox数量不一致: .txt={len(txt_lines)}, .ft={len(ft_lines)}")
        except Exception as e:
            print(f"  .ft读取失败: {e}")
    else:
        print(f"  ❌ .ft文件不存在")

# 总结和建议
print(f"\n" + "=" * 80)
print("✅ 检查完成")
print("=" * 80)

is_ready = (
    len(txt_files) > 0 and
    len(ft_files) > 0 and
    len(txt_files) == len(ft_files) and
    unique_classes >= 6  # 至少6个类别有数据
)

if is_ready:
    print(f"\n✅ Valid数据集准备完成！")
    print(f"\n统计信息:")
    print(f"  文件数: {len(txt_files)}个")
    print(f"  总bbox: {total_txt}个")
    print(f"  类别完整性: {unique_classes}/8")
    print(f"\n下一步:")
    print(f"  1. 上传到远程服务器:")
    print(f"     scp -r {target_dir}\\* root@server:/root/autodl-tmp/calibration_dataset/valid/labels/")
    print(f"  2. 验证远程类别分布")
    print(f"  3. 开始训练")
else:
    print(f"\n⚠️  Valid数据集未完全准备好")
    
    if len(txt_files) == 0:
        print(f"  ❌ 没有.txt文件")
    if len(ft_files) == 0:
        print(f"  ❌ 没有.ft文件")
    if len(txt_files) != len(ft_files):
        print(f"  ⚠️  .txt和.ft数量不一致")
    if unique_classes < 6:
        print(f"  ⚠️  类别不完整（{unique_classes}/8）")
    
    print(f"\n建议:")
    print(f"  运行 python process_valid_from_json.py 重新生成数据")

print("=" * 80)


"""
检查F:\PPE1\calibration_dataset\valid\labels_mixed数据集状态
"""

from pathlib import Path
from collections import defaultdict

print("=" * 80)
print("🔍 检查VALID/labels_mixed数据集")
print("=" * 80)

# 检查两个可能的路径（label_mixed 和 labels_mixed）
possible_paths = [
    Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed'),
    Path(r'F:\PPE1\calibration_dataset\valid\label_mixed'),
]

target_dir = None
for path in possible_paths:
    if path.exists():
        target_dir = path
        break

if target_dir is None:
    print("\n❌ 目录不存在！")
    print("检查过的路径:")
    for path in possible_paths:
        print(f"  - {path}")
    print("\n建议:")
    print("  运行 python process_valid_from_json.py 生成数据")
    exit(1)

print(f"\n✅ 找到目录: {target_dir}")

# 统计文件数量
json_files = list(target_dir.glob('*.json'))
txt_files = list(target_dir.glob('*.txt'))
ft_files = list(target_dir.glob('*.ft'))

print(f"\n" + "=" * 80)
print("📊 文件数量统计")
print("=" * 80)
print(f"  .json文件: {len(json_files)}个")
print(f"  .txt文件:  {len(txt_files)}个")
print(f"  .ft文件:   {len(ft_files)}个")

# 检查文件名一致性
if txt_files and ft_files:
    txt_stems = {f.stem for f in txt_files}
    ft_stems = {f.stem for f in ft_files}
    
    only_txt = txt_stems - ft_stems
    only_ft = ft_stems - txt_stems
    common = txt_stems & ft_stems
    
    print(f"\n【文件名一致性】")
    print(f"  共同文件: {len(common)}个")
    print(f"  仅有.txt: {len(only_txt)}个")
    print(f"  仅有.ft:  {len(only_ft)}个")
    
    if only_txt:
        print(f"\n  前10个仅有.txt的文件:")
        for stem in list(only_txt)[:10]:
            print(f"    - {stem}")
    
    if only_ft:
        print(f"\n  前10个仅有.ft的文件:")
        for stem in list(only_ft)[:10]:
            print(f"    - {stem}")

# 统计.txt类别分布
print(f"\n" + "=" * 80)
print("📊 .txt类别分布")
print("=" * 80)

txt_class_dist = defaultdict(int)
txt_bbox_counts = []  # 每个文件的bbox数量

for txt_file in txt_files:
    try:
        with open(txt_file, 'r') as f:
            lines = [l.strip() for l in f if l.strip()]
        
        file_bbox_count = 0
        for line in lines:
            parts = line.split()
            if len(parts) >= 5:
                cls_id = int(parts[0])
                txt_class_dist[cls_id] += 1
                file_bbox_count += 1
        
        txt_bbox_counts.append(file_bbox_count)
    except Exception as e:
        print(f"⚠️  读取失败: {txt_file.name} - {e}")

total_txt = sum(txt_class_dist.values())

print(f"\n总bbox数: {total_txt}")
print(f"平均bbox/文件: {total_txt/len(txt_files):.2f}" if txt_files else "N/A")

print(f"\n类别分布:")
for cls_id in range(8):
    count = txt_class_dist.get(cls_id, 0)
    percentage = count / total_txt * 100 if total_txt > 0 else 0
    status = "✅" if count > 0 else "❌"
    print(f"  {status} 类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")

unique_classes = len([c for c in range(8) if txt_class_dist.get(c, 0) > 0])
print(f"\n类别完整性: {unique_classes}/8")

if unique_classes < 8:
    missing_classes = [c for c in range(8) if txt_class_dist.get(c, 0) == 0]
    print(f"缺失类别: {missing_classes}")

# 统计.ft类别分布
if ft_files:
    print(f"\n" + "=" * 80)
    print("📊 .ft类别分布")
    print("=" * 80)
    
    ft_class_dist = defaultdict(int)
    ft_bbox_counts = []
    
    for ft_file in ft_files:
        try:
            with open(ft_file, 'r') as f:
                lines = [l.strip() for l in f if l.strip()]
            
            file_bbox_count = 0
            for line in lines:
                parts = line.split()
                if len(parts) >= 3:  # 至少有 cls_id + a0 + c0
                    cls_id = int(parts[0])
                    ft_class_dist[cls_id] += 1
                    file_bbox_count += 1
                    
                    # 检查Fourier系数维度
                    if file_bbox_count == 1:  # 只检查第一个
                        ft_dim = len(parts) - 1  # 减去cls_id
                        if ft_dim != 18:
                            print(f"⚠️  {ft_file.name}: Fourier系数维度={ft_dim} (应该是18)")
            
            ft_bbox_counts.append(file_bbox_count)
        except Exception as e:
            print(f"⚠️  读取失败: {ft_file.name} - {e}")
    
    total_ft = sum(ft_class_dist.values())
    
    print(f"\n总bbox数: {total_ft}")
    print(f"平均bbox/文件: {total_ft/len(ft_files):.2f}" if ft_files else "N/A")
    
    print(f"\n类别分布:")
    for cls_id in range(8):
        count = ft_class_dist.get(cls_id, 0)
        percentage = count / total_ft * 100 if total_ft > 0 else 0
        status = "✅" if count > 0 else "❌"
        print(f"  {status} 类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")
    
    # 对比.txt和.ft的类别分布
    print(f"\n" + "=" * 80)
    print("🔍 .txt vs .ft 对比")
    print("=" * 80)
    
    if txt_class_dist == ft_class_dist:
        print(f"\n✅ 类别分布完全一致！")
    else:
        print(f"\n⚠️  类别分布不一致：")
        for cls_id in range(8):
            txt_count = txt_class_dist.get(cls_id, 0)
            ft_count = ft_class_dist.get(cls_id, 0)
            if txt_count != ft_count:
                print(f"  类别{cls_id}: .txt={txt_count}, .ft={ft_count} (差异: {txt_count - ft_count})")

# 随机检查几个样本
print(f"\n" + "=" * 80)
print("📋 样本检查（前3个文件）")
print("=" * 80)

for i, txt_file in enumerate(txt_files[:3], 1):
    ft_file = txt_file.with_suffix('.ft')
    
    print(f"\n【样本{i}】{txt_file.name}")
    
    # 读取.txt
    try:
        with open(txt_file, 'r') as f:
            txt_lines = [l.strip() for l in f if l.strip()]
        print(f"  .txt: {len(txt_lines)}个bbox")
        if txt_lines:
            first_parts = txt_lines[0].split()
            print(f"    第1行: 类别{first_parts[0]}, bbox={first_parts[1:5]}")
    except Exception as e:
        print(f"  .txt读取失败: {e}")
    
    # 读取.ft
    if ft_file.exists():
        try:
            with open(ft_file, 'r') as f:
                ft_lines = [l.strip() for l in f if l.strip()]
            print(f"  .ft:  {len(ft_lines)}个bbox")
            if ft_lines:
                first_parts = ft_lines[0].split()
                ft_dim = len(first_parts) - 1
                print(f"    第1行: 类别{first_parts[0]}, Fourier系数={ft_dim}维")
                
                if len(txt_lines) == len(ft_lines):
                    print(f"  ✅ bbox数量一致")
                else:
                    print(f"  ⚠️  bbox数量不一致: .txt={len(txt_lines)}, .ft={len(ft_lines)}")
        except Exception as e:
            print(f"  .ft读取失败: {e}")
    else:
        print(f"  ❌ .ft文件不存在")

# 总结和建议
print(f"\n" + "=" * 80)
print("✅ 检查完成")
print("=" * 80)

is_ready = (
    len(txt_files) > 0 and
    len(ft_files) > 0 and
    len(txt_files) == len(ft_files) and
    unique_classes >= 6  # 至少6个类别有数据
)

if is_ready:
    print(f"\n✅ Valid数据集准备完成！")
    print(f"\n统计信息:")
    print(f"  文件数: {len(txt_files)}个")
    print(f"  总bbox: {total_txt}个")
    print(f"  类别完整性: {unique_classes}/8")
    print(f"\n下一步:")
    print(f"  1. 上传到远程服务器:")
    print(f"     scp -r {target_dir}\\* root@server:/root/autodl-tmp/calibration_dataset/valid/labels/")
    print(f"  2. 验证远程类别分布")
    print(f"  3. 开始训练")
else:
    print(f"\n⚠️  Valid数据集未完全准备好")
    
    if len(txt_files) == 0:
        print(f"  ❌ 没有.txt文件")
    if len(ft_files) == 0:
        print(f"  ❌ 没有.ft文件")
    if len(txt_files) != len(ft_files):
        print(f"  ⚠️  .txt和.ft数量不一致")
    if unique_classes < 6:
        print(f"  ⚠️  类别不完整（{unique_classes}/8）")
    
    print(f"\n建议:")
    print(f"  运行 python process_valid_from_json.py 重新生成数据")

print("=" * 80)

