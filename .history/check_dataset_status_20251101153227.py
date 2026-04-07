#!/usr/bin/env python3
"""
检查F:\PPE1\calibration_dataset中train和valid的labels和labels_mixed状态
"""

from pathlib import Path
from collections import defaultdict

print("=" * 80)
print("🔍 检查数据集状态")
print("=" * 80)

base_dir = Path(r'F:\PPE1\calibration_dataset')

splits = ['train', 'valid']
label_dirs = ['labels', 'labels_mixed']

# 存储所有统计信息
all_stats = {}

for split in splits:
    print(f"\n{'='*80}")
    print(f"📂 {split.upper()} 数据集")
    print("=" * 80)
    
    all_stats[split] = {}
    
    for label_dir_name in label_dirs:
        label_dir = base_dir / split / label_dir_name
        
        print(f"\n【{label_dir}】")
        
        if not label_dir.exists():
            print(f"  ❌ 目录不存在")
            all_stats[split][label_dir_name] = None
            continue
        
        # 统计文件数量
        json_files = list(label_dir.glob('*.json'))
        txt_files = list(label_dir.glob('*.txt'))
        ft_files = list(label_dir.glob('*.ft'))
        
        print(f"  文件数量:")
        print(f"    .json: {len(json_files)}个")
        print(f"    .txt:  {len(txt_files)}个")
        print(f"    .ft:   {len(ft_files)}个")
        
        # 统计.txt类别分布
        txt_class_dist = defaultdict(int)
        txt_total = 0
        
        for txt_file in txt_files:
            try:
                with open(txt_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            txt_class_dist[int(parts[0])] += 1
                            txt_total += 1
            except:
                pass
        
        print(f"\n  .txt类别分布 (总bbox: {txt_total}):")
        for cls_id in range(8):
            count = txt_class_dist.get(cls_id, 0)
            percentage = count / txt_total * 100 if txt_total > 0 else 0
            print(f"    类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")
        
        # 统计.ft类别分布
        if ft_files:
            ft_class_dist = defaultdict(int)
            ft_total = 0
            
            for ft_file in ft_files[:100]:  # 只检查前100个
                try:
                    with open(ft_file, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 3:
                                ft_class_dist[int(parts[0])] += 1
                                ft_total += 1
                except:
                    pass
            
            print(f"\n  .ft类别分布 (前100个文件, 总bbox: {ft_total}):")
            for cls_id in range(8):
                count = ft_class_dist.get(cls_id, 0)
                percentage = count / ft_total * 100 if ft_total > 0 else 0
                print(f"    类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")
            
            # 检查.txt和.ft数量是否匹配
            if len(txt_files) == len(ft_files):
                print(f"\n  ✅ .txt和.ft文件数量一致")
            else:
                print(f"\n  ⚠️  .txt和.ft文件数量不一致")
                print(f"     .txt: {len(txt_files)}, .ft: {len(ft_files)}")
        
        # 保存统计信息
        all_stats[split][label_dir_name] = {
            'json': len(json_files),
            'txt': len(txt_files),
            'ft': len(ft_files),
            'txt_class_dist': dict(txt_class_dist),
            'txt_total': txt_total
        }

# 总结对比
print(f"\n" + "=" * 80)
print("📊 总结对比")
print("=" * 80)

for split in splits:
    print(f"\n【{split.upper()}】")
    
    labels_stats = all_stats[split].get('labels')
    labels_mixed_stats = all_stats[split].get('labels_mixed')
    
    if labels_stats is None and labels_mixed_stats is None:
        print(f"  ❌ 两个目录都不存在")
        continue
    
    if labels_stats is None:
        print(f"  labels: ❌ 不存在")
    else:
        print(f"  labels:")
        print(f"    .json: {labels_stats['json']}个")
        print(f"    .txt:  {labels_stats['txt']}个")
        print(f"    .ft:   {labels_stats['ft']}个")
        print(f"    总bbox: {labels_stats['txt_total']}个")
        
        # 显示类别完整性
        unique_classes = len([c for c in range(8) if labels_stats['txt_class_dist'].get(c, 0) > 0])
        print(f"    类别完整性: {unique_classes}/8")
    
    print()
    
    if labels_mixed_stats is None:
        print(f"  labels_mixed: ❌ 不存在")
    else:
        print(f"  labels_mixed:")
        print(f"    .json: {labels_mixed_stats['json']}个")
        print(f"    .txt:  {labels_mixed_stats['txt']}个")
        print(f"    .ft:   {labels_mixed_stats['ft']}个")
        print(f"    总bbox: {labels_mixed_stats['txt_total']}个")
        
        # 显示类别完整性
        unique_classes = len([c for c in range(8) if labels_mixed_stats['txt_class_dist'].get(c, 0) > 0])
        print(f"    类别完整性: {unique_classes}/8")
    
    # 对比两个目录
    if labels_stats and labels_mixed_stats:
        print(f"\n  对比:")
        if labels_stats['txt'] == labels_mixed_stats['txt']:
            print(f"    ✅ .txt文件数量一致")
        else:
            print(f"    ⚠️  .txt文件数量不一致: labels({labels_stats['txt']}) vs mixed({labels_mixed_stats['txt']})")
        
        if labels_mixed_stats['ft'] > 0:
            if labels_mixed_stats['txt'] == labels_mixed_stats['ft']:
                print(f"    ✅ labels_mixed中.txt和.ft数量一致")
            else:
                print(f"    ⚠️  labels_mixed中.txt和.ft数量不一致")

# 建议
print(f"\n" + "=" * 80)
print("💡 建议")
print("=" * 80)

train_mixed = all_stats['train'].get('labels_mixed')
valid_mixed = all_stats['valid'].get('labels_mixed')

if train_mixed is None:
    print(f"\n❌ Train的labels_mixed不存在")
    print(f"   需要运行: python create_mixed_labels.py")

if valid_mixed is None:
    print(f"\n❌ Valid的labels_mixed不存在")
    print(f"   需要运行: python process_valid_from_json.py")

if train_mixed and valid_mixed:
    train_ready = train_mixed['txt'] > 0 and train_mixed['ft'] > 0 and train_mixed['txt'] == train_mixed['ft']
    valid_ready = valid_mixed['txt'] > 0 and valid_mixed['ft'] > 0 and valid_mixed['txt'] == valid_mixed['ft']
    
    if train_ready and valid_ready:
        print(f"\n✅ 数据集准备完成！")
        print(f"\n下一步:")
        print(f"  1. 上传到远程服务器")
        print(f"     Train: scp -r F:\\PPE1\\calibration_dataset\\train\\labels_mixed\\* root@server:/root/autodl-tmp/calibration_dataset/train/labels/")
        print(f"     Valid: scp -r F:\\PPE1\\calibration_dataset\\valid\\labels_mixed\\* root@server:/root/autodl-tmp/calibration_dataset/valid/labels/")
        print(f"  2. 验证远程类别分布")
        print(f"  3. 开始训练")
    else:
        if not train_ready:
            print(f"\n⚠️  Train数据集未准备好")
            if train_mixed['txt'] != train_mixed['ft']:
                print(f"     .txt和.ft数量不一致")
        if not valid_ready:
            print(f"\n⚠️  Valid数据集未准备好")
            if valid_mixed['txt'] != valid_mixed['ft']:
                print(f"     .txt和.ft数量不一致")

print("=" * 80)


"""
检查F:\PPE1\calibration_dataset中train和valid的labels和labels_mixed状态
"""

from pathlib import Path
from collections import defaultdict

print("=" * 80)
print("🔍 检查数据集状态")
print("=" * 80)

base_dir = Path(r'F:\PPE1\calibration_dataset')

splits = ['train', 'valid']
label_dirs = ['labels', 'labels_mixed']

# 存储所有统计信息
all_stats = {}

for split in splits:
    print(f"\n{'='*80}")
    print(f"📂 {split.upper()} 数据集")
    print("=" * 80)
    
    all_stats[split] = {}
    
    for label_dir_name in label_dirs:
        label_dir = base_dir / split / label_dir_name
        
        print(f"\n【{label_dir}】")
        
        if not label_dir.exists():
            print(f"  ❌ 目录不存在")
            all_stats[split][label_dir_name] = None
            continue
        
        # 统计文件数量
        json_files = list(label_dir.glob('*.json'))
        txt_files = list(label_dir.glob('*.txt'))
        ft_files = list(label_dir.glob('*.ft'))
        
        print(f"  文件数量:")
        print(f"    .json: {len(json_files)}个")
        print(f"    .txt:  {len(txt_files)}个")
        print(f"    .ft:   {len(ft_files)}个")
        
        # 统计.txt类别分布
        txt_class_dist = defaultdict(int)
        txt_total = 0
        
        for txt_file in txt_files:
            try:
                with open(txt_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            txt_class_dist[int(parts[0])] += 1
                            txt_total += 1
            except:
                pass
        
        print(f"\n  .txt类别分布 (总bbox: {txt_total}):")
        for cls_id in range(8):
            count = txt_class_dist.get(cls_id, 0)
            percentage = count / txt_total * 100 if txt_total > 0 else 0
            print(f"    类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")
        
        # 统计.ft类别分布
        if ft_files:
            ft_class_dist = defaultdict(int)
            ft_total = 0
            
            for ft_file in ft_files[:100]:  # 只检查前100个
                try:
                    with open(ft_file, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 3:
                                ft_class_dist[int(parts[0])] += 1
                                ft_total += 1
                except:
                    pass
            
            print(f"\n  .ft类别分布 (前100个文件, 总bbox: {ft_total}):")
            for cls_id in range(8):
                count = ft_class_dist.get(cls_id, 0)
                percentage = count / ft_total * 100 if ft_total > 0 else 0
                print(f"    类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")
            
            # 检查.txt和.ft数量是否匹配
            if len(txt_files) == len(ft_files):
                print(f"\n  ✅ .txt和.ft文件数量一致")
            else:
                print(f"\n  ⚠️  .txt和.ft文件数量不一致")
                print(f"     .txt: {len(txt_files)}, .ft: {len(ft_files)}")
        
        # 保存统计信息
        all_stats[split][label_dir_name] = {
            'json': len(json_files),
            'txt': len(txt_files),
            'ft': len(ft_files),
            'txt_class_dist': dict(txt_class_dist),
            'txt_total': txt_total
        }

# 总结对比
print(f"\n" + "=" * 80)
print("📊 总结对比")
print("=" * 80)

for split in splits:
    print(f"\n【{split.upper()}】")
    
    labels_stats = all_stats[split].get('labels')
    labels_mixed_stats = all_stats[split].get('labels_mixed')
    
    if labels_stats is None and labels_mixed_stats is None:
        print(f"  ❌ 两个目录都不存在")
        continue
    
    if labels_stats is None:
        print(f"  labels: ❌ 不存在")
    else:
        print(f"  labels:")
        print(f"    .json: {labels_stats['json']}个")
        print(f"    .txt:  {labels_stats['txt']}个")
        print(f"    .ft:   {labels_stats['ft']}个")
        print(f"    总bbox: {labels_stats['txt_total']}个")
        
        # 显示类别完整性
        unique_classes = len([c for c in range(8) if labels_stats['txt_class_dist'].get(c, 0) > 0])
        print(f"    类别完整性: {unique_classes}/8")
    
    print()
    
    if labels_mixed_stats is None:
        print(f"  labels_mixed: ❌ 不存在")
    else:
        print(f"  labels_mixed:")
        print(f"    .json: {labels_mixed_stats['json']}个")
        print(f"    .txt:  {labels_mixed_stats['txt']}个")
        print(f"    .ft:   {labels_mixed_stats['ft']}个")
        print(f"    总bbox: {labels_mixed_stats['txt_total']}个")
        
        # 显示类别完整性
        unique_classes = len([c for c in range(8) if labels_mixed_stats['txt_class_dist'].get(c, 0) > 0])
        print(f"    类别完整性: {unique_classes}/8")
    
    # 对比两个目录
    if labels_stats and labels_mixed_stats:
        print(f"\n  对比:")
        if labels_stats['txt'] == labels_mixed_stats['txt']:
            print(f"    ✅ .txt文件数量一致")
        else:
            print(f"    ⚠️  .txt文件数量不一致: labels({labels_stats['txt']}) vs mixed({labels_mixed_stats['txt']})")
        
        if labels_mixed_stats['ft'] > 0:
            if labels_mixed_stats['txt'] == labels_mixed_stats['ft']:
                print(f"    ✅ labels_mixed中.txt和.ft数量一致")
            else:
                print(f"    ⚠️  labels_mixed中.txt和.ft数量不一致")

# 建议
print(f"\n" + "=" * 80)
print("💡 建议")
print("=" * 80)

train_mixed = all_stats['train'].get('labels_mixed')
valid_mixed = all_stats['valid'].get('labels_mixed')

if train_mixed is None:
    print(f"\n❌ Train的labels_mixed不存在")
    print(f"   需要运行: python create_mixed_labels.py")

if valid_mixed is None:
    print(f"\n❌ Valid的labels_mixed不存在")
    print(f"   需要运行: python process_valid_from_json.py")

if train_mixed and valid_mixed:
    train_ready = train_mixed['txt'] > 0 and train_mixed['ft'] > 0 and train_mixed['txt'] == train_mixed['ft']
    valid_ready = valid_mixed['txt'] > 0 and valid_mixed['ft'] > 0 and valid_mixed['txt'] == valid_mixed['ft']
    
    if train_ready and valid_ready:
        print(f"\n✅ 数据集准备完成！")
        print(f"\n下一步:")
        print(f"  1. 上传到远程服务器")
        print(f"     Train: scp -r F:\\PPE1\\calibration_dataset\\train\\labels_mixed\\* root@server:/root/autodl-tmp/calibration_dataset/train/labels/")
        print(f"     Valid: scp -r F:\\PPE1\\calibration_dataset\\valid\\labels_mixed\\* root@server:/root/autodl-tmp/calibration_dataset/valid/labels/")
        print(f"  2. 验证远程类别分布")
        print(f"  3. 开始训练")
    else:
        if not train_ready:
            print(f"\n⚠️  Train数据集未准备好")
            if train_mixed['txt'] != train_mixed['ft']:
                print(f"     .txt和.ft数量不一致")
        if not valid_ready:
            print(f"\n⚠️  Valid数据集未准备好")
            if valid_mixed['txt'] != valid_mixed['ft']:
                print(f"     .txt和.ft数量不一致")

print("=" * 80)

