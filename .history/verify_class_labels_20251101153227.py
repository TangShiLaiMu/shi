#!/usr/bin/env python3
"""
验证两个数据集（train和valid）的类别标定是否正确
对比原始JSON、参考labels、mixed labels的类别一致性
"""

from pathlib import Path
from collections import defaultdict
import json

print("=" * 80)
print("🔍 验证数据集类别标定")
print("=" * 80)

# 标准类别映射
STANDARD_MAPPING = {
    'Hardhat': 0,
    'NO-Hardhat': 1,
    'Safety Vest': 2,
    'NO-Safety Vest': 3,
    'Gloves': 4,
    'NO-Gloves': 5,
    'Goggles': 6,
    'NO-Goggles': 7,
}

print(f"\n【标准类别映射】")
for label, cls_id in STANDARD_MAPPING.items():
    print(f"  '{label}' → 类别{cls_id}")

# 检查每个数据集分割
for split in ['train', 'valid']:
    print(f"\n" + "=" * 80)
    print(f"📂 {split.upper()} 数据集")
    print("=" * 80)
    
    # 路径定义
    json_dir = Path(rf'F:\PPE1\calibration_dataset\{split}\labels')
    ref_labels_dir = Path(rf'F:\PPE1\{split}\labels')
    mixed_dir = Path(rf'F:\PPE1\calibration_dataset\{split}\labels_mixed')
    
    # ========== 1. 检查原始JSON的标签 ==========
    print(f"\n【1. 原始JSON标签分析】")
    print(f"  目录: {json_dir}")
    
    if not json_dir.exists():
        print(f"  ❌ 目录不存在")
    else:
        json_files = list(json_dir.glob('*.json'))
        print(f"  JSON文件: {len(json_files)}个")
        
        # 统计JSON中的标签分布
        json_label_dist = defaultdict(int)
        json_class_dist = defaultdict(int)
        unknown_labels = set()
        
        for json_file in json_files[:200]:  # 检查前200个
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                for shape in data.get('shapes', []):
                    label = shape.get('label', '').strip()
                    json_label_dist[label] += 1
                    
                    if label in STANDARD_MAPPING:
                        cls_id = STANDARD_MAPPING[label]
                        json_class_dist[cls_id] += 1
                    else:
                        unknown_labels.add(label)
            except:
                pass
        
        print(f"\n  JSON标签分布（前200个文件）:")
        for label, count in sorted(json_label_dist.items(), key=lambda x: -x[1]):
            if label in STANDARD_MAPPING:
                cls_id = STANDARD_MAPPING[label]
                print(f"    ✅ '{label}' (类别{cls_id}): {count}个")
            else:
                print(f"    ⚠️  '{label}' (未映射): {count}个")
        
        if unknown_labels:
            print(f"\n  ⚠️  发现未映射的标签: {unknown_labels}")
        
        print(f"\n  映射后的类别分布:")
        for cls_id in range(8):
            count = json_class_dist.get(cls_id, 0)
            status = "✅" if count > 0 else "❌"
            print(f"    {status} 类别{cls_id}: {count}个")
    
    # ========== 2. 检查参考labels的类别 ==========
    print(f"\n【2. 参考labels类别分析】")
    print(f"  目录: {ref_labels_dir}")
    
    if not ref_labels_dir.exists():
        print(f"  ❌ 目录不存在")
    else:
        txt_files = list(ref_labels_dir.glob('*.txt'))
        print(f"  .txt文件: {len(txt_files)}个")
        
        ref_class_dist = defaultdict(int)
        
        for txt_file in txt_files:
            try:
                with open(txt_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls_id = int(parts[0])
                            ref_class_dist[cls_id] += 1
            except:
                pass
        
        total_ref = sum(ref_class_dist.values())
        print(f"\n  总bbox: {total_ref}个")
        print(f"\n  类别分布:")
        for cls_id in range(8):
            count = ref_class_dist.get(cls_id, 0)
            percentage = count / total_ref * 100 if total_ref > 0 else 0
            status = "✅" if count > 0 else "❌"
            print(f"    {status} 类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")
        
        ref_unique_classes = len([c for c in range(8) if ref_class_dist.get(c, 0) > 0])
        print(f"\n  类别完整性: {ref_unique_classes}/8")
    
    # ========== 3. 检查mixed labels的类别 ==========
    print(f"\n【3. Mixed labels类别分析】")
    
    # 检查两种可能的目录名
    if not mixed_dir.exists():
        alt_mixed_dir = Path(rf'F:\PPE1\calibration_dataset\{split}\label_mixed')
        if alt_mixed_dir.exists():
            mixed_dir = alt_mixed_dir
    
    print(f"  目录: {mixed_dir}")
    
    if not mixed_dir.exists():
        print(f"  ❌ 目录不存在")
    else:
        txt_files = list(mixed_dir.glob('*.txt'))
        ft_files = list(mixed_dir.glob('*.ft'))
        print(f"  .txt文件: {len(txt_files)}个")
        print(f"  .ft文件:  {len(ft_files)}个")
        
        mixed_txt_class_dist = defaultdict(int)
        mixed_ft_class_dist = defaultdict(int)
        
        # 检查.txt
        for txt_file in txt_files:
            try:
                with open(txt_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls_id = int(parts[0])
                            mixed_txt_class_dist[cls_id] += 1
            except:
                pass
        
        # 检查.ft
        for ft_file in ft_files:
            try:
                with open(ft_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 3:
                            cls_id = int(parts[0])
                            mixed_ft_class_dist[cls_id] += 1
            except:
                pass
        
        total_mixed_txt = sum(mixed_txt_class_dist.values())
        total_mixed_ft = sum(mixed_ft_class_dist.values())
        
        print(f"\n  .txt类别分布 (总bbox: {total_mixed_txt}):")
        for cls_id in range(8):
            count = mixed_txt_class_dist.get(cls_id, 0)
            percentage = count / total_mixed_txt * 100 if total_mixed_txt > 0 else 0
            status = "✅" if count > 0 else "❌"
            print(f"    {status} 类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")
        
        if ft_files:
            print(f"\n  .ft类别分布 (总bbox: {total_mixed_ft}):")
            for cls_id in range(8):
                count = mixed_ft_class_dist.get(cls_id, 0)
                percentage = count / total_mixed_ft * 100 if total_mixed_ft > 0 else 0
                status = "✅" if count > 0 else "❌"
                print(f"    {status} 类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")
            
            # 对比.txt和.ft
            if mixed_txt_class_dist == mixed_ft_class_dist:
                print(f"\n  ✅ .txt和.ft类别分布一致")
            else:
                print(f"\n  ⚠️  .txt和.ft类别分布不一致:")
                for cls_id in range(8):
                    txt_count = mixed_txt_class_dist.get(cls_id, 0)
                    ft_count = mixed_ft_class_dist.get(cls_id, 0)
                    if txt_count != ft_count:
                        print(f"      类别{cls_id}: .txt={txt_count}, .ft={ft_count}")
        
        mixed_unique_classes = len([c for c in range(8) if mixed_txt_class_dist.get(c, 0) > 0])
        print(f"\n  类别完整性: {mixed_unique_classes}/8")
    
    # ========== 4. 对比分析 ==========
    if ref_labels_dir.exists() and mixed_dir.exists():
        print(f"\n【4. 参考labels vs Mixed labels 对比】")
        
        # 对比类别完整性
        if ref_unique_classes == mixed_unique_classes:
            print(f"  ✅ 类别完整性一致: {ref_unique_classes}/8")
        else:
            print(f"  ⚠️  类别完整性不一致:")
            print(f"      参考labels: {ref_unique_classes}/8")
            print(f"      Mixed labels: {mixed_unique_classes}/8")
        
        # 对比类别分布比例
        print(f"\n  类别比例对比:")
        similar = True
        for cls_id in range(8):
            ref_count = ref_class_dist.get(cls_id, 0)
            mixed_count = mixed_txt_class_dist.get(cls_id, 0)
            
            ref_pct = ref_count / total_ref * 100 if total_ref > 0 else 0
            mixed_pct = mixed_count / total_mixed_txt * 100 if total_mixed_txt > 0 else 0
            
            diff = abs(ref_pct - mixed_pct)
            
            if diff > 5.0:  # 差异超过5%
                print(f"    ⚠️  类别{cls_id}: 参考={ref_pct:.1f}%, Mixed={mixed_pct:.1f}% (差异{diff:.1f}%)")
                similar = False
            elif ref_count > 0 or mixed_count > 0:
                print(f"    ✅ 类别{cls_id}: 参考={ref_pct:.1f}%, Mixed={mixed_pct:.1f}%")
        
        if similar:
            print(f"\n  ✅ 类别分布比例相似")
        else:
            print(f"\n  ⚠️  类别分布比例差异较大")

# 总结
print(f"\n" + "=" * 80)
print("📋 总结")
print("=" * 80)

print(f"""
【类别标定验证要点】

1. JSON标签映射正确性:
   - 检查JSON中的label字段是否正确映射到0-7的类别ID
   - 是否有未映射的标签

2. Mixed labels生成正确性:
   - .txt和.ft的类别是否一致
   - 类别完整性是否符合预期

3. 与参考labels一致性:
   - 类别完整性是否相同
   - 类别分布比例是否相似

如果发现问题：
  - JSON标签问题: 检查LABEL_MAPPING是否完整
  - Mixed生成问题: 重新运行生成脚本
  - 类别不一致: 检查数据来源是否正确
""")

print("=" * 80)


"""
验证两个数据集（train和valid）的类别标定是否正确
对比原始JSON、参考labels、mixed labels的类别一致性
"""

from pathlib import Path
from collections import defaultdict
import json

print("=" * 80)
print("🔍 验证数据集类别标定")
print("=" * 80)

# 标准类别映射
STANDARD_MAPPING = {
    'Hardhat': 0,
    'NO-Hardhat': 1,
    'Safety Vest': 2,
    'NO-Safety Vest': 3,
    'Gloves': 4,
    'NO-Gloves': 5,
    'Goggles': 6,
    'NO-Goggles': 7,
}

print(f"\n【标准类别映射】")
for label, cls_id in STANDARD_MAPPING.items():
    print(f"  '{label}' → 类别{cls_id}")

# 检查每个数据集分割
for split in ['train', 'valid']:
    print(f"\n" + "=" * 80)
    print(f"📂 {split.upper()} 数据集")
    print("=" * 80)
    
    # 路径定义
    json_dir = Path(rf'F:\PPE1\calibration_dataset\{split}\labels')
    ref_labels_dir = Path(rf'F:\PPE1\{split}\labels')
    mixed_dir = Path(rf'F:\PPE1\calibration_dataset\{split}\labels_mixed')
    
    # ========== 1. 检查原始JSON的标签 ==========
    print(f"\n【1. 原始JSON标签分析】")
    print(f"  目录: {json_dir}")
    
    if not json_dir.exists():
        print(f"  ❌ 目录不存在")
    else:
        json_files = list(json_dir.glob('*.json'))
        print(f"  JSON文件: {len(json_files)}个")
        
        # 统计JSON中的标签分布
        json_label_dist = defaultdict(int)
        json_class_dist = defaultdict(int)
        unknown_labels = set()
        
        for json_file in json_files[:200]:  # 检查前200个
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                for shape in data.get('shapes', []):
                    label = shape.get('label', '').strip()
                    json_label_dist[label] += 1
                    
                    if label in STANDARD_MAPPING:
                        cls_id = STANDARD_MAPPING[label]
                        json_class_dist[cls_id] += 1
                    else:
                        unknown_labels.add(label)
            except:
                pass
        
        print(f"\n  JSON标签分布（前200个文件）:")
        for label, count in sorted(json_label_dist.items(), key=lambda x: -x[1]):
            if label in STANDARD_MAPPING:
                cls_id = STANDARD_MAPPING[label]
                print(f"    ✅ '{label}' (类别{cls_id}): {count}个")
            else:
                print(f"    ⚠️  '{label}' (未映射): {count}个")
        
        if unknown_labels:
            print(f"\n  ⚠️  发现未映射的标签: {unknown_labels}")
        
        print(f"\n  映射后的类别分布:")
        for cls_id in range(8):
            count = json_class_dist.get(cls_id, 0)
            status = "✅" if count > 0 else "❌"
            print(f"    {status} 类别{cls_id}: {count}个")
    
    # ========== 2. 检查参考labels的类别 ==========
    print(f"\n【2. 参考labels类别分析】")
    print(f"  目录: {ref_labels_dir}")
    
    if not ref_labels_dir.exists():
        print(f"  ❌ 目录不存在")
    else:
        txt_files = list(ref_labels_dir.glob('*.txt'))
        print(f"  .txt文件: {len(txt_files)}个")
        
        ref_class_dist = defaultdict(int)
        
        for txt_file in txt_files:
            try:
                with open(txt_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls_id = int(parts[0])
                            ref_class_dist[cls_id] += 1
            except:
                pass
        
        total_ref = sum(ref_class_dist.values())
        print(f"\n  总bbox: {total_ref}个")
        print(f"\n  类别分布:")
        for cls_id in range(8):
            count = ref_class_dist.get(cls_id, 0)
            percentage = count / total_ref * 100 if total_ref > 0 else 0
            status = "✅" if count > 0 else "❌"
            print(f"    {status} 类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")
        
        ref_unique_classes = len([c for c in range(8) if ref_class_dist.get(c, 0) > 0])
        print(f"\n  类别完整性: {ref_unique_classes}/8")
    
    # ========== 3. 检查mixed labels的类别 ==========
    print(f"\n【3. Mixed labels类别分析】")
    
    # 检查两种可能的目录名
    if not mixed_dir.exists():
        alt_mixed_dir = Path(rf'F:\PPE1\calibration_dataset\{split}\label_mixed')
        if alt_mixed_dir.exists():
            mixed_dir = alt_mixed_dir
    
    print(f"  目录: {mixed_dir}")
    
    if not mixed_dir.exists():
        print(f"  ❌ 目录不存在")
    else:
        txt_files = list(mixed_dir.glob('*.txt'))
        ft_files = list(mixed_dir.glob('*.ft'))
        print(f"  .txt文件: {len(txt_files)}个")
        print(f"  .ft文件:  {len(ft_files)}个")
        
        mixed_txt_class_dist = defaultdict(int)
        mixed_ft_class_dist = defaultdict(int)
        
        # 检查.txt
        for txt_file in txt_files:
            try:
                with open(txt_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls_id = int(parts[0])
                            mixed_txt_class_dist[cls_id] += 1
            except:
                pass
        
        # 检查.ft
        for ft_file in ft_files:
            try:
                with open(ft_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 3:
                            cls_id = int(parts[0])
                            mixed_ft_class_dist[cls_id] += 1
            except:
                pass
        
        total_mixed_txt = sum(mixed_txt_class_dist.values())
        total_mixed_ft = sum(mixed_ft_class_dist.values())
        
        print(f"\n  .txt类别分布 (总bbox: {total_mixed_txt}):")
        for cls_id in range(8):
            count = mixed_txt_class_dist.get(cls_id, 0)
            percentage = count / total_mixed_txt * 100 if total_mixed_txt > 0 else 0
            status = "✅" if count > 0 else "❌"
            print(f"    {status} 类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")
        
        if ft_files:
            print(f"\n  .ft类别分布 (总bbox: {total_mixed_ft}):")
            for cls_id in range(8):
                count = mixed_ft_class_dist.get(cls_id, 0)
                percentage = count / total_mixed_ft * 100 if total_mixed_ft > 0 else 0
                status = "✅" if count > 0 else "❌"
                print(f"    {status} 类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")
            
            # 对比.txt和.ft
            if mixed_txt_class_dist == mixed_ft_class_dist:
                print(f"\n  ✅ .txt和.ft类别分布一致")
            else:
                print(f"\n  ⚠️  .txt和.ft类别分布不一致:")
                for cls_id in range(8):
                    txt_count = mixed_txt_class_dist.get(cls_id, 0)
                    ft_count = mixed_ft_class_dist.get(cls_id, 0)
                    if txt_count != ft_count:
                        print(f"      类别{cls_id}: .txt={txt_count}, .ft={ft_count}")
        
        mixed_unique_classes = len([c for c in range(8) if mixed_txt_class_dist.get(c, 0) > 0])
        print(f"\n  类别完整性: {mixed_unique_classes}/8")
    
    # ========== 4. 对比分析 ==========
    if ref_labels_dir.exists() and mixed_dir.exists():
        print(f"\n【4. 参考labels vs Mixed labels 对比】")
        
        # 对比类别完整性
        if ref_unique_classes == mixed_unique_classes:
            print(f"  ✅ 类别完整性一致: {ref_unique_classes}/8")
        else:
            print(f"  ⚠️  类别完整性不一致:")
            print(f"      参考labels: {ref_unique_classes}/8")
            print(f"      Mixed labels: {mixed_unique_classes}/8")
        
        # 对比类别分布比例
        print(f"\n  类别比例对比:")
        similar = True
        for cls_id in range(8):
            ref_count = ref_class_dist.get(cls_id, 0)
            mixed_count = mixed_txt_class_dist.get(cls_id, 0)
            
            ref_pct = ref_count / total_ref * 100 if total_ref > 0 else 0
            mixed_pct = mixed_count / total_mixed_txt * 100 if total_mixed_txt > 0 else 0
            
            diff = abs(ref_pct - mixed_pct)
            
            if diff > 5.0:  # 差异超过5%
                print(f"    ⚠️  类别{cls_id}: 参考={ref_pct:.1f}%, Mixed={mixed_pct:.1f}% (差异{diff:.1f}%)")
                similar = False
            elif ref_count > 0 or mixed_count > 0:
                print(f"    ✅ 类别{cls_id}: 参考={ref_pct:.1f}%, Mixed={mixed_pct:.1f}%")
        
        if similar:
            print(f"\n  ✅ 类别分布比例相似")
        else:
            print(f"\n  ⚠️  类别分布比例差异较大")

# 总结
print(f"\n" + "=" * 80)
print("📋 总结")
print("=" * 80)

print(f"""
【类别标定验证要点】

1. JSON标签映射正确性:
   - 检查JSON中的label字段是否正确映射到0-7的类别ID
   - 是否有未映射的标签

2. Mixed labels生成正确性:
   - .txt和.ft的类别是否一致
   - 类别完整性是否符合预期

3. 与参考labels一致性:
   - 类别完整性是否相同
   - 类别分布比例是否相似

如果发现问题：
  - JSON标签问题: 检查LABEL_MAPPING是否完整
  - Mixed生成问题: 重新运行生成脚本
  - 类别不一致: 检查数据来源是否正确
""")

print("=" * 80)

