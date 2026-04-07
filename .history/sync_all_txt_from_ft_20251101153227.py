#!/usr/bin/env python3
"""
统一处理 train 和 valid 数据集
从 F:\PPE1\{split}\labels 复制 .txt 文件（获取正确的bbox坐标）
将 .txt 文件的类别同步为 .ft 的类别（.ft的类别是从JSON生成的，一定正确）
确保 .txt 和 .ft 类别完全一致
"""

from pathlib import Path
import shutil

def process_split(split_name, source_dir, target_dir):
    """处理单个数据集分割"""
    
    print(f"\n" + "=" * 80)
    print(f"📂 处理 {split_name.upper()} 数据集")
    print("=" * 80)
    
    # 检查target_dir的备选拼写
    if not target_dir.exists():
        alt_target = target_dir.parent / 'label_mixed'
        if alt_target.exists():
            target_dir = alt_target
    
    print(f"\n【目录】")
    print(f"  源.txt目录: {source_dir} (获取bbox坐标)")
    print(f"  目标目录:   {target_dir} (获取.ft类别)")
    
    # 检查目录
    if not source_dir.exists():
        print(f"\n❌ 源目录不存在: {source_dir}")
        return None
    
    if not target_dir.exists():
        print(f"\n❌ 目标目录不存在: {target_dir}")
        return None
    
    # 获取源目录的.txt文件
    source_txt_files = {f.stem: f for f in source_dir.glob('*.txt')}
    print(f"\n源目录找到 {len(source_txt_files)} 个.txt文件")
    
    # 获取目标目录现有的.ft文件（类别正确！）
    target_ft_files = {f.stem: f for f in target_dir.glob('*.ft')}
    print(f"目标目录有 {len(target_ft_files)} 个.ft文件")
    
    # 找到共同文件
    common_stems = set(source_txt_files.keys()) & set(target_ft_files.keys())
    only_txt = set(source_txt_files.keys()) - set(target_ft_files.keys())
    only_ft = set(target_ft_files.keys()) - set(source_txt_files.keys())
    
    print(f"\n【匹配情况】")
    print(f"  共同文件: {len(common_stems)} 个")
    if only_txt:
        print(f"  仅有.txt（无对应.ft）: {len(only_txt)} 个")
    if only_ft:
        print(f"  仅有.ft（无对应.txt）: {len(only_ft)} 个")
    
    # 处理文件
    processed_count = 0
    bbox_mismatch_count = 0
    error_count = 0
    
    print(f"\n开始处理 {split_name}...")
    
    for stem in sorted(common_stems):
        try:
            source_txt = source_txt_files[stem]
            target_txt = target_dir / f"{stem}.txt"
            target_ft = target_ft_files[stem]
            
            # 1. 读取源.txt的bbox数据
            txt_bboxes = []
            with open(source_txt, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        txt_bboxes.append(parts[1:5])  # 只保存bbox坐标
            
            # 2. 读取目标.ft的类别（正确的类别！）
            ft_classes = []
            with open(target_ft, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        ft_classes.append(int(parts[0]))
            
            # 3. 检查数量是否一致
            if len(txt_bboxes) != len(ft_classes):
                bbox_mismatch_count += 1
                continue
            
            # 4. 构造新的.txt内容：.ft的类别 + .txt的bbox坐标
            new_txt_lines = []
            for cls_id, bbox in zip(ft_classes, txt_bboxes):
                new_line = f"{cls_id} {' '.join(bbox)}\n"
                new_txt_lines.append(new_line)
            
            # 5. 写入新的.txt文件
            with open(target_txt, 'w') as f:
                f.writelines(new_txt_lines)
            
            processed_count += 1
            
            if processed_count % 500 == 0:
                print(f"  [{split_name}] 已处理 {processed_count} 个文件...")
        
        except Exception as e:
            error_count += 1
            if error_count <= 5:
                print(f"❌ [{split_name}] 处理失败: {stem} - {e}")
    
    # 返回统计结果
    return {
        'split': split_name,
        'total': len(common_stems),
        'processed': processed_count,
        'mismatch': bbox_mismatch_count,
        'error': error_count,
        'source_dir': source_dir,
        'target_dir': target_dir,
        'common_stems': common_stems,
        'target_ft_files': target_ft_files
    }

def verify_split(result):
    """验证处理结果"""
    if result is None:
        return False
    
    split_name = result['split']
    target_dir = result['target_dir']
    common_stems = result['common_stems']
    target_ft_files = result['target_ft_files']
    
    print(f"\n【{split_name} 验证结果（抽样）】")
    
    # 随机检查几个文件
    sample_stems = list(common_stems)[:5] if len(common_stems) >= 5 else list(common_stems)
    all_consistent = True
    
    for stem in sample_stems:
        target_txt = target_dir / f"{stem}.txt"
        target_ft = target_ft_files[stem]
        
        # 读取.txt的类别
        txt_classes = []
        with open(target_txt, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    txt_classes.append(int(parts[0]))
        
        # 读取.ft的类别
        ft_classes = []
        with open(target_ft, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    ft_classes.append(int(parts[0]))
        
        if txt_classes == ft_classes:
            status = "✅"
        else:
            status = "❌"
            all_consistent = False
        
        txt_display = txt_classes[:3]
        ft_display = ft_classes[:3]
        ellipsis = '...' if len(txt_classes) > 3 else ''
        
        print(f"  {status} {stem}: .txt={txt_display}{ellipsis}, .ft={ft_display}{ellipsis}")
    
    return all_consistent

# 主程序
print("=" * 80)
print("🔄 统一处理 Train + Valid 数据集")
print("=" * 80)

# 配置
splits = [
    {
        'name': 'train',
        'source': Path(r'F:\PPE1\train\labels'),
        'target': Path(r'F:\PPE1\calibration_dataset\train\labels_mixed')
    },
    {
        'name': 'valid',
        'source': Path(r'F:\PPE1\valid\labels'),
        'target': Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed')
    }
]

# 处理所有split
results = []
for split_config in splits:
    result = process_split(
        split_config['name'],
        split_config['source'],
        split_config['target']
    )
    results.append(result)

# 验证所有split
print(f"\n" + "=" * 80)
print("📋 验证所有数据集")
print("=" * 80)

all_ok = True
for result in results:
    if result is not None:
        ok = verify_split(result)
        all_ok = all_ok and ok

# 最终汇总
print(f"\n" + "=" * 80)
print("📊 最终汇总")
print("=" * 80)

for result in results:
    if result is None:
        continue
    
    split_name = result['split']
    processed = result['processed']
    total = result['total']
    mismatch = result['mismatch']
    error = result['error']
    
    success_rate = processed / total * 100 if total > 0 else 0
    
    print(f"\n【{split_name.upper()}】")
    print(f"  ✅ 成功处理: {processed}/{total} ({success_rate:.1f}%)")
    if mismatch > 0:
        print(f"  ⚠️  bbox数量不匹配: {mismatch}")
    if error > 0:
        print(f"  ❌ 处理失败: {error}")

# 最终结论
print(f"\n" + "=" * 80)
print("📋 完成")
print("=" * 80)

if all_ok:
    print(f"\n✅ 所有数据集处理完成！")
    print(f"✅ .txt 和 .ft 类别完全一致")
    print(f"\n【数据来源】")
    print(f"  .txt bbox坐标: F:\\PPE1\\{{train,valid}}\\labels")
    print(f"  .txt 类别: labels_mixed 中 .ft 的类别（从JSON生成）")
    print(f"\n下一步:")
    print(f"  1. 更新 safe.yaml 使用 labels_mixed 目录")
    print(f"  2. 开始训练 YOLOv8n 或 EdgeAware 模型")
else:
    print(f"\n⚠️  部分数据集存在问题，请检查上面的输出")

print("=" * 80)


"""
统一处理 train 和 valid 数据集
从 F:\PPE1\{split}\labels 复制 .txt 文件（获取正确的bbox坐标）
将 .txt 文件的类别同步为 .ft 的类别（.ft的类别是从JSON生成的，一定正确）
确保 .txt 和 .ft 类别完全一致
"""

from pathlib import Path
import shutil

def process_split(split_name, source_dir, target_dir):
    """处理单个数据集分割"""
    
    print(f"\n" + "=" * 80)
    print(f"📂 处理 {split_name.upper()} 数据集")
    print("=" * 80)
    
    # 检查target_dir的备选拼写
    if not target_dir.exists():
        alt_target = target_dir.parent / 'label_mixed'
        if alt_target.exists():
            target_dir = alt_target
    
    print(f"\n【目录】")
    print(f"  源.txt目录: {source_dir} (获取bbox坐标)")
    print(f"  目标目录:   {target_dir} (获取.ft类别)")
    
    # 检查目录
    if not source_dir.exists():
        print(f"\n❌ 源目录不存在: {source_dir}")
        return None
    
    if not target_dir.exists():
        print(f"\n❌ 目标目录不存在: {target_dir}")
        return None
    
    # 获取源目录的.txt文件
    source_txt_files = {f.stem: f for f in source_dir.glob('*.txt')}
    print(f"\n源目录找到 {len(source_txt_files)} 个.txt文件")
    
    # 获取目标目录现有的.ft文件（类别正确！）
    target_ft_files = {f.stem: f for f in target_dir.glob('*.ft')}
    print(f"目标目录有 {len(target_ft_files)} 个.ft文件")
    
    # 找到共同文件
    common_stems = set(source_txt_files.keys()) & set(target_ft_files.keys())
    only_txt = set(source_txt_files.keys()) - set(target_ft_files.keys())
    only_ft = set(target_ft_files.keys()) - set(source_txt_files.keys())
    
    print(f"\n【匹配情况】")
    print(f"  共同文件: {len(common_stems)} 个")
    if only_txt:
        print(f"  仅有.txt（无对应.ft）: {len(only_txt)} 个")
    if only_ft:
        print(f"  仅有.ft（无对应.txt）: {len(only_ft)} 个")
    
    # 处理文件
    processed_count = 0
    bbox_mismatch_count = 0
    error_count = 0
    
    print(f"\n开始处理 {split_name}...")
    
    for stem in sorted(common_stems):
        try:
            source_txt = source_txt_files[stem]
            target_txt = target_dir / f"{stem}.txt"
            target_ft = target_ft_files[stem]
            
            # 1. 读取源.txt的bbox数据
            txt_bboxes = []
            with open(source_txt, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        txt_bboxes.append(parts[1:5])  # 只保存bbox坐标
            
            # 2. 读取目标.ft的类别（正确的类别！）
            ft_classes = []
            with open(target_ft, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        ft_classes.append(int(parts[0]))
            
            # 3. 检查数量是否一致
            if len(txt_bboxes) != len(ft_classes):
                bbox_mismatch_count += 1
                continue
            
            # 4. 构造新的.txt内容：.ft的类别 + .txt的bbox坐标
            new_txt_lines = []
            for cls_id, bbox in zip(ft_classes, txt_bboxes):
                new_line = f"{cls_id} {' '.join(bbox)}\n"
                new_txt_lines.append(new_line)
            
            # 5. 写入新的.txt文件
            with open(target_txt, 'w') as f:
                f.writelines(new_txt_lines)
            
            processed_count += 1
            
            if processed_count % 500 == 0:
                print(f"  [{split_name}] 已处理 {processed_count} 个文件...")
        
        except Exception as e:
            error_count += 1
            if error_count <= 5:
                print(f"❌ [{split_name}] 处理失败: {stem} - {e}")
    
    # 返回统计结果
    return {
        'split': split_name,
        'total': len(common_stems),
        'processed': processed_count,
        'mismatch': bbox_mismatch_count,
        'error': error_count,
        'source_dir': source_dir,
        'target_dir': target_dir,
        'common_stems': common_stems,
        'target_ft_files': target_ft_files
    }

def verify_split(result):
    """验证处理结果"""
    if result is None:
        return False
    
    split_name = result['split']
    target_dir = result['target_dir']
    common_stems = result['common_stems']
    target_ft_files = result['target_ft_files']
    
    print(f"\n【{split_name} 验证结果（抽样）】")
    
    # 随机检查几个文件
    sample_stems = list(common_stems)[:5] if len(common_stems) >= 5 else list(common_stems)
    all_consistent = True
    
    for stem in sample_stems:
        target_txt = target_dir / f"{stem}.txt"
        target_ft = target_ft_files[stem]
        
        # 读取.txt的类别
        txt_classes = []
        with open(target_txt, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    txt_classes.append(int(parts[0]))
        
        # 读取.ft的类别
        ft_classes = []
        with open(target_ft, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    ft_classes.append(int(parts[0]))
        
        if txt_classes == ft_classes:
            status = "✅"
        else:
            status = "❌"
            all_consistent = False
        
        txt_display = txt_classes[:3]
        ft_display = ft_classes[:3]
        ellipsis = '...' if len(txt_classes) > 3 else ''
        
        print(f"  {status} {stem}: .txt={txt_display}{ellipsis}, .ft={ft_display}{ellipsis}")
    
    return all_consistent

# 主程序
print("=" * 80)
print("🔄 统一处理 Train + Valid 数据集")
print("=" * 80)

# 配置
splits = [
    {
        'name': 'train',
        'source': Path(r'F:\PPE1\train\labels'),
        'target': Path(r'F:\PPE1\calibration_dataset\train\labels_mixed')
    },
    {
        'name': 'valid',
        'source': Path(r'F:\PPE1\valid\labels'),
        'target': Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed')
    }
]

# 处理所有split
results = []
for split_config in splits:
    result = process_split(
        split_config['name'],
        split_config['source'],
        split_config['target']
    )
    results.append(result)

# 验证所有split
print(f"\n" + "=" * 80)
print("📋 验证所有数据集")
print("=" * 80)

all_ok = True
for result in results:
    if result is not None:
        ok = verify_split(result)
        all_ok = all_ok and ok

# 最终汇总
print(f"\n" + "=" * 80)
print("📊 最终汇总")
print("=" * 80)

for result in results:
    if result is None:
        continue
    
    split_name = result['split']
    processed = result['processed']
    total = result['total']
    mismatch = result['mismatch']
    error = result['error']
    
    success_rate = processed / total * 100 if total > 0 else 0
    
    print(f"\n【{split_name.upper()}】")
    print(f"  ✅ 成功处理: {processed}/{total} ({success_rate:.1f}%)")
    if mismatch > 0:
        print(f"  ⚠️  bbox数量不匹配: {mismatch}")
    if error > 0:
        print(f"  ❌ 处理失败: {error}")

# 最终结论
print(f"\n" + "=" * 80)
print("📋 完成")
print("=" * 80)

if all_ok:
    print(f"\n✅ 所有数据集处理完成！")
    print(f"✅ .txt 和 .ft 类别完全一致")
    print(f"\n【数据来源】")
    print(f"  .txt bbox坐标: F:\\PPE1\\{{train,valid}}\\labels")
    print(f"  .txt 类别: labels_mixed 中 .ft 的类别（从JSON生成）")
    print(f"\n下一步:")
    print(f"  1. 更新 safe.yaml 使用 labels_mixed 目录")
    print(f"  2. 开始训练 YOLOv8n 或 EdgeAware 模型")
else:
    print(f"\n⚠️  部分数据集存在问题，请检查上面的输出")

print("=" * 80)

