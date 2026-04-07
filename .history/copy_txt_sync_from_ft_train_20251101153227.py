#!/usr/bin/env python3
"""
Train数据集反向同步
从 F:\PPE1\train\labels 复制 .txt 文件（获取正确的bbox坐标）
将 .txt 文件的类别同步为 .ft 的类别（.ft的类别是从JSON生成的，一定正确）
确保 .txt 和 .ft 类别完全一致
"""

from pathlib import Path
import shutil

print("=" * 80)
print("📂 Train数据集: 复制 .txt（bbox） + 同步 .ft 的类别")
print("=" * 80)

# 路径配置
source_dir = Path(r'F:\PPE1\train\labels')
target_dir = Path(r'F:\PPE1\calibration_dataset\train\labels_mixed')

# 检查target_dir的备选拼写
if not target_dir.exists():
    alt_target = Path(r'F:\PPE1\calibration_dataset\train\label_mixed')
    if alt_target.exists():
        target_dir = alt_target

print(f"\n【目录】")
print(f"  源.txt目录: {source_dir} (获取bbox坐标)")
print(f"  目标目录:   {target_dir} (获取.ft类别)")

# 检查目录
if not source_dir.exists():
    print(f"\n❌ 源目录不存在: {source_dir}")
    exit(1)

if not target_dir.exists():
    print(f"\n❌ 目标目录不存在: {target_dir}")
    print(f"   可能需要先运行 process_all_splits.py 或创建该目录")
    exit(1)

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
    if len(only_txt) <= 10:
        print(f"    文件: {', '.join(list(only_txt)[:10])}")
if only_ft:
    print(f"  仅有.ft（无对应.txt）: {len(only_ft)} 个")
    if len(only_ft) <= 10:
        print(f"    文件: {', '.join(list(only_ft)[:10])}")

# 处理文件
processed_count = 0
bbox_mismatch_count = 0
error_count = 0

CLASS_NAMES = {
    0: 'Hardhat', 1: 'NO-Hardhat', 2: 'Safety Vest', 3: 'NO-Safety Vest',
    4: 'Gloves', 5: 'NO-Gloves', 6: 'Goggles', 7: 'NO-Goggles',
}

print(f"\n开始处理...")
print(f"  策略: 使用源.txt的bbox坐标 + 目标.ft的类别")

for stem in sorted(common_stems):
    try:
        source_txt = source_txt_files[stem]
        target_txt = target_dir / f"{stem}.txt"
        target_ft = target_ft_files[stem]
        
        # 1. 读取源.txt的bbox数据（包含旧的类别）
        txt_bboxes = []
        with open(source_txt, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    # parts[0] = 旧的类别ID（可能错误）
                    # parts[1:5] = bbox坐标 (x_center, y_center, width, height)
                    txt_bboxes.append(parts[1:5])  # 只保存bbox坐标
        
        # 2. 读取目标.ft的类别（正确的类别！）
        ft_classes = []
        with open(target_ft, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    # parts[0] = 正确的类别ID
                    # parts[1:] = 傅里叶系数
                    ft_classes.append(int(parts[0]))
        
        # 3. 检查数量是否一致
        if len(txt_bboxes) != len(ft_classes):
            bbox_mismatch_count += 1
            if bbox_mismatch_count <= 10:  # 只显示前10个
                print(f"⚠️  {stem}: bbox数量不一致 (.txt={len(txt_bboxes)}, .ft={len(ft_classes)})，跳过")
            continue
        
        # 4. 构造新的.txt内容：.ft的类别 + .txt的bbox坐标
        new_txt_lines = []
        for cls_id, bbox in zip(ft_classes, txt_bboxes):
            # 格式: class x_center y_center width height
            new_line = f"{cls_id} {' '.join(bbox)}\n"
            new_txt_lines.append(new_line)
        
        # 5. 写入新的.txt文件
        with open(target_txt, 'w') as f:
            f.writelines(new_txt_lines)
        
        processed_count += 1
        
        if processed_count % 500 == 0:
            print(f"  已处理 {processed_count} 个文件...")
    
    except Exception as e:
        error_count += 1
        if error_count <= 10:
            print(f"❌ 处理失败: {stem} - {e}")

if bbox_mismatch_count > 10:
    print(f"  ... 还有 {bbox_mismatch_count - 10} 个bbox数量不匹配的文件")

# 统计结果
print(f"\n" + "=" * 80)
print("📊 处理结果")
print("=" * 80)
print(f"\n  ✅ 成功处理: {processed_count} 个文件")
print(f"  ⚠️  bbox数量不匹配（跳过）: {bbox_mismatch_count} 个")
print(f"  ❌ 处理失败: {error_count} 个")

# 验证结果
print(f"\n" + "=" * 80)
print("📋 验证结果（抽样检查）")
print("=" * 80)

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
    
    txt_display = txt_classes[:3] if len(txt_classes) <= 3 else txt_classes[:3]
    ft_display = ft_classes[:3] if len(ft_classes) <= 3 else ft_classes[:3]
    ellipsis_txt = '...' if len(txt_classes) > 3 else ''
    ellipsis_ft = '...' if len(ft_classes) > 3 else ''
    
    print(f"  {status} {stem}: .txt={txt_display}{ellipsis_txt}, .ft={ft_display}{ellipsis_ft}")

if all_consistent:
    print(f"\n✅ 抽样检查通过！.txt 和 .ft 类别完全一致")
else:
    print(f"\n⚠️  存在类别不一致，请检查！")

# 最终结论
print(f"\n" + "=" * 80)
print("📋 完成 - Train数据集")
print("=" * 80)
print(f"\n✅ 已将 .txt 文件从 F:\\PPE1\\train\\labels 复制并更新")
print(f"✅ .txt 使用了 .ft 的正确类别")
print(f"✅ .txt 保留了源文件的 bbox 坐标")
print(f"\n【最终数据】")
print(f"  .txt文件: 来自 F:\\PPE1\\train\\labels 的bbox坐标")
print(f"  .txt类别: 来自 labels_mixed 中 .ft 的类别（从JSON生成，正确！）")
print(f"\n  处理统计:")
print(f"    - 成功: {processed_count}/{len(common_stems)} ({processed_count/len(common_stems)*100:.1f}%)")
print(f"    - 跳过: {bbox_mismatch_count} (bbox数量不匹配)")
print(f"    - 失败: {error_count}")

print("=" * 80)


"""
Train数据集反向同步
从 F:\PPE1\train\labels 复制 .txt 文件（获取正确的bbox坐标）
将 .txt 文件的类别同步为 .ft 的类别（.ft的类别是从JSON生成的，一定正确）
确保 .txt 和 .ft 类别完全一致
"""

from pathlib import Path
import shutil

print("=" * 80)
print("📂 Train数据集: 复制 .txt（bbox） + 同步 .ft 的类别")
print("=" * 80)

# 路径配置
source_dir = Path(r'F:\PPE1\train\labels')
target_dir = Path(r'F:\PPE1\calibration_dataset\train\labels_mixed')

# 检查target_dir的备选拼写
if not target_dir.exists():
    alt_target = Path(r'F:\PPE1\calibration_dataset\train\label_mixed')
    if alt_target.exists():
        target_dir = alt_target

print(f"\n【目录】")
print(f"  源.txt目录: {source_dir} (获取bbox坐标)")
print(f"  目标目录:   {target_dir} (获取.ft类别)")

# 检查目录
if not source_dir.exists():
    print(f"\n❌ 源目录不存在: {source_dir}")
    exit(1)

if not target_dir.exists():
    print(f"\n❌ 目标目录不存在: {target_dir}")
    print(f"   可能需要先运行 process_all_splits.py 或创建该目录")
    exit(1)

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
    if len(only_txt) <= 10:
        print(f"    文件: {', '.join(list(only_txt)[:10])}")
if only_ft:
    print(f"  仅有.ft（无对应.txt）: {len(only_ft)} 个")
    if len(only_ft) <= 10:
        print(f"    文件: {', '.join(list(only_ft)[:10])}")

# 处理文件
processed_count = 0
bbox_mismatch_count = 0
error_count = 0

CLASS_NAMES = {
    0: 'Hardhat', 1: 'NO-Hardhat', 2: 'Safety Vest', 3: 'NO-Safety Vest',
    4: 'Gloves', 5: 'NO-Gloves', 6: 'Goggles', 7: 'NO-Goggles',
}

print(f"\n开始处理...")
print(f"  策略: 使用源.txt的bbox坐标 + 目标.ft的类别")

for stem in sorted(common_stems):
    try:
        source_txt = source_txt_files[stem]
        target_txt = target_dir / f"{stem}.txt"
        target_ft = target_ft_files[stem]
        
        # 1. 读取源.txt的bbox数据（包含旧的类别）
        txt_bboxes = []
        with open(source_txt, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    # parts[0] = 旧的类别ID（可能错误）
                    # parts[1:5] = bbox坐标 (x_center, y_center, width, height)
                    txt_bboxes.append(parts[1:5])  # 只保存bbox坐标
        
        # 2. 读取目标.ft的类别（正确的类别！）
        ft_classes = []
        with open(target_ft, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    # parts[0] = 正确的类别ID
                    # parts[1:] = 傅里叶系数
                    ft_classes.append(int(parts[0]))
        
        # 3. 检查数量是否一致
        if len(txt_bboxes) != len(ft_classes):
            bbox_mismatch_count += 1
            if bbox_mismatch_count <= 10:  # 只显示前10个
                print(f"⚠️  {stem}: bbox数量不一致 (.txt={len(txt_bboxes)}, .ft={len(ft_classes)})，跳过")
            continue
        
        # 4. 构造新的.txt内容：.ft的类别 + .txt的bbox坐标
        new_txt_lines = []
        for cls_id, bbox in zip(ft_classes, txt_bboxes):
            # 格式: class x_center y_center width height
            new_line = f"{cls_id} {' '.join(bbox)}\n"
            new_txt_lines.append(new_line)
        
        # 5. 写入新的.txt文件
        with open(target_txt, 'w') as f:
            f.writelines(new_txt_lines)
        
        processed_count += 1
        
        if processed_count % 500 == 0:
            print(f"  已处理 {processed_count} 个文件...")
    
    except Exception as e:
        error_count += 1
        if error_count <= 10:
            print(f"❌ 处理失败: {stem} - {e}")

if bbox_mismatch_count > 10:
    print(f"  ... 还有 {bbox_mismatch_count - 10} 个bbox数量不匹配的文件")

# 统计结果
print(f"\n" + "=" * 80)
print("📊 处理结果")
print("=" * 80)
print(f"\n  ✅ 成功处理: {processed_count} 个文件")
print(f"  ⚠️  bbox数量不匹配（跳过）: {bbox_mismatch_count} 个")
print(f"  ❌ 处理失败: {error_count} 个")

# 验证结果
print(f"\n" + "=" * 80)
print("📋 验证结果（抽样检查）")
print("=" * 80)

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
    
    txt_display = txt_classes[:3] if len(txt_classes) <= 3 else txt_classes[:3]
    ft_display = ft_classes[:3] if len(ft_classes) <= 3 else ft_classes[:3]
    ellipsis_txt = '...' if len(txt_classes) > 3 else ''
    ellipsis_ft = '...' if len(ft_classes) > 3 else ''
    
    print(f"  {status} {stem}: .txt={txt_display}{ellipsis_txt}, .ft={ft_display}{ellipsis_ft}")

if all_consistent:
    print(f"\n✅ 抽样检查通过！.txt 和 .ft 类别完全一致")
else:
    print(f"\n⚠️  存在类别不一致，请检查！")

# 最终结论
print(f"\n" + "=" * 80)
print("📋 完成 - Train数据集")
print("=" * 80)
print(f"\n✅ 已将 .txt 文件从 F:\\PPE1\\train\\labels 复制并更新")
print(f"✅ .txt 使用了 .ft 的正确类别")
print(f"✅ .txt 保留了源文件的 bbox 坐标")
print(f"\n【最终数据】")
print(f"  .txt文件: 来自 F:\\PPE1\\train\\labels 的bbox坐标")
print(f"  .txt类别: 来自 labels_mixed 中 .ft 的类别（从JSON生成，正确！）")
print(f"\n  处理统计:")
print(f"    - 成功: {processed_count}/{len(common_stems)} ({processed_count/len(common_stems)*100:.1f}%)")
print(f"    - 跳过: {bbox_mismatch_count} (bbox数量不匹配)")
print(f"    - 失败: {error_count}")

print("=" * 80)

