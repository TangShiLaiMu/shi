#!/usr/bin/env python3
"""
将.ft文件复制到train/labels和valid/labels目录
"""
import shutil
from pathlib import Path

print("="*80)
print("📁 复制.ft文件到对应目录")
print("="*80)
print()

# 源目录（所有.ft文件）
source_dir = Path('/root/autodl-tmp/calibration_dataset/labels')
print(f"源目录: {source_dir}")

# 目标目录
target_dirs = [
    Path('/root/autodl-tmp/calibration_dataset/train/labels'),
    Path('/root/autodl-tmp/calibration_dataset/valid/labels'),
    Path('/root/autodl-tmp/calibration_dataset/val/labels'),
]

print(f"目标目录:")
for d in target_dirs:
    print(f"  - {d}")
print()

# 统计
total_copied = 0
total_ft_files = 0

# 遍历所有.ft文件
ft_files = list(source_dir.glob('*.ft'))
total_ft_files = len(ft_files)

print(f"找到 {total_ft_files} 个.ft文件")
print()

for ft_file in ft_files:
    ft_name = ft_file.name
    
    # 检查每个目标目录
    for target_dir in target_dirs:
        if not target_dir.exists():
            continue
        
        # 检查是否有对应的.txt文件
        txt_file = target_dir / ft_name.replace('.ft', '.txt')
        
        if txt_file.exists():
            # 复制.ft文件
            target_ft = target_dir / ft_name
            
            if not target_ft.exists():
                shutil.copy2(ft_file, target_ft)
                total_copied += 1
                
                if total_copied <= 10:  # 打印前10个
                    print(f"  ✅ 复制: {ft_name}")
                    print(f"      → {target_dir.name}/")

if total_copied > 10:
    print(f"  ... 共复制 {total_copied - 10} 个")

print()
print("="*80)
print("📊 总结")
print("="*80)
print(f"  源.ft文件总数: {total_ft_files}")
print(f"  成功复制: {total_copied}")
print()

if total_copied > 0:
    print("✅ 复制完成！")
    print()
    print("现在可以重新训练：")
    print("  1. 删除cache:")
    print("     rm /root/autodl-tmp/calibration_dataset/train/labels.cache")
    print("     rm /root/autodl-tmp/calibration_dataset/valid/labels.cache")
    print()
    print("  2. 重新训练:")
    print("     python train_yolov8n_fourier_SEPARATED.py")
else:
    print("⚠️  没有复制任何文件")
    print("   可能原因：")
    print("   1. 目标目录不存在")
    print("   2. 或者.ft和.txt文件名称不匹配")

print("="*80)

