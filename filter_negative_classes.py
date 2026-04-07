#!/usr/bin/env python3
"""
过滤数据集中的负例类别（NO-Goggles和NO-Gloves）
"""
import os
from pathlib import Path
import shutil

def filter_labels(label_dir, classes_to_remove=[3, 7], dry_run=False):
    """
    过滤标签文件，移除指定类别
    
    Args:
        label_dir: 标签文件目录
        classes_to_remove: 要移除的类别ID列表 [3: NO-Safety Vest, 7: NO-Goggles]
        dry_run: 是否只统计不修改
    """
    label_dir = Path(label_dir)
    
    total_files = 0
    modified_files = 0
    removed_boxes = 0
    empty_files = 0
    
    print(f"\n🔍 扫描标签目录: {label_dir}")
    print(f"🗑️  移除类别: {classes_to_remove}")
    print(f"{'📊 统计模式' if dry_run else '✏️  修改模式'}")
    print("-" * 60)
    
    for label_file in label_dir.glob('*.txt'):
        total_files += 1
        
        with open(label_file, 'r') as f:
            lines = f.readlines()
        
        # 过滤掉负例类别
        filtered_lines = []
        removed_in_file = 0
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) == 0:
                continue
            
            class_id = int(parts[0])
            if class_id in classes_to_remove:
                removed_boxes += 1
                removed_in_file += 1
            else:
                # 重新映射类别ID（移除3和7后，后续类别需要调整）
                # 原始: 0, 1, 2, 3, 4, 5, 6, 7
                # 过滤: 0, 1, 2,    4, 5, 6
                # 新ID: 0, 1, 2,    3, 4, 5
                
                if class_id == 3 or class_id == 7:
                    # 跳过，不添加到filtered_lines
                    continue
                
                # 重映射剩余类别
                if class_id == 0 or class_id == 1 or class_id == 2:
                    new_class_id = class_id  # 0, 1, 2 保持不变
                elif class_id == 4:
                    new_class_id = 3  # 4 → 3
                elif class_id == 5:
                    new_class_id = 4  # 5 → 4
                elif class_id == 6:
                    new_class_id = 5  # 6 → 5
                else:
                    # 不应该到这里
                    print(f"⚠️ 未知类别ID: {class_id}")
                    continue
                
                # 更新类别ID
                parts[0] = str(new_class_id)
                filtered_lines.append(' '.join(parts) + '\n')
        
        # 如果该文件有修改
        if removed_in_file > 0:
            modified_files += 1
            
            if len(filtered_lines) == 0:
                empty_files += 1
                if not dry_run:
                    # 删除空标签文件和对应图片
                    label_file.unlink()
                    print(f"🗑️  删除空文件: {label_file.name}")
            else:
                if not dry_run:
                    # 写回过滤后的内容
                    with open(label_file, 'w') as f:
                        f.writelines(filtered_lines)
        
        if total_files % 1000 == 0:
            print(f"   处理进度: {total_files} 文件...")
    
    print("-" * 60)
    print(f"\n📊 统计结果:")
    print(f"   - 总标签文件数: {total_files}")
    print(f"   - 修改文件数: {modified_files}")
    print(f"   - 移除框数: {removed_boxes}")
    print(f"   - 变空文件数: {empty_files}")
    
    if dry_run:
        print(f"\n💡 这是统计模式，没有实际修改文件")
        print(f"   运行 python filter_negative_classes.py --apply 来应用修改")
    else:
        print(f"\n✅ 修改完成！")

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-labels', default='/root/autodl-tmp/calibration_dataset/train/labels',
                        help='训练集标签目录')
    parser.add_argument('--val-labels', default='/root/autodl-tmp/calibration_dataset/valid/labels',
                        help='验证集标签目录')
    parser.add_argument('--apply', action='store_true',
                        help='应用修改（默认为dry-run）')
    
    args = parser.parse_args()
    
    dry_run = not args.apply
    
    print("\n" + "=" * 60)
    print("🔧 过滤负例类别：NO-Safety Vest (3) 和 NO-Goggles (7)")
    print("=" * 60)
    
    # 处理训练集
    print("\n📁 处理训练集...")
    filter_labels(args.train_labels, classes_to_remove=[3, 7], dry_run=dry_run)
    
    # 处理验证集
    print("\n📁 处理验证集...")
    filter_labels(args.val_labels, classes_to_remove=[3, 7], dry_run=dry_run)
    
    if not dry_run:
        print("\n" + "=" * 60)
        print("✅ 所有修改已完成！")
        print("📝 下一步：修改 safe_vanilla.yaml:")
        print("   nc: 8 → 6")
        print("   names: [Hardhat, NO-Hardhat, Safety Vest, Gloves, NO-Gloves, Goggles]")
        print("   移除: 'NO-Safety Vest' 和 'NO-Goggles'")
        print("=" * 60)

