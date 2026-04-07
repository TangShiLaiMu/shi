#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修复train.txt中的重复文件路径
"""

def remove_duplicates(input_file, output_file):
    """去除重复的文件路径"""
    
    print(f"🔧 处理文件: {input_file}")
    
    # 读取所有路径
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    print(f"📊 原始行数: {len(lines)}")
    
    # 去重并保持顺序
    unique_paths = []
    seen = set()
    
    for line in lines:
        path = line.strip()
        if path and path not in seen:
            unique_paths.append(path)
            seen.add(path)
    
    print(f"📊 去重后行数: {len(unique_paths)}")
    print(f"🗑️ 移除重复: {len(lines) - len(unique_paths)} 个")
    
    # 写入去重后的文件
    with open(output_file, 'w', encoding='utf-8') as f:
        for path in unique_paths:
            f.write(path + '\n')
    
    print(f"✅ 已生成去重后的文件: {output_file}")
    
    # 显示预览
    print(f"\n📖 去重后文件预览 (前10行):")
    for i, path in enumerate(unique_paths[:10]):
        print(f"{i+1:3d}| {path}")
    
    if len(unique_paths) > 10:
        print(f"... 还有 {len(unique_paths) - 10} 行")

if __name__ == "__main__":
    remove_duplicates("train.txt", "train_clean.txt")
    print(f"\n🎯 完成！请使用 train_clean.txt 文件")

