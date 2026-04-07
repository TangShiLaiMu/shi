#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成train.txt文件的脚本
按照指定格式扫描目录中的图像文件并生成路径列表
"""

import os
import glob
from pathlib import Path

def check_directory_structure(base_dir):
    """检查目录结构"""
    print(f"\n🔍 检查目录结构:")
    
    if not os.path.exists(base_dir):
        print(f"❌ 目录不存在: {base_dir}")
        
        # 检查父目录
        parent_dir = os.path.dirname(base_dir)
        if os.path.exists(parent_dir):
            print(f"✅ 父目录存在: {parent_dir}")
            print("📁 父目录内容:")
            try:
                items = os.listdir(parent_dir)
                for item in items[:10]:  # 只显示前10个
                    item_path = os.path.join(parent_dir, item)
                    if os.path.isdir(item_path):
                        print(f"  📁 {item}/")
                    else:
                        print(f"  📄 {item}")
                if len(items) > 10:
                    print(f"  ... 还有 {len(items) - 10} 个项目")
            except PermissionError:
                print("  ❌ 权限不足，无法访问目录")
        return False
    else:
        print(f"✅ 目录存在: {base_dir}")
        return True

def generate_train_txt(image_dir, output_file="train.txt"):
    """
    扫描指定目录中的图像文件并生成train.txt
    
    Args:
        image_dir (str): 图像目录路径
        output_file (str): 输出文件名
    """
    
    # 支持的图像格式
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif', '*.JPG', '*.JPEG', '*.PNG', '*.BMP']
    
    # 收集所有图像文件
    image_files = []
    
    print(f"正在扫描目录: {image_dir}")
    
    # 检查目录是否存在
    if not check_directory_structure(image_dir):
        return
    
    # 显示目录内容
    try:
        all_files = os.listdir(image_dir)
        print(f"\n📁 目录内容 (共{len(all_files)}个项目):")
        for item in all_files[:20]:  # 显示前20个
            item_path = os.path.join(image_dir, item)
            if os.path.isdir(item_path):
                print(f"  📁 {item}/")
            else:
                print(f"  📄 {item}")
        if len(all_files) > 20:
            print(f"  ... 还有 {len(all_files) - 20} 个项目")
    except PermissionError:
        print("❌ 权限不足，无法访问目录内容")
        return
    
    # 遍历所有支持的图像格式
    for ext in image_extensions:
        pattern = os.path.join(image_dir, ext)
        files = glob.glob(pattern)
        image_files.extend(files)
    
    if not image_files:
        print(f"\n❌ 在目录 {image_dir} 中没有找到支持的图像文件")
        print(f"📝 支持的格式: {', '.join([ext.replace('*', '') for ext in image_extensions])}")
        return
    
    # 排序文件列表
    image_files.sort()
    
    print(f"✅ 找到 {len(image_files)} 个图像文件")
    
    # 转换路径格式并写入文件
    with open(output_file, 'w', encoding='utf-8') as f:
        for img_path in image_files:
            # 转换为绝对路径并使用正斜杠
            abs_path = os.path.abspath(img_path)
            normalized_path = abs_path.replace('\\', '/')
            f.write(normalized_path + '\n')
    
    print(f"✅ 成功生成 {output_file}")
    print(f"📁 输出文件位置: {os.path.abspath(output_file)}")
    
    # 显示前几行预览
    print("\n📖 文件内容预览 (前10行):")
    with open(output_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        for i, line in enumerate(lines[:10]):
            print(f"{i+1:3d}| {line.strip()}")
        
        if len(lines) > 10:
            print(f"... 还有 {len(lines) - 10} 行")

if __name__ == "__main__":
    # 指定的图像目录 - 根据发现的结构，图像在images子目录中
    base_directory = "F:/PPE1/calibration_dataset/train"
    image_directory = "F:/PPE1/calibration_dataset/train/images"
    
    # 检查目录是否存在
    if not os.path.exists(image_directory):
        print(f"❌ 错误: 图像目录 {image_directory} 不存在")
        print(f"基础目录: {base_directory}")
        print("请确认路径是否正确")
    else:
        # 生成train.txt文件
        generate_train_txt(image_directory, "train.txt")
        
        print(f"\n🎯 完成！您可以使用生成的 train.txt 文件")
        print(f"💡 如需修改路径或添加更多图像，请重新运行此脚本")
