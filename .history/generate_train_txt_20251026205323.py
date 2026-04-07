#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成train.txt文件的脚本
按照指定格式扫描目录中的图像文件并生成路径列表
"""

import os
import glob
from pathlib import Path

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
    
    # 遍历所有支持的图像格式
    for ext in image_extensions:
        pattern = os.path.join(image_dir, ext)
        files = glob.glob(pattern)
        image_files.extend(files)
    
    if not image_files:
        print(f"❌ 在目录 {image_dir} 中没有找到图像文件")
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
    # 指定的图像目录
    image_directory = "F:/PPE1/calibration_dataset/train"
    
    # 检查目录是否存在
    if not os.path.exists(image_directory):
        print(f"❌ 错误: 目录 {image_directory} 不存在")
        print("请确认路径是否正确")
    else:
        # 生成train.txt文件
        generate_train_txt(image_directory, "train.txt")
        
        print(f"\n🎯 完成！您可以使用生成的 train.txt 文件")
        print(f"💡 如需修改路径或添加更多图像，请重新运行此脚本")
