#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成valid和test目录的txt文件
"""

import os
import glob
from pathlib import Path

def check_directory_structure(base_dir):
    """检查目录结构"""
    print(f"\n🔍 检查目录结构: {base_dir}")
    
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

def generate_dataset_txt(image_dir, output_file, dataset_name):
    """
    扫描指定目录中的图像文件并生成对应的txt文件
    
    Args:
        image_dir (str): 图像目录路径
        output_file (str): 输出文件名
        dataset_name (str): 数据集名称（用于显示）
    """
    
    # 支持的图像格式
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif', '*.JPG', '*.JPEG', '*.PNG', '*.BMP']
    
    print(f"\n{'='*60}")
    print(f"🚀 处理 {dataset_name} 数据集")
    print(f"📁 扫描目录: {image_dir}")
    
    # 检查目录是否存在
    if not check_directory_structure(image_dir):
        print(f"❌ 跳过 {dataset_name} 数据集")
        return False
    
    # 显示目录内容
    try:
        all_files = os.listdir(image_dir)
        print(f"\n📁 目录内容 (共{len(all_files)}个项目):")
        
        # 分别统计文件和目录
        dirs = [item for item in all_files if os.path.isdir(os.path.join(image_dir, item))]
        files = [item for item in all_files if os.path.isfile(os.path.join(image_dir, item))]
        
        print(f"  📁 子目录 ({len(dirs)}个): {', '.join(dirs[:5])}{' ...' if len(dirs) > 5 else ''}")
        print(f"  📄 文件 ({len(files)}个): {', '.join(files[:5])}{' ...' if len(files) > 5 else ''}")
        
    except PermissionError:
        print("❌ 权限不足，无法访问目录内容")
        return False
    
    # 收集所有图像文件
    image_files = []
    
    # 遍历所有支持的图像格式
    for ext in image_extensions:
        pattern = os.path.join(image_dir, ext)
        files = glob.glob(pattern)
        image_files.extend(files)
    
    if not image_files:
        print(f"\n❌ 在目录 {image_dir} 中没有找到支持的图像文件")
        print(f"📝 支持的格式: {', '.join([ext.replace('*', '') for ext in image_extensions])}")
        return False
    
    # 排序文件列表
    image_files.sort()
    
    print(f"✅ 找到 {len(image_files)} 个图像文件")
    
    # 去重处理
    unique_files = []
    seen = set()
    
    for img_path in image_files:
        abs_path = os.path.abspath(img_path)
        normalized_path = abs_path.replace('\\', '/')
        
        if normalized_path not in seen:
            unique_files.append(normalized_path)
            seen.add(normalized_path)
    
    duplicates = len(image_files) - len(unique_files)
    if duplicates > 0:
        print(f"🗑️ 移除重复文件: {duplicates} 个")
    
    # 写入文件
    with open(output_file, 'w', encoding='utf-8') as f:
        for path in unique_files:
            f.write(path + '\n')
    
    print(f"✅ 成功生成 {output_file}")
    print(f"📁 输出文件位置: {os.path.abspath(output_file)}")
    print(f"📊 最终文件数量: {len(unique_files)}")
    
    # 显示前几行预览
    print(f"\n📖 文件内容预览 (前5行):")
    for i, path in enumerate(unique_files[:5]):
        print(f"{i+1:3d}| {path}")
    
    if len(unique_files) > 5:
        print(f"... 还有 {len(unique_files) - 5} 行")
    
    return True

def main():
    """主函数"""
    print("🎯 生成验证集和测试集的文件列表")
    
    # 定义数据集配置
    datasets = [
        {
            "name": "验证集 (Valid)",
            "base_dir": "F:/PPE1/calibration_dataset/valid", 
            "image_dir": "F:/PPE1/calibration_dataset/valid/images",
            "output_file": "val.txt"
        },
        {
            "name": "测试集 (Test)",
            "base_dir": "F:/PPE1/calibration_dataset/test",
            "image_dir": "F:/PPE1/calibration_dataset/test/images", 
            "output_file": "test.txt"
        }
    ]
    
    success_count = 0
    total_images = 0
    
    # 处理每个数据集
    for dataset in datasets:
        success = generate_dataset_txt(
            dataset["image_dir"], 
            dataset["output_file"], 
            dataset["name"]
        )
        
        if success:
            success_count += 1
            # 统计图像数量
            try:
                with open(dataset["output_file"], 'r', encoding='utf-8') as f:
                    count = sum(1 for line in f if line.strip())
                    total_images += count
            except:
                pass
    
    # 总结
    print(f"\n{'='*60}")
    print(f"🎊 处理完成!")
    print(f"✅ 成功处理: {success_count}/{len(datasets)} 个数据集")
    print(f"📊 总图像数量: {total_images}")
    print(f"📁 生成的文件:")
    
    for dataset in datasets:
        if os.path.exists(dataset["output_file"]):
            with open(dataset["output_file"], 'r', encoding='utf-8') as f:
                count = sum(1 for line in f if line.strip())
                print(f"  📄 {dataset['output_file']}: {count} 个图像")
    
    print(f"\n💡 使用说明:")
    print(f"  - val.txt: 用于验证集")
    print(f"  - test.txt: 用于测试集")
    print(f"  - 所有文件都使用正斜杠路径格式")

if __name__ == "__main__":
    main()

