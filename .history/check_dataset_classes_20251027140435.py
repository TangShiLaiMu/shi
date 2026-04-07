#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查数据集标签文件，分析类别分布
"""

import os
import glob
from collections import Counter
import numpy as np

def analyze_labels(labels_dir, dataset_name):
    """分析标签文件"""
    print(f"\n{'='*50}")
    print(f"🔍 分析 {dataset_name} 标签")
    print(f"📁 标签目录: {labels_dir}")
    
    if not os.path.exists(labels_dir):
        print(f"❌ 标签目录不存在: {labels_dir}")
        return None, None
    
    # 查找所有txt标签文件
    label_files = glob.glob(os.path.join(labels_dir, "*.txt"))
    
    if not label_files:
        print(f"❌ 未找到标签文件")
        return None, None
    
    print(f"📊 找到 {len(label_files)} 个标签文件")
    
    all_classes = []
    file_stats = []
    
    # 分析每个标签文件
    for label_file in label_files:
        try:
            with open(label_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                
            file_classes = []
            for line in lines:
                line = line.strip()
                if line:  # 非空行
                    parts = line.split()
                    if len(parts) >= 5:  # 至少包含类别和4个坐标
                        try:
                            class_id = int(parts[0])
                            all_classes.append(class_id)
                            file_classes.append(class_id)
                        except ValueError:
                            continue
            
            file_stats.append({
                'file': os.path.basename(label_file),
                'objects': len(file_classes),
                'classes': set(file_classes)
            })
                            
        except Exception as e:
            print(f"⚠️ 读取文件失败 {label_file}: {e}")
            continue
    
    if not all_classes:
        print(f"❌ 未找到有效的类别标签")
        return None, None
    
    # 统计类别分布
    class_counts = Counter(all_classes)
    unique_classes = sorted(class_counts.keys())
    
    print(f"✅ 总标注对象数: {len(all_classes)}")
    print(f"📋 发现类别数量: {len(unique_classes)}")
    print(f"🏷️ 类别ID范围: {min(unique_classes)} - {max(unique_classes)}")
    
    print(f"\n📊 类别分布:")
    for class_id in unique_classes:
        count = class_counts[class_id]
        percentage = (count / len(all_classes)) * 100
        print(f"  类别 {class_id}: {count:4d} 个对象 ({percentage:5.1f}%)")
    
    # 文件统计
    files_with_objects = [f for f in file_stats if f['objects'] > 0]
    avg_objects = np.mean([f['objects'] for f in files_with_objects]) if files_with_objects else 0
    
    print(f"\n📄 文件统计:")
    print(f"  有标注的文件: {len(files_with_objects)}/{len(file_stats)}")
    print(f"  平均每文件对象数: {avg_objects:.1f}")
    
    return unique_classes, class_counts

def suggest_yaml_config(all_classes_info):
    """建议YAML配置"""
    print(f"\n{'='*50}")
    print(f"💡 YAML配置建议")
    
    if not all_classes_info:
        print("❌ 没有可用的类别信息")
        return
    
    # 合并所有数据集的类别
    all_unique_classes = set()
    for classes, _ in all_classes_info.values():
        if classes:
            all_unique_classes.update(classes)
    
    if not all_unique_classes:
        print("❌ 没有发现有效类别")
        return
    
    sorted_classes = sorted(all_unique_classes)
    max_class_id = max(sorted_classes)
    
    print(f"🏷️ 发现的类别ID: {sorted_classes}")
    print(f"📊 类别数量 (nc): {len(sorted_classes)}")
    print(f"⚠️ 最大类别ID: {max_class_id}")
    
    if max_class_id >= len(sorted_classes):
        print(f"⚠️ 警告: 最大类别ID ({max_class_id}) >= 类别数量 ({len(sorted_classes)})")
        print(f"   建议将nc设置为 {max_class_id + 1}")
    
    # 生成建议的类别名称
    suggested_names = []
    for i in range(max_class_id + 1):
        if i in sorted_classes:
            # PPE相关的常见类别
            ppe_names = {
                0: 'person',
                1: 'helmet', 
                2: 'hardhat',
                3: 'safety_vest',
                4: 'protective_gear',
                5: 'worker',
                6: 'safety_shoes',
                7: 'gloves',
                8: 'goggles',
                9: 'mask'
            }
            suggested_names.append(ppe_names.get(i, f'class_{i}'))
        else:
            suggested_names.append(f'unused_{i}')
    
    print(f"\n📝 建议的YAML配置:")
    print(f"nc: {max_class_id + 1}")
    print(f"names: {suggested_names}")

def main():
    """主函数"""
    print("🎯 PPE数据集标签分析")
    
    # 定义要分析的标签目录
    label_dirs = {
        "训练集": "F:/PPE1/calibration_dataset/train/labels",
        "验证集": "F:/PPE1/calibration_dataset/valid/labels", 
        "测试集": "F:/PPE1/calibration_dataset/test/labels"
    }
    
    all_classes_info = {}
    
    # 分析每个数据集
    for dataset_name, labels_dir in label_dirs.items():
        classes, counts = analyze_labels(labels_dir, dataset_name)
        all_classes_info[dataset_name] = (classes, counts)
    
    # 生成配置建议
    suggest_yaml_config(all_classes_info)
    
    print(f"\n💡 使用说明:")
    print(f"1. 根据分析结果，检查 safe.yaml 中的 nc 和 names 配置")
    print(f"2. 确保类别ID连续且从0开始") 
    print(f"3. 类别名称应该与实际检测目标匹配")

if __name__ == "__main__":
    main()

