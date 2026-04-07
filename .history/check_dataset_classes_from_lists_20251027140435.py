#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查train_clean.txt和val_clean.txt对应的标签文件中的类别分布
"""

import os
from pathlib import Path
from collections import Counter, defaultdict
import matplotlib.pyplot as plt

def get_label_path_from_image_path(image_path):
    """根据图像路径获取对应的标签文件路径"""
    # 将images替换为labels，将图像扩展名替换为.txt
    image_path = Path(image_path)
    
    # 替换路径中的images为labels
    parts = list(image_path.parts)
    for i, part in enumerate(parts):
        if part == 'images':
            parts[i] = 'labels'
            break
    
    # 构建标签路径并替换扩展名
    label_path = Path(*parts).with_suffix('.txt')
    return str(label_path)

def analyze_dataset_classes(image_list_file, dataset_name):
    """分析数据集中的类别分布"""
    print(f"\n{'='*60}")
    print(f"🔍 分析 {dataset_name} 数据集类别")
    print(f"📁 图像列表文件: {image_list_file}")
    
    if not os.path.exists(image_list_file):
        print(f"❌ 文件不存在: {image_list_file}")
        return None
    
    # 读取图像路径列表
    with open(image_list_file, 'r', encoding='utf-8') as f:
        image_paths = [line.strip() for line in f if line.strip()]
    
    print(f"📊 图像数量: {len(image_paths)}")
    
    # 分析对应的标签文件
    all_classes = []
    valid_labels = 0
    missing_labels = 0
    empty_labels = 0
    label_stats = defaultdict(list)
    
    for image_path in image_paths:
        # 获取对应的标签文件路径
        label_path = get_label_path_from_image_path(image_path)
        
        if not os.path.exists(label_path):
            missing_labels += 1
            continue
        
        try:
            with open(label_path, 'r', encoding='utf-8') as f:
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
            
            if file_classes:
                valid_labels += 1
                label_stats[len(file_classes)].append(os.path.basename(image_path))
            else:
                empty_labels += 1
                
        except Exception as e:
            print(f"⚠️ 读取标签文件失败 {label_path}: {e}")
            continue
    
    # 统计结果
    if not all_classes:
        print(f"❌ 未找到有效的类别标签")
        return None
    
    class_counts = Counter(all_classes)
    unique_classes = sorted(class_counts.keys())
    
    print(f"\n📋 标签文件统计:")
    print(f"  ✅ 有效标签文件: {valid_labels}")
    print(f"  📄 空标签文件: {empty_labels}")
    print(f"  ❌ 缺失标签文件: {missing_labels}")
    print(f"  📊 总标注对象: {len(all_classes)}")
    
    print(f"\n🏷️ 类别信息:")
    print(f"  📊 发现类别数量: {len(unique_classes)}")
    print(f"  🔢 类别ID范围: {min(unique_classes)} - {max(unique_classes)}")
    print(f"  📝 类别ID列表: {unique_classes}")
    
    print(f"\n📈 类别分布:")
    for class_id in unique_classes:
        count = class_counts[class_id]
        percentage = (count / len(all_classes)) * 100
        print(f"  类别 {class_id:2d}: {count:5d} 个对象 ({percentage:5.1f}%)")
    
    print(f"\n📄 每文件对象数分布:")
    for obj_count in sorted(label_stats.keys()):
        file_count = len(label_stats[obj_count])
        print(f"  {obj_count:2d} 个对象: {file_count:4d} 个文件")
    
    return {
        'image_count': len(image_paths),
        'valid_labels': valid_labels,
        'missing_labels': missing_labels,
        'empty_labels': empty_labels,
        'total_objects': len(all_classes),
        'class_counts': class_counts,
        'unique_classes': unique_classes,
        'dataset_name': dataset_name
    }

def compare_datasets(train_stats, val_stats):
    """比较训练集和验证集的类别分布"""
    print(f"\n{'='*60}")
    print(f"📊 数据集对比分析")
    print(f"{'='*60}")
    
    if not train_stats or not val_stats:
        print("❌ 无法进行对比，缺少统计数据")
        return
    
    # 合并所有类别
    all_classes = set(train_stats['unique_classes'] + val_stats['unique_classes'])
    all_classes = sorted(all_classes)
    
    print(f"🎯 总体统计:")
    print(f"  训练集图像: {train_stats['image_count']:,}")
    print(f"  验证集图像: {val_stats['image_count']:,}")
    print(f"  总图像数: {train_stats['image_count'] + val_stats['image_count']:,}")
    
    print(f"\n🏷️ 类别覆盖:")
    print(f"  训练集类别: {len(train_stats['unique_classes'])} 个")
    print(f"  验证集类别: {len(val_stats['unique_classes'])} 个") 
    print(f"  总类别数: {len(all_classes)} 个")
    
    # 检查类别一致性
    train_only = set(train_stats['unique_classes']) - set(val_stats['unique_classes'])
    val_only = set(val_stats['unique_classes']) - set(train_stats['unique_classes'])
    
    if train_only:
        print(f"  ⚠️ 仅训练集有的类别: {sorted(train_only)}")
    if val_only:
        print(f"  ⚠️ 仅验证集有的类别: {sorted(val_only)}")
    if not train_only and not val_only:
        print(f"  ✅ 训练集和验证集类别完全一致")
    
    print(f"\n📈 详细类别对比:")
    print(f"{'类别ID':>6} {'训练集':>8} {'验证集':>8} {'训练%':>8} {'验证%':>8}")
    print(f"{'-'*6} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    
    for class_id in all_classes:
        train_count = train_stats['class_counts'].get(class_id, 0)
        val_count = val_stats['class_counts'].get(class_id, 0)
        
        train_pct = (train_count / train_stats['total_objects']) * 100 if train_stats['total_objects'] > 0 else 0
        val_pct = (val_count / val_stats['total_objects']) * 100 if val_stats['total_objects'] > 0 else 0
        
        print(f"{class_id:6d} {train_count:8d} {val_count:8d} {train_pct:7.1f}% {val_pct:7.1f}%")

def generate_class_mapping_suggestion(train_stats, val_stats):
    """生成类别映射建议"""
    print(f"\n💡 YAML配置验证:")
    
    if not train_stats or not val_stats:
        return
    
    # 获取所有类别
    all_classes = set()
    if train_stats:
        all_classes.update(train_stats['unique_classes'])
    if val_stats:
        all_classes.update(val_stats['unique_classes'])
    
    all_classes = sorted(all_classes)
    max_class_id = max(all_classes) if all_classes else 0
    
    print(f"  🔢 发现的类别ID: {all_classes}")
    print(f"  📊 最大类别ID: {max_class_id}")
    print(f"  ⚙️ 建议nc设置: {max_class_id + 1}")
    
    # 检查当前YAML配置
    yaml_path = "datasets/safe.yaml"
    if os.path.exists(yaml_path):
        try:
            with open(yaml_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 简单解析nc值
            for line in content.split('\n'):
                if line.strip().startswith('nc:'):
                    current_nc = line.split(':')[1].strip().split()[0]
                    try:
                        current_nc = int(current_nc)
                        if current_nc == max_class_id + 1:
                            print(f"  ✅ 当前nc配置正确: {current_nc}")
                        else:
                            print(f"  ⚠️ 当前nc配置: {current_nc}, 建议修改为: {max_class_id + 1}")
                        break
                    except:
                        pass
        except:
            pass

def main():
    """主函数"""
    print("🎯 检查数据集图像列表对应的标签类别分布")
    
    # 分析训练集
    train_stats = analyze_dataset_classes('datasets/train_clean.txt', '训练集')
    
    # 分析验证集
    val_stats = analyze_dataset_classes('datasets/val_clean.txt', '验证集')
    
    # 对比分析
    compare_datasets(train_stats, val_stats)
    
    # 配置建议
    generate_class_mapping_suggestion(train_stats, val_stats)
    
    print(f"\n✨ 分析完成!")

if __name__ == "__main__":
    main()

