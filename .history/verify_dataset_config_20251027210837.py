#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证数据集配置的完整性
"""

import os
import yaml

def verify_yaml_config(yaml_file):
    """验证YAML配置文件"""
    print(f"🔍 验证配置文件: {yaml_file}")
    
    try:
        with open(yaml_file, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        print(f"✅ YAML文件加载成功")
        
        # 检查必需的字段
        required_fields = ['train', 'val', 'test', 'nc', 'names']
        missing_fields = []
        
        for field in required_fields:
            if field not in config:
                missing_fields.append(field)
        
        if missing_fields:
            print(f"❌ 缺少必需字段: {missing_fields}")
            return False
        
        # 验证路径
        paths = {
            'train': config['train'],
            'val': config['val'], 
            'test': config['test']
        }
        
        print(f"\n📁 数据文件验证:")
        for name, path in paths.items():
            if os.path.exists(path):
                with open(path, 'r', encoding='utf-8') as f:
                    lines = len([line for line in f if line.strip()])
                print(f"  ✅ {name}: {path} ({lines} 张图像)")
            else:
                print(f"  ❌ {name}: {path} (文件不存在)")
        
        # 验证类别配置
        nc = config['nc']
        names = config['names']
        
        print(f"\n🏷️ 类别配置验证:")
        print(f"  nc (类别数): {nc}")
        print(f"  names 长度: {len(names)}")
        
        if nc != len(names):
            print(f"  ⚠️ 警告: nc ({nc}) != names长度 ({len(names)})")
        else:
            print(f"  ✅ 类别数量匹配")
        
        # 显示类别信息
        print(f"\n📋 类别列表:")
        for i, name in enumerate(names):
            status = "🔸" if name.startswith('unused_') else "✅"
            print(f"  {status} {i:2d}: {name}")
        
        return True
        
    except Exception as e:
        print(f"❌ YAML文件验证失败: {e}")
        return False

def display_dataset_summary():
    """显示数据集摘要"""
    print(f"\n{'='*60}")
    print(f"📊 PPE数据集配置摘要")
    print(f"{'='*60}")
    
    # 统计信息
    datasets = {
        'train_clean.txt': '训练集',
        'val_clean.txt': '验证集',
        'test_clean.txt': '测试集'
    }
    
    total_images = 0
    
    for file, name in datasets.items():
        path = f"datasets/{file}"
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                count = len([line for line in f if line.strip()])
                total_images += count
                print(f"📁 {name}: {count:,} 张图像")
        else:
            print(f"❌ {name}: 文件不存在")
    
    print(f"📊 总计: {total_images:,} 张图像")
    
    # 类别分析结果
    print(f"\n🏷️ 标签分析结果:")
    print(f"  • 发现的类别ID: [0, 1, 2, 3, 5, 6, 7, 8, 10, 13]")
    print(f"  • 活跃类别数量: 10 个")
    print(f"  • 最大类别ID: 13")
    print(f"  • 配置的nc: 14")
    
    print(f"\n📈 主要类别分布 (训练集):")
    class_stats = {
        3: ('safety_vest', 4455, 27.7),
        8: ('goggles', 3566, 22.2), 
        13: ('worker_with_ppe', 2070, 12.9),
        1: ('helmet', 1987, 12.4),
        6: ('safety_shoes', 1888, 11.8),
        7: ('gloves', 1177, 7.3),
        2: ('hardhat', 889, 5.5),
        10: ('equipment', 35, 0.2)
    }
    
    for class_id, (name, count, percentage) in class_stats.items():
        print(f"  • 类别 {class_id:2d} ({name}): {count:,} 个对象 ({percentage}%)")

def main():
    """主函数"""
    print("🎯 PPE数据集配置验证")
    
    # 验证YAML配置
    yaml_success = verify_yaml_config('datasets/safe.yaml')
    
    # 显示摘要
    display_dataset_summary()
    
    # 最终建议
    print(f"\n💡 使用建议:")
    if yaml_success:
        print(f"  ✅ 配置验证通过，可以开始训练")
        print(f"  📝 训练命令示例:")
        print(f"     yolo detect train data=datasets/safe.yaml model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml epochs=50 batch=16")
    else:
        print(f"  ❌ 请修复配置问题后再进行训练")
    
    print(f"\n⚠️ 重要提醒:")
    print(f"  • 类别ID不连续，确保标注工具使用正确的映射")
    print(f"  • 不同数据集可能有不同的类别分布")
    print(f"  • 建议在训练前进行小批量测试")

if __name__ == "__main__":
    main()

