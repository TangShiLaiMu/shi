#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速诊断数据集输入问题
检查是否缺少傅里叶系数标签
"""

import os
from pathlib import Path
import yaml

print("="*80)
print("🔍 YOLOv8-EdgeAware 数据集输入问题诊断")
print("="*80)

# 1. 检查.ft文件
print("\n📂 检查1: 是否存在.ft标签文件")
print("-"*80)

label_dir = Path("datasets/labels")
if label_dir.exists():
    ft_files = list(label_dir.glob("*.ft"))
    txt_files = list(label_dir.glob("*.txt"))
    
    print(f"标签目录: {label_dir}")
    print(f"  .txt 文件数量: {len(txt_files)}")
    print(f"  .ft  文件数量: {len(ft_files)}")
    
    if len(ft_files) == 0:
        print(f"\n❌ 问题1: 缺少.ft标签文件！")
        print(f"   YOLOv8-EdgeAware的FTInfer头需要傅里叶系数标签")
        print(f"   但是 {label_dir} 中没有任何.ft文件")
    else:
        print(f"\n✅ 找到 {len(ft_files)} 个.ft文件")
        # 检查第一个.ft文件格式
        sample_ft = ft_files[0]
        with open(sample_ft, 'r') as f:
            first_line = f.readline().strip()
            parts = first_line.split()
            print(f"\n   示例.ft文件: {sample_ft.name}")
            print(f"   第一行: {first_line}")
            print(f"   值的数量: {len(parts)} (期望: 1 + 2 + 4*ft_coef)")
else:
    print(f"⚠️  标签目录不存在: {label_dir}")

# 2. 检查safe.yaml配置
print("\n\n📝 检查2: safe.yaml是否包含FT参数")
print("-"*80)

yaml_path = Path("datasets/safe.yaml")
if yaml_path.exists():
    with open(yaml_path, 'r', encoding='utf-8') as f:
        data_config = yaml.safe_load(f)
    
    print(f"配置文件: {yaml_path}")
    
    has_ft_coef = 'ft_coef' in data_config
    has_lamda = 'lamda' in data_config
    has_d0 = 'd0' in data_config
    
    print(f"  nc (类别数): {data_config.get('nc', '未设置')}")
    print(f"  ft_coef: {data_config.get('ft_coef', '❌ 未设置')}")
    print(f"  lamda: {data_config.get('lamda', '❌ 未设置')}")
    print(f"  d0: {data_config.get('d0', '❌ 未设置')}")
    
    if not (has_ft_coef and has_lamda and has_d0):
        print(f"\n❌ 问题2: safe.yaml缺少FT参数！")
        print(f"   需要添加:")
        print(f"     ft_coef: 4   # 傅里叶系数项数")
        print(f"     lamda: 1.2   # 损失权重")
        print(f"     d0: 2.2      # 归一化参数")
    else:
        print(f"\n✅ safe.yaml包含所有必要的FT参数")
else:
    print(f"❌ 配置文件不存在: {yaml_path}")

# 3. 检查模型配置
print("\n\n🏗️  检查3: yolov8-EdgeAware.yaml的FT配置")
print("-"*80)

model_yaml = Path("ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml")
if model_yaml.exists():
    with open(model_yaml, 'r', encoding='utf-8') as f:
        model_config = yaml.safe_load(f)
    
    print(f"模型配置: {model_yaml}")
    print(f"  nc: {model_config.get('nc', '未设置')}")
    print(f"  ft_coef: {model_config.get('ft_coef', '未设置')}")
    print(f"  lamda: {model_config.get('lamda', '未设置')}")
    print(f"  d0: {model_config.get('d0', '未设置')}")
    print(f"  ec: {model_config.get('ec', '未设置')}")
    
    # 检查是否有FTInfer层
    head_config = model_config.get('head', [])
    has_ftinfer = any('FTInfer' in str(layer) for layer in head_config)
    
    print(f"\n  包含FTInfer层: {'✅ 是' if has_ftinfer else '❌ 否'}")
else:
    print(f"⚠️  模型配置不存在: {model_yaml}")

# 4. 对比YOLOv5-FT的配置
print("\n\n📊 检查4: 对比YOLOv5-FT的配置（参考）")
print("-"*80)

yv5_yaml = Path("yolov5-ft-polyiou_simple/data/coco_ft.yaml")
if yv5_yaml.exists():
    with open(yv5_yaml, 'r', encoding='utf-8') as f:
        yv5_config = yaml.safe_load(f)
    
    print(f"YOLOv5-FT配置: {yv5_yaml}")
    print(f"  ft_coef: {yv5_config.get('ft_coef', '未设置')}")
    print(f"  lamda: {yv5_config.get('lamda', '未设置')}")
    print(f"  d0: {yv5_config.get('d0', '未设置')}")
    
    print(f"\n  YOLOv5-FT使用 ft_coef={yv5_config.get('ft_coef', 0)}")
    print(f"  这意味着每个目标有 2 + 4*{yv5_config.get('ft_coef', 0)} = {2 + 4*yv5_config.get('ft_coef', 0)} 维FT系数")
else:
    print(f"ℹ️  YOLOv5-FT配置不存在: {yv5_yaml}")

# 总结
print("\n\n" + "="*80)
print("📋 诊断总结")
print("="*80)

issues = []
fixes = []

# 检查.ft文件
if label_dir.exists():
    ft_files = list(label_dir.glob("*.ft"))
    if len(ft_files) == 0:
        issues.append("❌ 缺少.ft标签文件")
        fixes.append("运行 generate_ft_labels.py 生成.ft文件")

# 检查safe.yaml
if yaml_path.exists():
    with open(yaml_path, 'r', encoding='utf-8') as f:
        data_config = yaml.safe_load(f)
    if 'ft_coef' not in data_config:
        issues.append("❌ safe.yaml缺少ft_coef参数")
        fixes.append("修改 safe.yaml 添加 ft_coef, lamda, d0 参数")

if issues:
    print(f"\n发现 {len(issues)} 个问题:")
    for issue in issues:
        print(f"  {issue}")
    
    print(f"\n建议修复步骤:")
    for i, fix in enumerate(fixes, 1):
        print(f"  {i}. {fix}")
    
    print(f"\n💡 这就是为什么 cls_loss=169,200 的原因:")
    print(f"   FTInfer头需要傅里叶系数作为ground truth")
    print(f"   但是数据集没有提供.ft标签文件")
    print(f"   导致模型无法正确训练")
else:
    print(f"\n✅ 未发现明显问题")
    print(f"   如果训练仍然异常，可能是其他原因")

print(f"\n" + "="*80)
print(f"🎯 下一步:")
print(f"   1. 运行: python generate_ft_labels.py")
print(f"   2. 修改: datasets/safe.yaml")
print(f"   3. 重新训练模型")
print("="*80)

