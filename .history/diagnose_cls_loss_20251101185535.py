
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
诊断分类损失异常
"""

import torch
import yaml
from pathlib import Path

print("=" * 70)
print("诊断分类损失异常")
print("=" * 70)

# 1. 检查数据集配置
print("\n1️⃣ 检查数据集配置")
print("-" * 70)

data_yaml = "datasets/safe.yaml"
with open(data_yaml, 'r', encoding='utf-8') as f:
    data_cfg = yaml.safe_load(f)

print(f"数据集类别数: {data_cfg['nc']}")
print(f"类别名称: {data_cfg['names']}")
print(f"类别总数: {len(data_cfg['names'])}")

if data_cfg['nc'] != len(data_cfg['names']):
    print(f"⚠️  警告: nc({data_cfg['nc']}) != len(names)({len(data_cfg['names'])})")

# 2. 检查模型配置
print("\n2️⃣ 检查模型配置")
print("-" * 70)

model_yaml = "ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml"
with open(model_yaml, 'r', encoding='utf-8') as f:
    model_cfg = yaml.safe_load(f)

print(f"模型初始nc: {model_cfg['nc']}")
print(f"说明: {model_cfg.get('nc_comment', '将被数据集覆盖')}")

# 3. 检查标签文件
print("\n3️⃣ 检查标签文件示例")
print("-" * 70)

# 读取train.txt
train_txt = Path(data_cfg['train']) if Path(data_cfg['train']).is_absolute() else Path("datasets") / data_cfg['train'].replace('datasets/', '')
if train_txt.exists():
    with open(train_txt, 'r') as f:
        first_image = f.readline().strip()
    
    # 找到对应的标签文件
    label_path = Path(first_image.replace('/images/', '/labels/').replace('.jpg', '.txt').replace('.JPG', '.txt'))
    
    if label_path.exists():
        with open(label_path, 'r') as f:
            labels = f.readlines()[:5]  # 只读前5行
        
        print(f"标签文件: {label_path.name}")
        print(f"标签数量: {len(labels)}")
        print("标签格式示例:")
        for i, label in enumerate(labels[:3], 1):
            parts = label.strip().split()
            if len(parts) >= 5:
                cls_id = int(parts[0])
                print(f"  {i}. class_id={cls_id}, bbox=[{', '.join(parts[1:5])}]")
                if cls_id >= data_cfg['nc']:
                    print(f"     ⚠️  类别ID({cls_id}) >= nc({data_cfg['nc']})")
    else:
        print(f"⚠️  找不到标签文件: {label_path}")
else:
    print(f"⚠️  找不到训练列表: {train_txt}")

# 4. 检查检测头配置
print("\n4️⃣ 检查检测头")
print("-" * 70)

from ultralytics import YOLO

try:
    model = YOLO(model_yaml, task='detect')
    
    # 查找Detect头
    detect_head = None
    for m in model.model.model:
        if 'Detect' in m.__class__.__name__ and 'FT' not in m.__class__.__name__:
            detect_head = m
            break
    
    if detect_head:
        print(f"Detect头类型: {detect_head.__class__.__name__}")
        print(f"Detect头nc: {detect_head.nc}")
        print(f"检测层数: {detect_head.nl}")
        print(f"stride: {detect_head.stride.tolist() if hasattr(detect_head.stride, 'tolist') else detect_head.stride}")
        
        if detect_head.nc != data_cfg['nc']:
            print(f"⚠️  警告: Detect.nc({detect_head.nc}) != 数据集nc({data_cfg['nc']})")
            print(f"    这可能导致分类损失异常！")
    else:
        print("⚠️  未找到Detect头")
        
except Exception as e:
    print(f"❌ 加载模型失败: {e}")

# 5. 总结
print("\n" + "=" * 70)
print("📊 诊断总结")
print("=" * 70)

print("""
常见cls_loss异常原因:
1. ❌ 类别ID超出范围（标签中class_id >= nc）
2. ❌ 类别数不匹配（模型nc ≠ 数据集nc）
3. ❌ 标签格式错误（归一化坐标超出[0,1]）
4. ❌ 损失权重配置错误

修复建议:
1. 确保所有标签的class_id < nc
2. 检查标签文件格式正确
3. 如果问题持续，尝试：
   - 减小batch size
   - 降低学习率
   - 检查数据增强参数
""")

print("=" * 70)


