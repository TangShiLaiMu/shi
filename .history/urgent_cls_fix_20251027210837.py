#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
紧急修复cls_loss异常 (169,200)
box_loss=0, dfl_loss=0 说明模型无法学习边界框
"""

import yaml
from pathlib import Path

print("="*70)
print("🚨 紧急诊断 cls_loss异常")
print("="*70)

# 1. 检查数据集配置
print("\n📊 检查数据集配置")
print("-"*70)

with open("datasets/safe.yaml", 'r', encoding='utf-8') as f:
    data = yaml.safe_load(f)

print(f"nc (类别数): {data['nc']}")
print(f"names (类别名): {len(data['names'])} 个")

# 2. 快速检查10个标签文件
print("\n🔍 快速检查标签文件")
print("-"*70)

label_dir = Path("datasets/labels")
issues = []

for i, label_file in enumerate(list(label_dir.glob("*.txt"))[:10]):
    with open(label_file, 'r') as f:
        for line_num, line in enumerate(f, 1):
            parts = line.strip().split()
            if not parts or len(parts) < 5:
                continue
            
            try:
                cls_id = int(parts[0])
                x, y, w, h = map(float, parts[1:5])
                
                # 检查类别ID
                if cls_id >= data['nc']:
                    issues.append(f"{label_file.name}:{line_num} class_id={cls_id} >= nc={data['nc']}")
                
                # 检查坐标范围
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                    issues.append(f"{label_file.name}:{line_num} 坐标超出[0,1]: x={x},y={y},w={w},h={h}")
            except:
                issues.append(f"{label_file.name}:{line_num} 格式错误")

if issues:
    print(f"⚠️  发现 {len(issues)} 个问题:")
    for issue in issues[:10]:
        print(f"  - {issue}")
else:
    print("✅ 检查的标签文件都正常")

# 3. 给出修复建议
print("\n"+"="*70)
print("💡 修复建议")
print("="*70)

print("""
cls_loss=169,200 持续不变 + box_loss=0 + dfl_loss=0

这是典型的**标签问题**导致模型无法学习！

可能原因:
1. 标签格式不是归一化坐标 (应该是0-1之间)
2. 标签文件与图像不匹配
3. 类别ID超出范围

🔧 立即修复方案:

方案1: 验证标签格式
-------
检查标签文件格式是否正确:
<class_id> <x_center> <y_center> <width> <height>

其中所有坐标值必须在[0, 1]范围内

方案2: 重新生成标签
-------
如果标签是从XML或JSON转换的，重新运行转换脚本

方案3: 使用YOLOv8n标准模型测试
-------
先用标准YOLOv8n训练，验证数据集是否正常:

yolo detect train \\
  data=datasets/safe.yaml \\
  model=yolov8n.pt \\
  batch=4 \\
  epochs=2 \\
  imgsz=640

如果标准模型也出现相同问题 → 数据集有问题
如果标准模型正常 → EdgeAware模型有问题

⚠️ 建议:
1. 立即停止当前训练 (Ctrl+C)
2. 检查标签文件格式
3. 用标准YOLOv8n验证数据集
""")

