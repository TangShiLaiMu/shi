#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
紧急诊断：检查bbox标签是否正常
cls_loss=169200 表明可能是bbox标签问题
"""

import numpy as np
from pathlib import Path

print("="*80)
print("🚨 紧急诊断：检查bbox标签")
print("="*80)

# 检查前20个标签文件
label_dir = Path("datasets/labels")
label_files = list(label_dir.glob("*.txt"))[:20]

print(f"\n📂 检查 {len(label_files)} 个标签文件...")
print("-"*80)

issues = []

for label_file in label_files:
    with open(label_file, 'r') as f:
        for line_num, line in enumerate(f, 1):
            parts = line.strip().split()
            if not parts or len(parts) < 5:
                continue
            
            try:
                cls_id = int(parts[0])
                x, y, w, h = map(float, parts[1:5])
                
                # 检查类别ID
                if cls_id >= 14 or cls_id < 0:
                    issues.append(f"❌ {label_file.name}:{line_num} class_id={cls_id} (应该 < 14)")
                
                # 检查坐标范围
                if not (0 <= x <= 1):
                    issues.append(f"❌ {label_file.name}:{line_num} x={x} (应该在0-1之间)")
                if not (0 <= y <= 1):
                    issues.append(f"❌ {label_file.name}:{line_num} y={y} (应该在0-1之间)")
                if not (0 <= w <= 1):
                    issues.append(f"❌ {label_file.name}:{line_num} w={w} (应该在0-1之间)")
                if not (0 <= h <= 1):
                    issues.append(f"❌ {label_file.name}:{line_num} h={h} (应该在0-1之间)")
                
                # 检查是否太小
                if w < 0.001 or h < 0.001:
                    issues.append(f"⚠️  {label_file.name}:{line_num} bbox太小: w={w}, h={h}")
                
                # 显示第一个正常的标签
                if len(issues) == 0 and label_file == label_files[0]:
                    print(f"✅ 示例标签 ({label_file.name}:{line_num}):")
                    print(f"   class={cls_id}, x={x:.4f}, y={y:.4f}, w={w:.4f}, h={h:.4f}")
                    
            except ValueError as e:
                issues.append(f"❌ {label_file.name}:{line_num} 格式错误: {e}")

print("\n" + "="*80)
print("📊 检查结果")
print("="*80)

if issues:
    print(f"\n❌ 发现 {len(issues)} 个问题:")
    for issue in issues[:10]:  # 只显示前10个
        print(f"  {issue}")
    if len(issues) > 10:
        print(f"  ... 还有 {len(issues)-10} 个问题")
else:
    print("\n✅ 抽查的标签文件都正常！")

print("\n" + "="*80)
print("💡 诊断建议")
print("="*80)

if issues:
    print("""
❌ bbox标签有问题！这就是 cls_loss=169200 的原因！

建议修复步骤:
1. 检查标签转换脚本是否正确
2. 重新生成标签文件
3. 确保所有坐标都在[0,1]范围内
4. 确保class_id < nc (14)
""")
else:
    print("""
✅ 抽查的标签正常，但训练仍失败

可能原因:
1. 部分标签文件有问题（建议全面检查）
2. EdgeAware模型的问题
3. 损失函数计算问题

建议:
1. 先用标准YOLOv8n测试:
   yolo detect train data=datasets/safe.yaml model=yolov8n.pt batch=4 epochs=2

2. 如果YOLOv8n正常 → EdgeAware模型有问题
3. 如果YOLOv8n也异常 → 全面检查所有标签
""")

print("="*80)

