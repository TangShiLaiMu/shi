#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
修复TaskAlignedAssigner参数，增加正样本分配数量

问题：当前YOLOv8的TaskAlignedAssigner过于严格，导致box_loss=0
解决：调整topk和alpha/beta参数，使其更容易分配正样本
"""

import re

# 修改ultralytics/utils/tal.py中的TaskAlignedAssigner默认参数
tal_file = 'ultralytics/utils/tal.py'

with open(tal_file, 'r', encoding='utf-8') as f:
    content = f.read()

# 查找TaskAlignedAssigner的__init__方法
pattern = r'def __init__\(self, topk=(\d+), num_classes=\d+, alpha=([\d.]+), beta=([\d.]+)\)'
match = re.search(pattern, content)

if match:
    old_topk, old_alpha, old_beta = match.groups()
    print(f"当前参数: topk={old_topk}, alpha={old_alpha}, beta={old_beta}")
    
    # 修改为更宽松的参数
    new_content = re.sub(
        pattern,
        'def __init__(self, topk=20, num_classes=80, alpha=0.3, beta=4.0)',
        content
    )
    
    with open(tal_file, 'w', encoding='utf-8') as f:
        f.write(new_content)
    
    print(f"✅ 已修改为: topk=20, alpha=0.3, beta=4.0")
    print("   - topk↑: 每个GT最多匹配20个anchor（原10个）")
    print("   - alpha↓: 降低分类权重，增加IoU权重")
    print("   - beta↓: 降低对分类置信度的要求")
else:
    print("❌ 未找到TaskAlignedAssigner.__init__方法")

print("\n📝 修改后请重新训练：")
print("   python train_fixed.py")


# -*- coding: utf-8 -*-
"""
修复TaskAlignedAssigner参数，增加正样本分配数量

问题：当前YOLOv8的TaskAlignedAssigner过于严格，导致box_loss=0
解决：调整topk和alpha/beta参数，使其更容易分配正样本
"""

import re

# 修改ultralytics/utils/tal.py中的TaskAlignedAssigner默认参数
tal_file = 'ultralytics/utils/tal.py'

with open(tal_file, 'r', encoding='utf-8') as f:
    content = f.read()

# 查找TaskAlignedAssigner的__init__方法
pattern = r'def __init__\(self, topk=(\d+), num_classes=\d+, alpha=([\d.]+), beta=([\d.]+)\)'
match = re.search(pattern, content)

if match:
    old_topk, old_alpha, old_beta = match.groups()
    print(f"当前参数: topk={old_topk}, alpha={old_alpha}, beta={old_beta}")
    
    # 修改为更宽松的参数
    new_content = re.sub(
        pattern,
        'def __init__(self, topk=20, num_classes=80, alpha=0.3, beta=4.0)',
        content
    )
    
    with open(tal_file, 'w', encoding='utf-8') as f:
        f.write(new_content)
    
    print(f"✅ 已修改为: topk=20, alpha=0.3, beta=4.0")
    print("   - topk↑: 每个GT最多匹配20个anchor（原10个）")
    print("   - alpha↓: 降低分类权重，增加IoU权重")
    print("   - beta↓: 降低对分类置信度的要求")
else:
    print("❌ 未找到TaskAlignedAssigner.__init__方法")

print("\n📝 修改后请重新训练：")
print("   python train_fixed.py")

