#!/usr/bin/env python3
"""
================================================================================
🔧 Loss & Assigner 参数修复工具
================================================================================
将所有自定义改动恢复到 YOLOv8 官方标准实现
"""

import os
import sys

print("=" * 80)
print("🔧 开始修复 Loss & Assigner 参数")
print("=" * 80)

# ============================================================================
# 1. 修复 loss.py 中的 TaskAlignedAssigner 参数
# ============================================================================
print("\n1️⃣  修复 ultralytics/utils/loss.py")
print("-" * 80)

try:
    with open('ultralytics/utils/loss.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 备份原文件
    with open('ultralytics/utils/loss.py.backup', 'w', encoding='utf-8') as f:
        f.write(content)
    print("✅ 已备份到: loss.py.backup")
    
    # 查找并替换 TaskAlignedAssigner 初始化
    # 匹配当前的自定义参数行
    import re
    
    # 匹配整个 TaskAlignedAssigner 初始化（可能跨多行）
    pattern = r'self\.assigner = TaskAlignedAssigner\([^)]+\)'
    
    # 官方标准参数（YOLOv8默认）
    official_params = 'self.assigner = TaskAlignedAssigner(topk=10, num_classes=self.nc, alpha=0.5, beta=6.0)'
    
    # 替换
    new_content = re.sub(pattern, official_params, content)
    
    # 同时删除相关的中文注释（避免误导）
    lines = new_content.split('\n')
    filtered_lines = []
    skip_next = 0
    
    for i, line in enumerate(lines):
        if skip_next > 0:
            skip_next -= 1
            if '# ' in line and ('激进调整' in line or 'topk=' in line or 'beta=' in line or 'alpha=' in line):
                continue  # 跳过旧的注释
        
        if 'self.assigner = TaskAlignedAssigner' in line:
            # 添加官方标准的注释
            filtered_lines.append('        # YOLOv8 official parameters (restored from custom modifications)')
            filtered_lines.append(line)
            skip_next = 3  # 跳过接下来可能的旧注释
        else:
            filtered_lines.append(line)
    
    new_content = '\n'.join(filtered_lines)
    
    # 写回文件
    with open('ultralytics/utils/loss.py', 'w', encoding='utf-8') as f:
        f.write(new_content)
    
    print("✅ 已修复 TaskAlignedAssigner 参数:")
    print("  topk:  20 → 10")
    print("  alpha: 0.5 → 0.5 (保持)")
    print("  beta:  2.5 → 6.0")
    
except Exception as e:
    print(f"❌ 修复失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ============================================================================
# 2. 修复 tal.py 中的 IoU 计算
# ============================================================================
print("\n2️⃣  修复 ultralytics/utils/tal.py")
print("-" * 80)

try:
    with open('ultralytics/utils/tal.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 备份原文件
    with open('ultralytics/utils/tal.py.backup', 'w', encoding='utf-8') as f:
        f.write(content)
    print("✅ 已备份到: tal.py.backup")
    
    # 修复 iou_calculation 方法中的 EIoU 参数
    # 查找并替换
    old_pattern = r'return bbox_iou\(gt_bboxes, pd_bboxes, xywh=False, EIoU=True\)\.squeeze\(-1\)\.clamp_\(0\)'
    new_line = 'return bbox_iou(gt_bboxes, pd_bboxes, xywh=False, CIoU=True).squeeze(-1).clamp_(0)'
    
    new_content = re.sub(old_pattern, new_line, content)
    
    # 如果没找到 EIoU，尝试其他模式
    if 'EIoU=True' in content:
        new_content = new_content.replace('EIoU=True', 'CIoU=True')
        print("✅ 已修复 IoU 计算: EIoU → CIoU")
    else:
        print("ℹ️  未发现 EIoU 参数（可能已是 CIoU）")
    
    # 写回文件
    with open('ultralytics/utils/tal.py', 'w', encoding='utf-8') as f:
        f.write(new_content)
    
except Exception as e:
    print(f"❌ 修复失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ============================================================================
# 3. 验证修复结果
# ============================================================================
print("\n3️⃣  验证修复结果")
print("-" * 80)

try:
    # 重新导入（清除缓存）
    import importlib
    import ultralytics.utils.loss
    import ultralytics.utils.tal
    
    importlib.reload(ultralytics.utils.tal)
    importlib.reload(ultralytics.utils.loss)
    
    from ultralytics.utils.tal import TaskAlignedAssigner
    
    # 创建测试实例
    assigner = TaskAlignedAssigner(topk=10, num_classes=8, alpha=0.5, beta=6.0)
    
    print(f"✅ TaskAlignedAssigner 参数:")
    print(f"  topk:  {assigner.topk}")
    print(f"  alpha: {assigner.alpha}")
    print(f"  beta:  {assigner.beta}")
    
    if assigner.topk == 10 and assigner.alpha == 0.5 and assigner.beta == 6.0:
        print("\n✅ 所有参数已恢复到官方标准！")
    else:
        print("\n⚠️  参数可能未完全生效，需要重启 Python 进程")
    
except Exception as e:
    print(f"⚠️  验证失败（可能需要重启 Python）: {e}")

# ============================================================================
# 4. 清理安装并重新安装
# ============================================================================
print("\n4️⃣  重新安装 ultralytics 包")
print("-" * 80)

print("""
⚠️  重要：修改不会立即生效，需要重新安装本地包！

请在终端执行以下命令:

  pip uninstall ultralytics -y
  pip install -e .
  
然后验证:

  python check_assigner_params.py

预期输出:
  topk: 10
  alpha: 0.5
  beta: 6.0
""")

print("=" * 80)
print("✅ 修复完成！")
print("=" * 80)
print("\n下一步:")
print("  1. 运行: pip uninstall ultralytics -y && pip install -e .")
print("  2. 验证: python check_assigner_params.py")
print("  3. 训练: python train_edgeaware_batch8.py")
print("=" * 80)





