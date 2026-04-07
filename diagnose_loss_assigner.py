#!/usr/bin/env python3
"""
================================================================================
🔍 Loss & Assigner 问题诊断工具
================================================================================
对比当前实现 vs 官方默认值，找出所有自定义改动
"""

import sys
import torch

print("=" * 80)
print("🔍 Loss & TaskAlignedAssigner 深度诊断")
print("=" * 80)

# ============================================================================
# 1. 检查 TaskAlignedAssigner 参数
# ============================================================================
print("\n1️⃣  TaskAlignedAssigner 参数检查")
print("=" * 80)

try:
    from ultralytics.utils.tal import TaskAlignedAssigner
    
    # 创建默认实例（如果没传参，会用什么值？）
    assigner_default = TaskAlignedAssigner()
    
    print(f"📋 当前默认参数:")
    print(f"  topk:  {assigner_default.topk}")
    print(f"  alpha: {assigner_default.alpha}")
    print(f"  beta:  {assigner_default.beta}")
    print(f"  eps:   {assigner_default.eps}")
    
    print(f"\n📚 官方标准参数（YOLOv8原版）:")
    print(f"  topk:  10")
    print(f"  alpha: 1.0")
    print(f"  beta:  6.0")
    print(f"  eps:   1e-9")
    
    # 检查差异
    issues = []
    if assigner_default.topk != 13:  # 注意：YOLOv8默认是10，但构造函数默认是13
        issues.append(f"topk: {assigner_default.topk} (默认应该是 13，YOLOv8训练时传入10)")
    if assigner_default.alpha != 1.0:
        issues.append(f"alpha: {assigner_default.alpha} (应该是 1.0)")
    if assigner_default.beta != 6.0:
        issues.append(f"beta: {assigner_default.beta} (应该是 6.0)")
    
    if issues:
        print(f"\n⚠️  发现参数异常:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print(f"\n✅ 构造函数默认参数正常")
        
except Exception as e:
    print(f"❌ 检查失败: {e}")
    import traceback
    traceback.print_exc()

# ============================================================================
# 2. 检查 loss.py 中的 TaskAlignedAssigner 初始化
# ============================================================================
print("\n2️⃣  v8DetectionLoss 中的 Assigner 参数")
print("=" * 80)

try:
    # 读取 loss.py 中的关键行
    with open('ultralytics/utils/loss.py', 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # 查找 TaskAlignedAssigner 初始化的行
    for i, line in enumerate(lines[190:200], start=191):
        if 'TaskAlignedAssigner' in line and 'self.assigner' in line:
            print(f"第 {i} 行:")
            print(f"  {line.strip()}")
            
            # 解析参数
            if 'topk=' in line:
                import re
                topk_match = re.search(r'topk=(\d+)', line)
                alpha_match = re.search(r'alpha=([\d.]+)', line)
                beta_match = re.search(r'beta=([\d.]+)', line)
                
                if topk_match:
                    topk_val = int(topk_match.group(1))
                    alpha_val = float(alpha_match.group(1)) if alpha_match else None
                    beta_val = float(beta_match.group(1)) if beta_match else None
                    
                    print(f"\n📊 当前参数:")
                    print(f"  topk:  {topk_val}")
                    print(f"  alpha: {alpha_val}")
                    print(f"  beta:  {beta_val}")
                    
                    print(f"\n📚 官方参数（YOLOv8训练默认）:")
                    print(f"  topk:  10")
                    print(f"  alpha: 0.5")
                    print(f"  beta:  6.0")
                    
                    # 计算差异
                    issues = []
                    if topk_val != 10:
                        issues.append(f"❌ topk={topk_val} (应该是 10)")
                    if alpha_val != 0.5:
                        issues.append(f"❌ alpha={alpha_val} (应该是 0.5)")
                    if beta_val != 6.0:
                        issues.append(f"❌ beta={beta_val} (应该是 6.0)")
                    
                    if issues:
                        print(f"\n⚠️  参数异常:")
                        for issue in issues:
                            print(f"  {issue}")
                        print(f"\n💡 这会导致:")
                        if topk_val > 10:
                            print(f"  - topk过大 → 引入过多低质量正样本 → cls_loss爆炸")
                        if beta_val < 6.0:
                            print(f"  - beta过小 → IoU权重降低 → 大量低IoU预测被当作正样本")
                    else:
                        print(f"\n✅ 参数正常")
            break
    
except Exception as e:
    print(f"❌ 检查失败: {e}")

# ============================================================================
# 3. 检查 tal.py 中的 IoU 计算
# ============================================================================
print("\n3️⃣  IoU 计算方式检查")
print("=" * 80)

try:
    with open('ultralytics/utils/tal.py', 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # 查找 iou_calculation 方法
    for i, line in enumerate(lines[120:130], start=121):
        if 'def iou_calculation' in line:
            # 读取接下来的几行
            print(f"第 {i}-{i+5} 行:")
            for j in range(6):
                if i + j - 121 < len(lines):
                    print(f"  {lines[i + j - 121].rstrip()}")
            
            # 检查是否使用了 EIoU
            code_block = ''.join(lines[i-121:i-121+6])
            if 'EIoU=True' in code_block or 'DIoU=True' in code_block:
                print(f"\n⚠️  发现非标准参数:")
                if 'EIoU=True' in code_block:
                    print(f"  ❌ 使用了 EIoU=True")
                    print(f"  📚 官方应该是: xywh=False, CIoU=True (或不传，默认CIoU)")
                    print(f"\n💥 问题:")
                    print(f"  - bbox_iou(..., EIoU=True) 可能返回 tuple 而非 tensor")
                    print(f"  - 导致 overlaps 计算错误 → align_metric错误 → 正样本分配失败")
                if 'DIoU=True' in code_block:
                    print(f"  ⚠️  使用了 DIoU=True")
            else:
                if 'CIoU=True' in code_block or ('xywh=False' in code_block and 'IoU' not in code_block):
                    print(f"\n✅ IoU计算方式正常")
                else:
                    print(f"\n⚠️  未明确指定IoU类型")
            break
    
except Exception as e:
    print(f"❌ 检查失败: {e}")

# ============================================================================
# 4. 检查 select_candidates_in_gts
# ============================================================================
print("\n4️⃣  正样本候选区域检查")
print("=" * 80)

try:
    with open('ultralytics/utils/tal.py', 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # 查找 select_candidates_in_gts 的 return 语句
    for i, line in enumerate(lines[220:240], start=221):
        if 'return' in line and 'bbox_deltas' in line:
            print(f"第 {i} 行:")
            print(f"  {line.strip()}")
            
            # 检查是否有异常的阈值
            if '-32' in line or 'gt_(-' in line:
                print(f"\n❌ 发现异常!")
                print(f"  当前: 允许 bbox 外 32 像素的 anchor 作为正样本")
                print(f"  官方: return bbox_deltas.amin(3).gt_(eps)")
                print(f"\n💥 问题:")
                print(f"  - 正样本候选区域过大 → 引入大量噪声")
                print(f"  - 导致 cls_loss 爆炸、Recall 极低")
            elif 'gt_(eps)' in line:
                print(f"\n✅ 正样本候选区域正常（仅 bbox 内部）")
            else:
                print(f"\n⚠️  未识别的实现，请人工检查")
            break
    
except Exception as e:
    print(f"❌ 检查失败: {e}")

# ============================================================================
# 5. 汇总诊断结果
# ============================================================================
print("\n" + "=" * 80)
print("📋 诊断汇总")
print("=" * 80)

print("""
建议修复顺序:
  
  1. 【最高优先级】恢复 TaskAlignedAssigner 参数
     ultralytics/utils/loss.py 第 196 行:
       self.assigner = TaskAlignedAssigner(topk=10, num_classes=self.nc, alpha=0.5, beta=6.0)
  
  2. 【高优先级】修复 IoU 计算方式
     ultralytics/utils/tal.py 第 126 行:
       return bbox_iou(gt_bboxes, pd_bboxes, xywh=False, CIoU=True).squeeze(-1).clamp_(0)
  
  3. 【已修复】确认正样本候选区域
     ultralytics/utils/tal.py 第 233 行:
       return bbox_deltas.amin(3).gt_(eps)  # 应该已经正常
  
执行修复:
  python fix_loss_assigner.py
""")

print("=" * 80)





