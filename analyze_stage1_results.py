#!/usr/bin/env python3
"""
分析阶段1测试结果，决定是否继续阶段2
"""

import pandas as pd
import os

def analyze_stage1():
    """分析阶段1结果"""
    
    print("=" * 60)
    print("阶段1结果分析")
    print("=" * 60)
    print()
    
    # 查找最新的训练结果
    stage1_results = None
    for root, dirs, files in os.walk("runs/train"):
        if "results.csv" in files:
            csv_path = os.path.join(root, "results.csv")
            if os.path.getmtime(csv_path) > os.path.getmtime(__file__) - 7200:  # 2小时内
                stage1_results = csv_path
                break
    
    if not stage1_results:
        print("❌ 未找到阶段1的训练结果")
        print("请确保训练已完成并生成了results.csv")
        return
    
    # 读取结果
    df = pd.read_csv(stage1_results)
    df.columns = df.columns.str.strip()
    
    print(f"📁 结果文件: {stage1_results}")
    print()
    
    # 提取关键指标
    epochs = df['epoch'].values
    box_loss = df['train/box_loss'].values
    cls_loss = df['train/cls_loss'].values
    precision = df['metrics/precision(B)'].values
    recall = df['metrics/recall(B)'].values
    
    # 初始值 vs 最终值
    print("📊 关键指标对比")
    print("-" * 60)
    print(f"{'指标':<20} {'初始(Epoch 1)':<15} {'最终(Epoch 10)':<15} {'变化':<10}")
    print("-" * 60)
    
    metrics = {
        'cls_loss': (cls_loss[0], cls_loss[-1], '期望下降'),
        'box_loss': (box_loss[0], box_loss[-1], '必须稳定'),
        'Precision': (precision[0], precision[-1], '期望提升'),
        'Recall': (recall[0], recall[-1], '期望提升')
    }
    
    for name, (initial, final, expectation) in metrics.items():
        change = final - initial
        change_pct = (change / initial) * 100 if initial != 0 else 0
        print(f"{name:<20} {initial:<15.4f} {final:<15.4f} {change:+.4f} ({change_pct:+.1f}%)")
        print(f"{'':>20} {expectation}")
        print()
    
    print("=" * 60)
    print("判断标准")
    print("=" * 60)
    print()
    
    # 判断是否成功
    success_criteria = []
    fail_criteria = []
    
    # 1. cls_loss是否下降
    cls_change_pct = ((cls_loss[-1] - cls_loss[0]) / cls_loss[0]) * 100
    if cls_change_pct < -5:  # 下降超过5%
        success_criteria.append(f"✅ cls_loss下降 {abs(cls_change_pct):.1f}% (好！)")
    elif cls_change_pct < 0:
        success_criteria.append(f"⚠️  cls_loss小幅下降 {abs(cls_change_pct):.1f}% (可接受)")
    else:
        fail_criteria.append(f"❌ cls_loss上升 {cls_change_pct:.1f}% (失败)")
    
    # 2. box_loss是否稳定
    box_change_pct = ((box_loss[-1] - box_loss[0]) / box_loss[0]) * 100
    if abs(box_change_pct) < 10:  # 变化小于10%
        success_criteria.append(f"✅ box_loss稳定 (变化 {box_change_pct:+.1f}%)")
    elif box_change_pct < 0:
        success_criteria.append(f"✅ box_loss下降 {abs(box_change_pct):.1f}% (更好！)")
    else:
        fail_criteria.append(f"❌ box_loss上升 {box_change_pct:.1f}% (梯度冲突！)")
    
    # 3. Precision是否提升
    prec_change = precision[-1] - precision[0]
    if prec_change > 0.01:
        success_criteria.append(f"✅ Precision提升 {prec_change:.3f} (好！)")
    elif prec_change > 0:
        success_criteria.append(f"⚠️  Precision小幅提升 {prec_change:.3f}")
    else:
        success_criteria.append(f"⚠️  Precision下降 {prec_change:.3f} (可能需要更长时间)")
    
    # 打印结果
    for criterion in success_criteria:
        print(criterion)
    print()
    
    for criterion in fail_criteria:
        print(criterion)
    print()
    
    # 最终判断
    print("=" * 60)
    print("最终判断")
    print("=" * 60)
    print()
    
    if len(fail_criteria) == 0:
        if cls_change_pct < -5:
            print("🎉 阶段1成功！强烈建议继续阶段2")
            print()
            print("运行命令：")
            print("  bash run_progressive_stage2.sh")
        else:
            print("⚠️  阶段1部分成功，可以谨慎尝试阶段2")
            print()
            print("建议：")
            print("  1. 如果cls_loss持续下降趋势，继续阶段2")
            print("  2. 如果cls_loss已经平稳，可能需要调整权重")
    else:
        print("❌ 阶段1失败！不建议继续")
        print()
        print("建议改用其他方案：")
        print("  方案B: 增加分类头容量")
        print("  方案C: 部分梯度开放（只cls）")
    
    print()
    print("=" * 60)

if __name__ == "__main__":
    analyze_stage1()






