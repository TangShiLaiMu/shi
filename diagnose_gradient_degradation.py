#!/usr/bin/env python3
"""
诊断梯度停止OFF后，为什么30轮后效果退化
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import sys

def find_latest_results():
    """查找最新的两个训练结果（梯度停止ON vs OFF）"""
    results = []
    for root, dirs, files in os.walk("runs/train"):
        if "results.csv" in files:
            csv_path = os.path.join(root, "results.csv")
            mtime = os.path.getmtime(csv_path)
            results.append((mtime, csv_path, root))
    
    results.sort(reverse=True)  # 按时间降序
    return results[:2] if len(results) >= 2 else results

def analyze_degradation(csv_path):
    """分析性能退化模式"""
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    
    epochs = df['epoch'].values
    box_loss = df['train/box_loss'].values
    cls_loss = df['train/cls_loss'].values
    dfl_loss = df['train/dfl_loss'].values
    precision = df['metrics/precision(B)'].values
    recall = df['metrics/recall(B)'].values
    
    # 计算学习率（如果有）
    lr = df['lr/pg0'].values if 'lr/pg0' in df.columns else None
    
    return {
        'epochs': epochs,
        'box_loss': box_loss,
        'cls_loss': cls_loss,
        'dfl_loss': dfl_loss,
        'precision': precision,
        'recall': recall,
        'lr': lr
    }

def detect_degradation_point(data):
    """检测性能退化的起始点"""
    precision = data['precision']
    epochs = data['epochs']
    
    # 找到Precision的局部最大值
    max_prec_idx = np.argmax(precision[:min(15, len(precision))])
    max_prec = precision[max_prec_idx]
    max_epoch = epochs[max_prec_idx]
    
    # 找到退化点（Precision下降超过2%）
    degradation_threshold = max_prec - 0.02
    degradation_indices = np.where(precision < degradation_threshold)[0]
    
    if len(degradation_indices) > 0:
        degradation_epoch = epochs[degradation_indices[0]]
    else:
        degradation_epoch = None
    
    return {
        'max_epoch': int(max_epoch),
        'max_precision': float(max_prec),
        'degradation_epoch': int(degradation_epoch) if degradation_epoch else None,
        'degradation_precision': float(precision[degradation_indices[0]]) if degradation_epoch else None
    }

def compare_gradient_modes():
    """对比梯度停止ON vs OFF"""
    results = find_latest_results()
    
    if len(results) < 2:
        print("⚠️ 需要至少2个训练结果进行对比")
        return
    
    print("=" * 80)
    print("梯度停止 ON vs OFF 对比分析")
    print("=" * 80)
    print()
    
    # 假设最新的是OFF，次新的是ON
    data_off = analyze_degradation(results[0][1])
    data_on = analyze_degradation(results[1][1])
    
    print(f"📁 梯度停止OFF: {results[0][2]}")
    print(f"📁 梯度停止ON:  {results[1][2]}")
    print()
    
    # 检测退化点
    degrad_off = detect_degradation_point(data_off)
    degrad_on = detect_degradation_point(data_on)
    
    print("🔍 性能峰值分析")
    print("-" * 80)
    print(f"{'指标':<25} {'梯度停止OFF':<20} {'梯度停止ON':<20}")
    print("-" * 80)
    print(f"{'峰值Precision':<25} {degrad_off['max_precision']:.4f} (Epoch {degrad_off['max_epoch']}) "
          f"{degrad_on['max_precision']:.4f} (Epoch {degrad_on['max_epoch']})")
    
    if degrad_off['degradation_epoch']:
        print(f"{'退化起始Epoch':<25} {degrad_off['degradation_epoch']:<20} "
              f"{degrad_on['degradation_epoch'] if degrad_on['degradation_epoch'] else 'N/A':<20}")
    print()
    
    # Epoch 10 vs Epoch 30 对比
    print("📊 关键时间点对比")
    print("-" * 80)
    
    epochs_to_check = [10, 30]
    for epoch in epochs_to_check:
        if epoch < len(data_off['epochs']):
            idx = epoch - 1
            print(f"\n📍 Epoch {epoch}:")
            print(f"  梯度停止OFF:")
            print(f"    - Precision: {data_off['precision'][idx]:.4f}")
            print(f"    - Recall:    {data_off['recall'][idx]:.4f}")
            print(f"    - cls_loss:  {data_off['cls_loss'][idx]:.4f}")
            print(f"    - box_loss:  {data_off['box_loss'][idx]:.4f}")
            if data_off['lr'] is not None:
                print(f"    - LR:        {data_off['lr'][idx]:.6f}")
            
            if epoch < len(data_on['epochs']):
                print(f"  梯度停止ON:")
                print(f"    - Precision: {data_on['precision'][idx]:.4f}")
                print(f"    - Recall:    {data_on['recall'][idx]:.4f}")
                print(f"    - cls_loss:  {data_on['cls_loss'][idx]:.4f}")
                print(f"    - box_loss:  {data_on['box_loss'][idx]:.4f}")
                if data_on['lr'] is not None:
                    print(f"    - LR:        {data_on['lr'][idx]:.6f}")
    
    # 分析梯度冲突迹象
    print()
    print("🔬 梯度冲突诊断")
    print("-" * 80)
    
    # 检查box_loss是否上升
    if len(data_off['box_loss']) >= 30:
        box_loss_10 = data_off['box_loss'][9]
        box_loss_30 = data_off['box_loss'][29]
        box_loss_change = ((box_loss_30 - box_loss_10) / box_loss_10) * 100
        
        print(f"1. box_loss变化 (Epoch 10→30):")
        print(f"   - OFF: {box_loss_10:.4f} → {box_loss_30:.4f} ({box_loss_change:+.1f}%)")
        
        if box_loss_change > 5:
            print(f"   ❌ box_loss上升超过5%，可能存在梯度冲突")
        elif box_loss_change > 0:
            print(f"   ⚠️  box_loss小幅上升，轻微冲突")
        else:
            print(f"   ✅ box_loss稳定或下降")
    
    # 检查cls_loss是否异常
    if len(data_off['cls_loss']) >= 30:
        cls_loss_10 = data_off['cls_loss'][9]
        cls_loss_30 = data_off['cls_loss'][29]
        cls_loss_change = ((cls_loss_30 - cls_loss_10) / cls_loss_10) * 100
        
        print(f"\n2. cls_loss变化 (Epoch 10→30):")
        print(f"   - OFF: {cls_loss_10:.4f} → {cls_loss_30:.4f} ({cls_loss_change:+.1f}%)")
        
        if cls_loss_change > 0:
            print(f"   ⚠️  cls_loss未下降，分类学习受阻")
        else:
            print(f"   ✅ cls_loss正常下降")
    
    # 检查学习率
    if data_off['lr'] is not None and len(data_off['lr']) >= 30:
        lr_10 = data_off['lr'][9]
        lr_30 = data_off['lr'][29]
        lr_ratio = lr_30 / lr_10
        
        print(f"\n3. 学习率变化 (Epoch 10→30):")
        print(f"   - OFF: {lr_10:.6f} → {lr_30:.6f} (保留{lr_ratio*100:.1f}%)")
        
        if lr_ratio < 0.5:
            print(f"   ⚠️  学习率下降超过50%，Fourier的微小梯度可能被压制")
        elif lr_ratio < 0.7:
            print(f"   ⚠️  学习率下降较多，需要增加Fourier权重补偿")
        else:
            print(f"   ✅ 学习率下降适中")
    
    # 可视化
    print()
    print("📈 生成对比图表...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('梯度停止 ON vs OFF 对比', fontsize=16)
    
    metrics = [
        ('precision', 'Precision'),
        ('recall', 'Recall'),
        ('cls_loss', 'Classification Loss'),
        ('box_loss', 'Box Loss'),
        ('dfl_loss', 'DFL Loss'),
        ('lr', 'Learning Rate')
    ]
    
    for idx, (metric, title) in enumerate(metrics):
        ax = axes[idx // 3, idx % 3]
        
        if metric in data_off and data_off[metric] is not None:
            ax.plot(data_off['epochs'], data_off[metric], 
                   label='梯度停止OFF', linewidth=2, alpha=0.8)
        
        if metric in data_on and data_on[metric] is not None:
            ax.plot(data_on['epochs'], data_on[metric], 
                   label='梯度停止ON', linewidth=2, alpha=0.8, linestyle='--')
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 标记Epoch 10和30
        for epoch_mark in [10, 30]:
            if epoch_mark <= max(len(data_off['epochs']), len(data_on['epochs'])):
                ax.axvline(x=epoch_mark, color='red', linestyle=':', alpha=0.5, linewidth=1)
    
    plt.tight_layout()
    plt.savefig('gradient_stop_comparison.png', dpi=150, bbox_inches='tight')
    print(f"✅ 图表已保存: gradient_stop_comparison.png")
    
    # 诊断结论
    print()
    print("=" * 80)
    print("🎯 诊断结论")
    print("=" * 80)
    
    # 判断主要问题
    issues = []
    recommendations = []
    
    if len(data_off['box_loss']) >= 30:
        box_loss_change = ((data_off['box_loss'][29] - data_off['box_loss'][9]) / data_off['box_loss'][9]) * 100
        if box_loss_change > 5:
            issues.append("梯度冲突：box_loss上升超过5%")
            recommendations.append("增大Detection权重或减小Fourier权重")
    
    if data_off['lr'] is not None and len(data_off['lr']) >= 30:
        lr_ratio = data_off['lr'][29] / data_off['lr'][9]
        if lr_ratio < 0.5:
            issues.append("学习率衰减：LR下降超过50%，Fourier梯度被压制")
            recommendations.append("动态增加Fourier权重以补偿LR下降")
    
    if len(data_off['cls_loss']) >= 30:
        cls_loss_change = ((data_off['cls_loss'][29] - data_off['cls_loss'][9]) / data_off['cls_loss'][9]) * 100
        if cls_loss_change > -5:
            issues.append("分类学习停滞：cls_loss下降不足5%")
            recommendations.append("Fourier的形状特征未有效帮助分类")
    
    if degrad_off['degradation_epoch'] and degrad_off['degradation_epoch'] < 30:
        issues.append(f"性能退化：Epoch {degrad_off['degradation_epoch']}开始退化")
        recommendations.append("考虑在Epoch 15-20切换回梯度停止ON")
    
    if issues:
        print("\n❌ 发现的问题：")
        for i, issue in enumerate(issues, 1):
            print(f"   {i}. {issue}")
        
        print("\n💡 建议的解决方案：")
        for i, rec in enumerate(recommendations, 1):
            print(f"   {i}. {rec}")
    else:
        print("\n✅ 未发现明显问题，可能需要更长时间的训练来验证")
    
    # 具体方案
    print()
    print("=" * 80)
    print("🔧 推荐的调整方案")
    print("=" * 80)
    
    if data_off['lr'] is not None and len(data_off['lr']) >= 30:
        lr_ratio = data_off['lr'][29] / data_off['lr'][9]
        if lr_ratio < 0.6:
            # 学习率下降是主要问题
            suggested_ft_xy = 0.05 / lr_ratio
            suggested_ft_coef = 0.002 / lr_ratio
            
            print("\n方案A: 动态增加Fourier权重（推荐）")
            print(f"  问题：LR下降到{lr_ratio*100:.1f}%，Fourier梯度被削弱")
            print(f"  解决：按LR比例增加Fourier权重")
            print(f"  新权重：")
            print(f"    --ft_xy_weight {suggested_ft_xy:.3f}  (原来 0.05)")
            print(f"    --ft_coef_weight {suggested_ft_coef:.4f}  (原来 0.002)")
            print(f"  预期：保持Fourier梯度的相对强度")
    
    if len(data_off['box_loss']) >= 30:
        box_loss_change = ((data_off['box_loss'][29] - data_off['box_loss'][9]) / data_off['box_loss'][9]) * 100
        if box_loss_change > 3:
            print("\n方案B: 减小Fourier权重（如果方案A失败）")
            print(f"  问题：box_loss上升{box_loss_change:.1f}%，存在梯度冲突")
            print(f"  解决：减小Fourier权重降低冲突")
            print(f"  新权重：")
            print(f"    --ft_xy_weight 0.02  (减小60%)")
            print(f"    --ft_coef_weight 0.001  (减小50%)")
            print(f"  预期：减少冲突，但可能失去Fourier的帮助")
    
    print("\n方案C: 分阶段训练（最稳妥）")
    print("  阶段1: Epoch 1-15，梯度停止OFF，快速利用Fourier优化Neck")
    print("  阶段2: Epoch 16+，梯度停止ON，稳定训练Detection")
    print("  实现：训练到Epoch 15后，手动修改配置重新启动")
    
    print("\n方案D: 部分梯度开放（折中）")
    print("  只允许coef_loss梯度回传（形状特征）")
    print("  阻断xy_loss梯度（避免定位冲突）")
    print("  需要修改代码实现")

if __name__ == "__main__":
    try:
        compare_gradient_modes()
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()






