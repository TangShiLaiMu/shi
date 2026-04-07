#!/usr/bin/env python3
"""
诊断为什么Fourier梯度的效果在30轮后消失
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys

def analyze_training_fade(results_csv):
    """分析训练过程中Fourier效果的衰减"""
    
    print("=" * 80)
    print("诊断：为什么Fourier梯度效果在30轮后消失？")
    print("=" * 80)
    print()
    
    # 读取结果
    df = pd.read_csv(results_csv)
    df.columns = df.columns.str.strip()
    
    # 提取关键指标
    epochs = df['epoch'].values
    box_loss = df['train/box_loss'].values
    cls_loss = df['train/cls_loss'].values
    dfl_loss = df['train/dfl_loss'].values
    lr = df['metrics/mAP50-95(B)'].values if 'metrics/mAP50-95(B)' in df.columns else None
    precision = df['metrics/precision(B)'].values
    recall = df['metrics/recall(B)'].values
    
    print("📊 关键阶段对比")
    print("-" * 80)
    print(f"{'阶段':<15} {'Epoch':<10} {'cls_loss':<12} {'Precision':<12} {'Recall':<12}")
    print("-" * 80)
    
    # 前10轮（效果好）
    early_epochs = epochs[:10]
    early_cls = cls_loss[:10].mean()
    early_prec = precision[:10].mean()
    early_rec = recall[:10].mean()
    print(f"{'前10轮(好)':<15} {'1-10':<10} {early_cls:<12.4f} {early_prec:<12.4f} {early_rec:<12.4f}")
    
    # 30轮后（效果消失）
    if len(epochs) >= 30:
        late_epochs = epochs[30:]
        late_cls = cls_loss[30:].mean()
        late_prec = precision[30:].mean()
        late_rec = recall[30:].mean()
        print(f"{'30轮后(差)':<15} {'30+':<10} {late_cls:<12.4f} {late_prec:<12.4f} {late_rec:<12.4f}")
        
        # 计算衰减
        cls_change = ((late_cls - early_cls) / early_cls) * 100
        prec_change = ((late_prec - early_prec) / early_prec) * 100
        rec_change = ((late_rec - early_rec) / early_rec) * 100
        
        print()
        print(f"📉 效果衰减:")
        print(f"   - cls_loss: {cls_change:+.1f}% (期望负值，实际{'上升❌' if cls_change > 0 else '下降✅'})")
        print(f"   - Precision: {prec_change:+.1f}% (期望正值，实际{'下降❌' if prec_change < 0 else '上升✅'})")
        print(f"   - Recall: {rec_change:+.1f}% (期望正值，实际{'下降❌' if rec_change < 0 else '上升✅'})")
    
    print()
    print("=" * 80)
    print("🔍 可能的原因分析")
    print("=" * 80)
    print()
    
    # 原因1: Detection Loss主导
    print("【原因1】Detection Loss权重过大，淹没Fourier梯度")
    print("-" * 80)
    
    # 估算总梯度比例
    avg_box = box_loss.mean()
    avg_cls = cls_loss.mean()
    avg_dfl = dfl_loss.mean()
    
    # Detection梯度 = box*7.5 + cls*0.5 + dfl*1.5
    det_gradient = avg_box * 7.5 + avg_cls * 0.5 + avg_dfl * 1.5
    
    # Fourier梯度 ≈ ft_xy*0.05 + ft_coef*0.002
    # 假设 ft_xy_loss ≈ 0.1, ft_coef_loss ≈ 1.0 (典型值)
    ft_gradient = 0.1 * 0.05 + 1.0 * 0.002
    
    total_gradient = det_gradient + ft_gradient
    det_ratio = (det_gradient / total_gradient) * 100
    ft_ratio = (ft_gradient / total_gradient) * 100
    
    print(f"估算梯度比例:")
    print(f"  - Detection: {det_gradient:.3f} ({det_ratio:.1f}%)")
    print(f"  - Fourier:   {ft_gradient:.3f} ({ft_ratio:.1f}%)")
    print()
    
    if ft_ratio < 1.0:
        print("❌ Fourier梯度占比太小 (<1%)，几乎被Detection淹没")
        print("   → 建议：增加Fourier权重到 ft_xy=0.2, ft_coef=0.01")
    elif ft_ratio < 5.0:
        print("⚠️  Fourier梯度占比偏小 (1-5%)，影响力有限")
        print("   → 建议：适度增加Fourier权重")
    else:
        print("✅ Fourier梯度占比合理 (>5%)")
    
    print()
    
    # 原因2: 学习率衰减
    print("【原因2】学习率衰减导致Fourier影响力下降")
    print("-" * 80)
    
    # YOLOv8的学习率是余弦衰减
    # lr(t) = lr0 * ((1 + cos(π * t / T)) / 2) * (1 - lrf) + lrf
    # 其中 lr0=0.01, lrf=0.01
    
    lr0 = 0.01
    lrf = 0.01
    T = 80  # 假设总epochs
    
    lr_epoch1 = lr0
    lr_epoch10 = lr0 * ((1 + np.cos(np.pi * 10 / T)) / 2) * (1 - lrf) + lrf
    lr_epoch30 = lr0 * ((1 + np.cos(np.pi * 30 / T)) / 2) * (1 - lrf) + lrf
    
    print(f"学习率衰减:")
    print(f"  - Epoch 1:  {lr_epoch1:.6f} (100%)")
    print(f"  - Epoch 10: {lr_epoch10:.6f} ({(lr_epoch10/lr0)*100:.1f}%)")
    print(f"  - Epoch 30: {lr_epoch30:.6f} ({(lr_epoch30/lr0)*100:.1f}%)")
    print()
    
    if lr_epoch30 < lr0 * 0.5:
        print(f"❌ Epoch 30时学习率已降至初始值的{(lr_epoch30/lr0)*100:.1f}%")
        print("   → Fourier的微弱梯度在低LR下影响更小")
        print("   → 建议：使用动态权重，随LR下降而增加Fourier权重")
    
    print()
    
    # 原因3: Detection分支饱和
    print("【原因3】Detection分支已收敛，Fourier无法继续改进")
    print("-" * 80)
    
    # 检查Detection loss的收敛情况
    if len(epochs) >= 30:
        early_det_loss = (box_loss[:10] * 7.5 + cls_loss[:10] * 0.5 + dfl_loss[:10] * 1.5).mean()
        late_det_loss = (box_loss[30:] * 7.5 + cls_loss[30:] * 0.5 + dfl_loss[30:] * 1.5).mean()
        
        det_loss_change = ((late_det_loss - early_det_loss) / early_det_loss) * 100
        
        print(f"Detection Loss变化:")
        print(f"  - 前10轮:  {early_det_loss:.3f}")
        print(f"  - 30轮后: {late_det_loss:.3f}")
        print(f"  - 变化:    {det_loss_change:+.1f}%")
        print()
        
        if abs(det_loss_change) < 5:
            print("⚠️  Detection Loss已趋于平稳（变化<5%）")
            print("   → Neck特征已优化完毕，Fourier梯度无法带来额外改进")
            print("   → 可能原因：")
            print("      1. 数据集太简单，Detect分支已达到瓶颈")
            print("      2. Fourier权重太小，无法在后期产生足够梯度")
            print("      3. 需要更强的Fourier约束（增加权重）")
    
    print()
    
    # 原因4: 梯度冲突
    print("【原因4】Detection和Fourier梯度方向冲突")
    print("-" * 80)
    print("虽然前10轮有效，但随着训练：")
    print("  - Detection分支希望Neck特征更关注分类边界")
    print("  - Fourier分支希望Neck特征更关注形状轮廓")
    print("  - 两者可能逐渐产生冲突，抵消彼此效果")
    print()
    print("验证方法：")
    print("  - 检查box_loss是否在30轮后略有上升")
    print("  - 如果上升，说明Fourier拖累了Detection")
    print()
    
    if len(epochs) >= 30:
        early_box = box_loss[:10].mean()
        late_box = box_loss[30:].mean()
        box_change = ((late_box - early_box) / early_box) * 100
        
        print(f"box_loss变化: {box_change:+.1f}%")
        if box_change > 5:
            print("❌ box_loss上升>5%，存在梯度冲突！")
        elif box_change > 0:
            print("⚠️  box_loss轻微上升，可能有冲突")
        else:
            print("✅ box_loss下降，无明显冲突")
    
    print()
    print("=" * 80)
    print("💡 解决方案")
    print("=" * 80)
    print()
    
    print("【方案A】动态权重调整（推荐）")
    print("-" * 80)
    print("核心思路：随着训练进行，逐渐增加Fourier权重")
    print()
    print("实现方式：")
    print("```python")
    print("# 在loss计算时")
    print("epoch_ratio = epoch / total_epochs")
    print("# 前期：ft_xy=0.05, 后期：ft_xy=0.3")
    print("dynamic_ft_xy = 0.05 + 0.25 * epoch_ratio")
    print("dynamic_ft_coef = 0.002 + 0.01 * epoch_ratio")
    print("```")
    print()
    print("预期效果：")
    print("  - 前期（1-20轮）：Fourier权重小，避免干扰Detection收敛")
    print("  - 后期（20-80轮）：Fourier权重增大，提供持续的形状约束")
    print()
    
    print("【方案B】增大初始Fourier权重")
    print("-" * 80)
    print("如果确认无梯度冲突，直接增大权重：")
    print("  - ft_xy_weight: 0.05 → 0.2 (4倍)")
    print("  - ft_coef_weight: 0.002 → 0.01 (5倍)")
    print()
    print("预期：Fourier梯度占比从0.5%提升到2-3%")
    print()
    
    print("【方案C】分阶段训练")
    print("-" * 80)
    print("阶段1（0-40轮）：梯度停止ON，让Detection先收敛")
    print("阶段2（40-80轮）：梯度停止OFF，让Fourier优化Neck")
    print()
    print("优势：避免早期冲突，后期专注形状优化")
    print()
    
    print("【方案D】部分梯度开放（保守）")
    print("-" * 80)
    print("只允许coef_loss梯度回传，阻断xy_loss：")
    print("```python")
    print("fourier_xy_loss = fourier_xy_loss.detach()  # 阻断")
    print("# fourier_coef_loss保持连接          # 回传")
    print("```")
    print()
    print("预期：形状特征帮助分类，但不影响定位")
    print()
    
    # 绘图
    if len(epochs) >= 30:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # cls_loss趋势
        axes[0, 0].plot(epochs, cls_loss, label='cls_loss', color='blue')
        axes[0, 0].axvline(10, color='green', linestyle='--', label='前10轮(好)')
        axes[0, 0].axvline(30, color='red', linestyle='--', label='30轮后(差)')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('cls_loss')
        axes[0, 0].set_title('cls_loss变化（期望持续下降）')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Precision趋势
        axes[0, 1].plot(epochs, precision, label='Precision', color='orange')
        axes[0, 1].axvline(10, color='green', linestyle='--')
        axes[0, 1].axvline(30, color='red', linestyle='--')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Precision')
        axes[0, 1].set_title('Precision变化（期望持续上升）')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Detection Loss总和
        det_loss_total = box_loss * 7.5 + cls_loss * 0.5 + dfl_loss * 1.5
        axes[1, 0].plot(epochs, det_loss_total, label='Total Det Loss', color='red')
        axes[1, 0].axvline(10, color='green', linestyle='--')
        axes[1, 0].axvline(30, color='red', linestyle='--')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Weighted Detection Loss')
        axes[1, 0].set_title('Detection Loss收敛情况')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # box_loss细节（检查冲突）
        axes[1, 1].plot(epochs, box_loss, label='box_loss', color='purple')
        axes[1, 1].axvline(10, color='green', linestyle='--')
        axes[1, 1].axvline(30, color='red', linestyle='--')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('box_loss')
        axes[1, 1].set_title('box_loss变化（检查梯度冲突）')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig('gradient_fade_analysis.png', dpi=150)
        print(f"📊 图表已保存: gradient_fade_analysis.png")
        print()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python diagnose_gradient_fade.py <results.csv路径>")
        print()
        print("示例:")
        print("  python diagnose_gradient_fade.py runs/train/exp123/results.csv")
        sys.exit(1)
    
    analyze_training_fade(sys.argv[1])

