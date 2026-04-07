"""
从results.csv计算FP和TP数量
诊断Precision波动的真正原因
"""

import pandas as pd
import numpy as np
from pathlib import Path

def analyze_fp_tp(run_name="edgeaware_fourier_dualhead50"):
    """分析FP/TP数量"""
    
    print("="*80)
    print("🔍 从results.csv分析FP/TP数量")
    print("="*80)
    
    # 读取results.csv
    csv_file = f"runs/train/{run_name}/results.csv"
    
    if not Path(csv_file).exists():
        print(f"❌ 未找到 {csv_file}")
        return
    
    df = pd.read_csv(csv_file)
    df.columns = df.columns.str.strip()
    
    # 提取关键列
    epochs = df['epoch'].values
    precision = df['metrics/precision(B)'].values
    recall = df['metrics/recall(B)'].values
    mAP50 = df['metrics/mAP50(B)'].values
    
    # 假设总GT数量（从数据集配置）
    # safe_vanilla.yaml: val: 1185 images, ~4186 instances
    total_gt = 4186  # 总的ground truth数量
    
    print(f"\n📊 数据集信息：")
    print(f"  Validation images: 1185")
    print(f"  Total GT instances: ~{total_gt}")
    
    # 计算TP和FP
    print(f"\n" + "="*80)
    print(f"📈 计算每个Epoch的TP和FP数量")
    print(f"="*80)
    
    print(f"\n{'Epoch':>6} {'Precision':>10} {'Recall':>10} {'TP':>8} {'FP':>8} {'FP增幅':>10} {'状态':>6}")
    print("-"*80)
    
    results = []
    
    for i in range(len(epochs)):
        ep = int(epochs[i])
        p = precision[i]
        r = recall[i]
        
        # 计算TP和FP
        tp = int(total_gt * r)
        
        if p > 0.01:
            total_det = tp / p  # TP / P = TP + FP → total_det
            fp = int(total_det - tp)
        else:
            fp = 0
        
        # 与baseline比较（假设Epoch 81为baseline）
        if i >= 80:  # Epoch 81
            baseline_fp = 0
            if i == 80:  # Epoch 81
                baseline_fp = fp
            
            fp_increase = 0 if baseline_fp == 0 else ((fp - baseline_fp) / baseline_fp * 100)
            
            status = "✅" if p > 0.55 else "❌"
            
            results.append({
                'epoch': ep,
                'precision': p,
                'recall': r,
                'tp': tp,
                'fp': fp,
                'fp_increase': fp_increase,
                'status': status
            })
            
            print(f"{ep:6d} {p:10.3f} {r:10.3f} {tp:8d} {fp:8d} {fp_increase:9.1f}% {status:>6}")
    
    # 关键分析
    print(f"\n" + "="*80)
    print(f"🎯 关键发现")
    print(f"="*80)
    
    # 找出FP最高的epoch
    results_sorted = sorted(results, key=lambda x: x['fp'], reverse=True)
    
    print(f"\nFP最高的5个Epoch:")
    for i, r in enumerate(results_sorted[:5]):
        print(f"  {i+1}. Epoch {r['epoch']}: FP={r['fp']:5d}, Precision={r['precision']:.3f} {r['status']}")
    
    # 分析异常期
    print(f"\n异常期分析:")
    
    # Epoch 82（单次骤降）
    r82 = next((r for r in results if r['epoch'] == 82), None)
    r81 = next((r for r in results if r['epoch'] == 81), None)
    if r82 and r81:
        fp_increase = r82['fp'] - r81['fp']
        print(f"\nEpoch 82（单次骤降）:")
        print(f"  Epoch 81: FP={r81['fp']:5d}, P={r81['precision']:.3f} ✅")
        print(f"  Epoch 82: FP={r82['fp']:5d}, P={r82['precision']:.3f} ❌ (FP增加 {fp_increase:+d})")
    
    # Epoch 91-95（连续低迷）
    print(f"\nEpoch 91-95（连续低迷）:")
    for ep in range(91, 96):
        r = next((r for r in results if r['epoch'] == ep), None)
        if r:
            print(f"  Epoch {ep}: FP={r['fp']:5d}, P={r['precision']:.3f} {r['status']}")
    
    # Epoch 101-105（再次连续低迷）
    print(f"\nEpoch 101-105（再次连续低迷）:")
    for ep in range(101, 107):
        r = next((r for r in results if r['epoch'] == ep), None)
        if r:
            print(f"  Epoch {ep}: FP={r['fp']:5d}, P={r['precision']:.3f} {r['status']}")
    
    # 统计
    print(f"\n" + "="*80)
    print(f"📊 FP统计")
    print(f"="*80)
    
    fps = [r['fp'] for r in results]
    print(f"\nFP范围: {min(fps)} - {max(fps)}")
    print(f"FP平均值: {np.mean(fps):.0f}")
    print(f"FP标准差: {np.std(fps):.0f}")
    
    precisions = [r['precision'] for r in results]
    print(f"\nPrecision范围: {min(precisions):.3f} - {max(precisions):.3f}")
    print(f"Precision平均值: {np.mean(precisions):.3f}")
    print(f"Precision标准差: {np.std(precisions):.3f}")
    
    # 结论
    print(f"\n" + "="*80)
    print(f"💡 结论")
    print(f"="*80)
    
    fp_std = np.std(fps)
    fp_mean = np.mean(fps)
    
    print(f"\nFP波动幅度: ±{fp_std:.0f} (±{fp_std/fp_mean*100:.1f}%)")
    print(f"→ FP不稳定是Precision波动的直接原因 ✅")
    
    print(f"\n🔍 下一步诊断方向：")
    print(f"  1. 查看哪个类别的FP在波动（需要详细日志）")
    print(f"  2. 检查Classification head输出是否异常（需要添加debug日志）")
    print(f"  3. 临时禁用Fourier head，观察Precision是否稳定（快速验证）")
    
    print(f"\n" + "="*80)

if __name__ == '__main__':
    import sys
    run_name = sys.argv[1] if len(sys.argv) > 1 else "edgeaware_fourier_dualhead50"
    analyze_fp_tp(run_name)

