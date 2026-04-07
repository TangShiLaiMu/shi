import pandas as pd

df = pd.read_csv('runs/results39.csv')

print("="*70)
print("Results39 Performance Analysis")
print("="*70)
print()

# Best metrics
print("Best Metrics:")
best_map95_idx = df['metrics/mAP50-95(B)'].idxmax()
best_map95 = df['metrics/mAP50-95(B)'].max()
best_map50 = df['metrics/mAP50(B)'].max()
best_recall = df['metrics/recall(B)'].max()
best_precision = df['metrics/precision(B)'].max()

print(f"  mAP50-95: {best_map95:.4f} (epoch {best_map95_idx+1})")
print(f"  mAP50: {best_map50:.4f}")
print(f"  Recall: {best_recall:.4f}")
print(f"  Precision: {best_precision:.4f}")
print()

# Last epoch
last_epoch = df.iloc[-1]
print(f"Last Epoch ({int(last_epoch['epoch'])}):")
print(f"  Precision: {last_epoch['metrics/precision(B)']:.4f}")
print(f"  Recall: {last_epoch['metrics/recall(B)']:.4f}")
print(f"  mAP50: {last_epoch['metrics/mAP50(B)']:.4f}")
print(f"  mAP50-95: {last_epoch['metrics/mAP50-95(B)']:.4f}")
print()

# Fourier loss analysis
print("Fourier Loss Trend:")
print(f"  Epoch 1: xy={last_epoch['train/ft_xy_loss']:.5f}, coef={last_epoch['train/ft_coef_loss']:.5f}")
print(f"  Epoch 80: xy={last_epoch['train/ft_xy_loss']:.5f}, coef={last_epoch['train/ft_coef_loss']:.5f}")
print()

# Compare with results28/29
print("Comparison:")
print("  results28: mAP50-95 = 0.387")
print("  results29: mAP50-95 = 0.380")
print(f"  results39: mAP50-95 = {best_map95:.4f}")
print()

if best_map95 > 0.35:
    print("[SUCCESS] results39 performance restored!")
else:
    print("[WARN] Performance below expected 0.38")
